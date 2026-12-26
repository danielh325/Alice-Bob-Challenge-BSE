// Draws a height map as a lit surface with contour lines. Plain WebGL2, no library.
const VERT = `#version 300 es
in vec2 pos; in vec3 dyn; uniform mat4 view; uniform float lift; out vec3 n; out float h; out vec2 xy;
void main(){ h=dyn.x; xy=pos; n=normalize(vec3(-dyn.y*lift,-dyn.z*lift,1.)); gl_Position=view*vec4(pos,h*lift,1.); }`;
const FRAG = `#version 300 es
precision highp float; in vec3 n; in float h; in vec2 xy; uniform vec2 edge; out vec4 color;
vec3 ramp(float v){
  vec3 zero=vec3(.955,.96,.968), up1=vec3(1.,.66,.47), up2=vec3(.95,.25,.05), up3=vec3(.62,.09,.03);
  vec3 dn1=vec3(.55,.68,1.), dn2=vec3(.11,.30,1.), dn3=vec3(.04,.08,.45); float a=abs(v);
  return v>0. ? mix(mix(zero,up1,smoothstep(0.,.28,a)),mix(up2,up3,smoothstep(.62,1.,a)),smoothstep(.2,.6,a))
              : mix(mix(zero,dn1,smoothstep(0.,.25,a)),mix(dn2,dn3,smoothstep(.6,1.,a)),smoothstep(.16,.55,a)); }
void main(){
  vec3 N=normalize(n), L=normalize(vec3(-.45,-.5,.9)); float lit=.58+.5*max(dot(N,L),0.);
  float spec=pow(max(dot(reflect(-L,N),normalize(vec3(.1,-.75,.65))),0.),60.)*.10;
  float k=h*12.5, w=fwidth(k); float line=(1.-smoothstep(0.,1.1,abs(fract(k-.5)-.5)/max(w,1e-4)))*smoothstep(.02,.06,abs(h))*.3;
  vec2 g=abs(fract(xy-.5)-.5)/fwidth(xy); float grid=(1.-min(min(g.x,g.y),1.))*.09*(1.-smoothstep(.01,.08,abs(h)));
  vec3 c=ramp(h)*lit+spec; c=mix(c,vec3(.05,.06,.1),max(line,grid));
  vec2 e=smoothstep(vec2(1.),vec2(.72),abs(xy)/edge); float a=e.x*e.y; color=vec4(c*a,a); }`;

export class Surface {
  constructor(canvas, grid) {
    this.canvas = canvas; this.grid = grid; this.yaw = 0.42; this.pitch = 0.8; this.lift = 1.4; this.shift = 0;
    const gl = this.gl = canvas.getContext('webgl2', { antialias: true, premultipliedAlpha: true });
    if (!gl) throw new Error('WebGL2 is not available');
    const prog = gl.createProgram();
    for (const [type, src] of [[gl.VERTEX_SHADER, VERT], [gl.FRAGMENT_SHADER, FRAG]]) {
      const s = gl.createShader(type); gl.shaderSource(s, src); gl.compileShader(s); gl.attachShader(prog, s);
      if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
    }
    gl.linkProgram(prog); gl.useProgram(prog); this.prog = prog;
    const { nx, np, xMax, pMax } = grid, flat = new Float32Array(nx * np * 2), idx = new Uint32Array((nx - 1) * (np - 1) * 6);
    for (let r = 0, q = 0; r < np; r++) for (let c = 0; c < nx; c++) {
      const i = r * nx + c;
      flat[2 * i] = -xMax + 2 * xMax * c / (nx - 1); flat[2 * i + 1] = -pMax + 2 * pMax * r / (np - 1);
      if (r < np - 1 && c < nx - 1) { idx.set([i, i + 1, i + nx, i + 1, i + nx + 1, i + nx], q); q += 6; }
    }
    this.count = idx.length; this.dyn = new Float32Array(nx * np * 3);
    const attach = (name, size, data, use) => {
      const b = gl.createBuffer(), loc = gl.getAttribLocation(prog, name);
      gl.bindBuffer(gl.ARRAY_BUFFER, b); gl.bufferData(gl.ARRAY_BUFFER, data, use);
      gl.enableVertexAttribArray(loc); gl.vertexAttribPointer(loc, size, gl.FLOAT, false, 0, 0); return b;
    };
    attach('pos', 2, flat, gl.STATIC_DRAW); this.dynBuf = attach('dyn', 3, this.dyn, gl.DYNAMIC_DRAW);
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, gl.createBuffer()); gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, idx, gl.STATIC_DRAW);
    gl.enable(gl.DEPTH_TEST); gl.enable(gl.BLEND); gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
  }
  setHeights(h) {
    const { nx, np, xMax, pMax } = this.grid, d = this.dyn, sx = (nx - 1) / (4 * xMax), sp = (np - 1) / (4 * pMax);
    for (let r = 0; r < np; r++) for (let c = 0; c < nx; c++) {
      const i = r * nx + c;
      d[3 * i] = h[i];
      d[3 * i + 1] = (h[i + (c < nx - 1)] - h[i - (c > 0)]) * sx;
      d[3 * i + 2] = (h[i + (r < np - 1 ? nx : 0)] - h[i - (r > 0 ? nx : 0)]) * sp;
    }
    this.gl.bindBuffer(this.gl.ARRAY_BUFFER, this.dynBuf); this.gl.bufferSubData(this.gl.ARRAY_BUFFER, 0, d);
  }
  matrix() {
    const { clientWidth: w, clientHeight: h } = this.canvas, aspect = w / h, f = 2.5;
    const dist = Math.max(8.2, 11.6 / aspect), cy = Math.cos(this.yaw), sy = Math.sin(this.yaw), cp = Math.cos(this.pitch), sp = Math.sin(this.pitch);
    // turn about the vertical axis, then look down from `pitch` radians above the horizon
    const rows = [[cy, -sy, 0, 0], [sy * sp, cy * sp, cp, -0.15], [-sy * cp, -cy * cp, sp, -dist]];
    const near = 1, far = 40, A = (far + near) / (near - far), B = 2 * far * near / (near - far), m = new Float32Array(16);
    for (let c = 0; c < 4; c++) {
      m[4 * c] = f / aspect * rows[0][c] - this.shift * rows[2][c];
      m[4 * c + 1] = f * rows[1][c];
      m[4 * c + 2] = A * rows[2][c] + (c === 3 ? B : 0);
      m[4 * c + 3] = -rows[2][c];
    }
    return m;
  }
  /** Screen position, in CSS pixels, of a point on the map. */
  project(x, p, h) {
    const m = this.matrix(), v = [x, p, h * this.lift, 1], at = (r) => v.reduce((s, q, c) => s + q * m[4 * c + r], 0), w = at(3);
    return [(at(0) / w + 1) / 2 * this.canvas.clientWidth, (1 - at(1) / w) / 2 * this.canvas.clientHeight];
  }
  draw() {
    const gl = this.gl, c = this.canvas, dpr = Math.min(devicePixelRatio || 1, 2), w = Math.round(c.clientWidth * dpr), h = Math.round(c.clientHeight * dpr);
    if (c.width !== w || c.height !== h) { c.width = w; c.height = h; }
    gl.viewport(0, 0, w, h); gl.clearColor(0, 0, 0, 0); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.uniformMatrix4fv(gl.getUniformLocation(this.prog, 'view'), false, this.matrix());
    gl.uniform1f(gl.getUniformLocation(this.prog, 'lift'), this.lift);
    gl.uniform2f(gl.getUniformLocation(this.prog, 'edge'), this.grid.xMax, this.grid.pMax);
    gl.drawElements(gl.TRIANGLES, this.count, gl.UNSIGNED_INT, 0);
  }
}
