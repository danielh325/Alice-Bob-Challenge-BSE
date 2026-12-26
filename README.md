<div align="center">

# Dissipatively Stabilized Cat Qubits

**State preparation, bit flips and faster readout, simulated from first principles**

[Eunchan Hwang](https://eunchan.dev) and Joshua Wu · Alice &amp; Bob Challenge, DuQuantum 2026

<a href="https://danielh325.github.io/cat/"><img alt="Live site: Cat Qubit Lab" src="https://img.shields.io/badge/Live%20site-Cat%20Qubit%20Lab-D63408?style=flat-square"></a>
<a href="docs/RESULTS.md"><img alt="Report: Full results" src="https://img.shields.io/badge/Report-Full%20results-0B4F8A?style=flat-square"></a>
<a href="GUIDE.md"><img alt="Guide: Plain language" src="https://img.shields.io/badge/Guide-Plain%20language-555555?style=flat-square"></a>
<a href="intro_track.ipynb"><img alt="Notebook: Introductory track" src="https://img.shields.io/badge/Notebook-Introductory%20track-F37626?style=flat-square"></a>
<a href="track2_demo.ipynb"><img alt="Notebook: Standard track" src="https://img.shields.io/badge/Notebook-Standard%20track-F37626?style=flat-square"></a>
<a href="https://github.com/danielh325/Alice-Bob-Challenge-BSE/releases/tag/v1.0.0"><img alt="Code: v1.0.0" src="https://img.shields.io/badge/Code-v1.0.0-2E7D32?style=flat-square"></a>
<a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/License-MIT-6A1B9A?style=flat-square"></a>

<img src="figures/1_1_wigner.png" alt="Wigner functions showing the vacuum growing into a cat state over 3 microseconds" width="100%">

</div>

**In short:** a cat qubit protects itself from bit flips. We simulate one from first principles, prepare a definite logical state **14× more accurately** than our next best method, and show a readout that is **17–52× faster** than the standard drive in our simulations.

New to cat qubits? **[Grow one in your browser](https://danielh325.github.io/cat/)**, then read the [plain-language guide](GUIDE.md).

**Built with** Python · Dynamiqs · JAX · SciPy · pytest

## What is released

- [x] [Cat Qubit Lab](https://danielh325.github.io/cat/), an interactive 3D page that solves the model live in the browser (`docs/`, tested with `node --test docs/`)
- [x] `catqubit`, a Python package for the physics, with **449 tests**
- [x] Notebooks and study scripts behind every number and figure
- [x] Saved results in `results/`
- [x] Slides for both tracks

## Results

| Question | What we found |
|---|---|
| How do you prepare one definite state? | Push the memory to exactly α, then switch the drives on. Error **5.4 × 10⁻⁵** with realistic circuit terms, 14× below our next best method |
| How rare are bit flips? | One every few seconds at α = 2.1 (T ≈ 2.6 s) in an ideal device. Stray heat makes them about **1,000× more frequent** |
| How common are phase flips? | They follow the formula 2κₐα² to within 0.02% for α ≥ 1.4 |
| How good is the standard readout? | It cannot reach an error of 10⁻³ at α = 2.1, because the readout drive itself causes flips |
| **Can readout be faster?** | **Yes, with a separate readout mode:** error 8.6 × 10⁻⁴ in 0.59 µs on average, at errors the standard drive cannot reach |
| Without new hardware? | Enlarge the cat only while reading: **14× fewer flips** per read cycle |

Every number, with how we checked it, is in the **[full results](docs/RESULTS.md)**.

## Method

1. **Model** the memory and buffer together, and compare with the simpler one-mode model.
2. **Compute every rate two ways,** for example from the Liouvillian's eigenvalues and from a simulation in time.
3. **Converge everything,** including the solver. Its default tolerance created populations below zero, which is impossible, so the package now uses 10⁻⁹ and a test guards it.
4. **Drop what fails.** Claims we tested and gave up are listed in the full results.

## Getting started

```bash
git clone https://github.com/danielh325/Alice-Bob-Challenge-BSE.git
cd Alice-Bob-Challenge-BSE
python3.13 -m venv .venv313
.venv313/bin/pip install dynamiqs pytest pytest-cov scipy matplotlib nbformat nbconvert ipykernel
.venv313/bin/python -m pytest -m "not slow"    # 430 tests, about 2.5 minutes
```

Then open `track2_demo.ipynb`, which recomputes one headline number per task in about 30 seconds. Commands for every study are in the [full results](docs/RESULTS.md#reproduce-track-2).

## Project structure

```
catqubit/            the physics package
tests/               its tests
studies/             one script per task, writing to results/ and figures/
intro_track.ipynb    Introductory track, every number and figure
track2_demo.ipynb    Standard track, live demo
docs/index.html      Cat Qubit Lab, the live page (its physics is in docs/physics.js)
docs/RESULTS.md      full results, checks and limitations
*_deck.html          slides (keep each -assets/ folder beside its deck)
```

## Limitations

- These are simulations. Nothing here was measured on a device.
- The main model has no stray heat, as the challenge specifies. The effect of heat is computed separately.
- The faster readout needs an extra mode and coupler. The full three-mode check was run at α = 1.4 only.
- The readout error at α = 2.1 is uncertain by about 15%.

## AI use

We used **Claude Code (Anthropic, Claude Opus)** as a coding assistant. Under our direction it wrote the `catqubit` package and its tests, the notebook builders, the Standard-track studies and the first draft of this write-up, and it ran the simulations. We checked the physics arguments against the challenge text and the tutorials. [Details](docs/RESULTS.md#ai-use).

## Citation

```bibtex
@software{hwang2026catqubit,
  author  = {Hwang, Eunchan and Wu, Joshua},
  title   = {Dissipatively Stabilized Cat Qubits: State Preparation, Bit Flips and Faster Readout},
  year    = {2026},
  version = {1.0.0},
  url     = {https://github.com/danielh325/Alice-Bob-Challenge-BSE}
}
```

## License

[MIT](LICENSE). The challenge prompt and the three tutorial notebooks belong to Alice & Bob.

---

<div align="center">

Questions or bugs? [Open an issue](https://github.com/danielh325/Alice-Bob-Challenge-BSE/issues). If this helped you, a star helps others find it.

**[Eunchan Hwang](https://eunchan.dev)** · BME + CS at Duke<br>
[GitHub](https://github.com/danielh325) · [LinkedIn](https://www.linkedin.com/in/eunchan-hwang) · [Google Scholar](https://scholar.google.com/citations?user=YrZVmdQAAAAJ) · [Email](mailto:eunchan.hwang@duke.edu)

</div>
