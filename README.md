<p align="center">
  <a href="https://xiaoyanli629.github.io/Whiten-K/">
    <img src="assets/hero_brain.webp" width="780" alt="A rotating inflated cortex coloured by how much SNR-128 improves the held-out correlation of every parcel over plain MSE on Algonauts 2025; the visual cortex gains most">
  </a>
</p>

<h1 align="center">Whiten-K</h1>

<p align="center">
  <b>Whitened output losses for brain encoding</b><br>
  Equal weight on the top-<i>K</i> whitened output directions, then a closed-form ridge refit
</p>

<p align="center">
  <img alt="license" src="https://img.shields.io/badge/license-MIT-2c6fbb">
  <img alt="python" src="https://img.shields.io/badge/python-3.9%2B-2c6fbb">
  <img alt="status" src="https://img.shields.io/badge/manuscript-in%20preparation-e4572e">
  <img alt="data" src="https://img.shields.io/badge/data-public%20benchmarks-1f7a4d">
  <a href="#where-it-stands-on-algonauts-2025"><img alt="Algonauts 2025 leaderboards, snapshot 2026-12-02: first in-distribution, second out-of-distribution" src="https://img.shields.io/badge/Algonauts%202025%20%C2%B7%20snapshot%202026--12--02-1st%20in--distribution%20%C2%B7%202nd%20OOD-e4572e"></a>
</p>

<p align="center">
  <a href="https://xiaoyanli629.github.io/Whiten-K/"><b>Interactive companion</b></a>
  &nbsp;·&nbsp; <a href="#where-it-stands-on-algonauts-2025">Leaderboards</a>
  &nbsp;·&nbsp; <a href="#the-idea">The idea</a>
  &nbsp;·&nbsp; <a href="#turn-the-cortex-on-github">3D</a>
  &nbsp;·&nbsp; <a href="#what-we-find">Results</a>
  &nbsp;·&nbsp; <a href="#use-it">Use it</a>
  &nbsp;·&nbsp; <a href="#reproduce">Reproduce</a>
  &nbsp;·&nbsp; <a href="preregistration_log.md">Pre-specified rules</a>
</p>

Encoding models for fMRI and other high-dimensional responses are usually trained to minimise a mean squared error averaged over outputs, and are then judged by the correlation of every output with held-out data. This repository studies a loss that treats **a small number of whitened output directions equally** — either the leading principal components scaled to unit variance (**PW-*K***) or the directions in which the part of the response that *other subjects* can predict stands out most against the remainder (**SNR-*K***) — and refits the readout in closed form afterwards. It holds the code of the experiments and analyses, the result files behind the numbers, the dated log of the rules that were written down before the comparisons were run, and an interactive viewer. The full Algonauts 2025 training pipeline (the fine-tuned stage-1 features and the temporal trunk) is **not** included yet; it follows with the camera-ready version of the manuscript.

> **How to read the results.** The gain is clear on movie fMRI and much weaker on the two smaller benchmarks. Comparing a new output loss with plain MSE alone would have given a more favourable picture on those two than the comparison with equal tuning does, and the repository is organised around the second kind of comparison.

## Where it stands on Algonauts 2025

The Algonauts Project 2025 post-challenge benchmarks on Codabench stay open indefinitely, so their rankings change. What follows is a **dated snapshot** of the public pages, taken on 2026-12-02 at 09:17 (GMT+8, Codabench server time); the screenshots are the evidence.

| Board | Entry of this project (account `xiaoyanli629`) | Rank in the snapshot | Next entries |
|---|---|---|---|
| [In-distribution (Friends season 7)](https://www.codabench.org/competitions/9482/) | average accuracy **0.35627**, submitted 2026-11-20 | **1st** | second 0.34471 |
| [Out-of-distribution (OOD movies)](https://www.codabench.org/competitions/9483/) | average accuracy **0.2958**, submitted 2026-11-26 | **2nd** | first 0.30126, submitted 2026-12-01; third 0.25333 |

On the out-of-distribution board the entry was first when it was submitted on 2026-11-26, according to the authors' notes of that day (no screenshot was kept); another entry was submitted on 2026-12-01.

<table>
  <tr>
    <td width="50%"><a href="docs/evidence/leaderboard_id_2026-12-02.jpg"><img src="docs/evidence/leaderboard_id_2026-12-02.jpg" alt="Screenshot of the in-distribution leaderboard taken on 2026-12-02: xiaoyanli629 first with 0.35627"></a></td>
    <td width="50%"><a href="docs/evidence/leaderboard_ood_2026-12-02.jpg"><img src="docs/evidence/leaderboard_ood_2026-12-02.jpg" alt="Screenshot of the out-of-distribution leaderboard taken on 2026-12-02: zpf666 first with 0.30126, xiaoyanli629 second with 0.2958"></a></td>
  </tr>
  <tr><td align="center"><sub>In-distribution, 2026-12-02 (click for full size)</sub></td><td align="center"><sub>Out-of-distribution, 2026-12-02 (click for full size)</sub></td></tr>
</table>

The first five rows with their per-subject accuracies are in [`docs/evidence/leaderboards_2026-12-02.json`](docs/evidence/leaderboards_2026-12-02.json), and the [interactive companion](https://xiaoyanli629.github.io/Whiten-K/#board) lets you re-rank them by subject. A leaderboard score is not a controlled test of the loss: the full pipeline behind these entries is not part of this repository yet, and the comparisons that isolate the loss are the ones in the paper and below.

## The idea

<p align="center"><img src="assets/whitening.svg" width="860" alt="Animated: a cloud of outputs with very unequal variance along its principal directions becomes round when every direction is whitened"></p>

MSE lets the variance of a direction decide how much it counts. Whitening gives each of the *K* directions the same weight, which moves gradient from the few high-variance directions to the mid-rank ones. In a linear surrogate with limited width this is exactly the difference between keeping the directions with the largest *predictable variance* ρ²λ (MSE) and the largest *predictability* ρ² among the first *K* (PW-*K*); [try it in the browser](https://xiaoyanli629.github.io/Whiten-K/#theory).

## How it works

<p align="center"><img src="assets/pipeline.svg" width="900" alt="Animated pipeline: features, trunk, readout, error, projection on K whitened directions, loss, and a closed-form ridge refit after training"></p>

All losses have the form $L(e)=\tfrac1K\lVert U_K^\top e\rVert_2^2$ with $e=y-\hat y$ and a matrix $U_K=[u_1,\dots,u_K]$ of directions:

| Loss | Directions $u_k$ | What counts as signal |
|---|---|---|
| **MSE** | $U=I$, averaged over the $q$ outputs | everything, in proportion to its variance |
| **PW-*K*** | $u_k=v_k/\sqrt{\lambda_k}$ for the $K$ leading principal components of the targets | the variance of the target alone |
| **SNR-*K*** | $C_s u_k=\mu_k C_r u_k$ with $u_k^\top C_r u_k=1$, ordered by $\mu_k$ | the part that other subjects predict ($C_s$) against the remainder ($C_r$) |

After training, the trunk is frozen and the readout is refitted by ridge regression on **all** $q$ outputs, so a loss acts only through the representation the trunk learns. $K$ is fixed per dataset by a small grid on an inner validation split; for Algonauts 2025, $K=128$ was fixed on two development folds.

## What we find

| Benchmark | What the pre-specified comparisons show |
|---|---|
| **Algonauts 2025** movie fMRI, 4 subjects, 4 held-out folds (two never used for any choice) | SNR-128 raises held-out correlation by **+0.0093 to +0.0106** (2.7 to 3.9 %) over the strongest baseline we ran. Linear and banded ridge, correlation-based losses, retuning the learning rate and epochs, the output head, and recalibrating the MSE predictions do not close the gap. |
| **CNeuroMod-THINGS** image fMRI | PW-*K* beats a tuned MSE network by about 0.01, but that network is itself below ridge regression on the same features. The whitened loss exceeds ridge by only +0.0025 to +0.0035 in the pre-specified comparison and, with wider grids, not detectably under one of two readouts. |
| **Perturb-seq** (pseudo-bulk; non-neural control) | A first comparison at fixed settings found no detectable gain. With equal tuning the PW basis is +0.0052 to +0.0087 over MSE, not distinguishable from a recalibrated MSE with a shared readout; the SNR basis gives nothing. |

<p align="center"><img src="assets/ksweep.webp" width="860" alt="Animated: gain over MSE against the number of directions K on movie fMRI, THINGS and Perturb-seq"></p>

<sub>Gain over plain MSE in percent of its score. Movie fMRI: one point per fold with its 95 % interval and the mean of the four folds. THINGS and Perturb-seq: one faint line per unit and the pooled gain. Interactive version with the intervals: [Sweep K](https://xiaoyanli629.github.io/Whiten-K/#ksweep).</sub>

## Turn the cortex on GitHub

GitHub opens `.stl` files in its own interactive 3D viewer, so the cortex can be turned right here, without leaving the repository (drag to rotate, scroll to zoom, switch between *Solid*, *X-ray* and *Wireframe*):

<p align="center"><a href="assets/3d/cortex_gain_relief.stl"><img src="assets/3d_preview.jpg" width="860" alt="Two views of the inflated cortex in which every parcel is raised in proportion to the gain of SNR-128 over MSE; the occipital pole stands out"></a></p>

- [`cortex_gain_relief.stl`](assets/3d/cortex_gain_relief.stl): the inflated cortex (fsaverage, both hemispheres) in which every Schaefer parcel is **raised in proportion to the mean gain** of SNR-128 over MSE (height = 500 mm × gain, clipped at ±12 mm; deliberately exaggerated). The visual cortex stands out.
- [`cortex_inflated.stl`](assets/3d/cortex_inflated.stl): the same surface without relief, for reference.

An STL file carries shape only, no colour; the coloured, per-parcel version is in the interactive companion below.

## Look at the cortex

<p align="center"><a href="https://xiaoyanli629.github.io/Whiten-K/"><img src="assets/directions.webp" width="640" alt="Animated: the first eight SNR directions and principal components on the cortex, one after the other"></a></p>

The first eight SNR directions (top row) and principal components (bottom row) of subject S1 on fold 5, drawn as patterns over the cortex; the sign of a direction is arbitrary. The [interactive companion](https://xiaoyanli629.github.io/Whiten-K/) lets you:

- rotate the cortex, open it up, and colour it by **accuracy** or by the **difference between any two of 20 models**, per fold and subject, with network outlines and parcel names on hover;
- **click a parcel** to see how every model does there, and **click a network bar** to isolate that network on the cortex;
- read the gain by functional network and **against every baseline** with a paired bootstrap interval;
- sweep *K* on all three benchmarks and see the spectrum of principal components and SNR directions that *K* cuts through;
- **drag a prediction error** through the geometry of the loss and watch how the whitened loss and MSE push in different directions, with the share of the loss that each output direction gets;
- move the pieces of the **width-limited surrogate** and watch which directions MSE and PW-*K* keep;
- compare predictions with the measured response in seven parcels;
- **re-rank the leaderboard snapshots** of the two Algonauts 2025 benchmarks by subject and open the dated screenshots.

[![Preview of the interactive companion](assets/site_preview.jpg)](https://xiaoyanli629.github.io/Whiten-K/)

To open it locally: `python3 -m http.server -d docs 8000` and visit `http://localhost:8000`. The page reads only the files in `docs/data` and loads no external resource.

## Use it

`whitened_losses.py` is a self-contained NumPy/PyTorch reference implementation of the losses, the generalised eigenproblem, the closed-form refit and the gradient-share formula (`pip install numpy torch`).

```python
import numpy as np, torch
import whitened_losses as wl

# Y_train: (n, q) training responses.  Y_cross: cross-fitted prediction of Y_train from the other subjects' responses.
U_pw = wl.pw_directions(Y_train, K=128)                    # PW-K directions (q, K)
U_snr, mu = wl.snr_directions(Y_train, Y_cross, K=128)     # SNR-K directions (q, K) and their ratios mu

loss = wl.directions_loss(y - y_hat, U_snr)                # equal weight on the K directions; y, y_hat: (batch, q) tensors
W = wl.ridge_refit(H, Y_train, lam=1.0)                    # closed-form readout on all q outputs, H: (n, d) hidden features
```

`python3 test_whitened_losses.py` checks the identities the paper relies on (the PW-*K* loss equals $\tfrac1K\sum_k (v_k^\top e)^2/\lambda_k$, the SNR directions solve the generalised eigenproblem, the refit equals the normal-equation solution, and the gradient-share ratios of Proposition 2).

## Reproduce

[`REPRODUCE.md`](REPRODUCE.md) explains the folders and how to rebuild every number, table and figure of the paper from the result files in `results/`. The code for the THINGS and Perturb-seq experiments and for the analysis scripts of every comparison is included; the Algonauts training pipeline is not (see above).

```text
Whiten-K/
├── whitened_losses.py            reference implementation + test_whitened_losses.py
├── experiments/                  training scripts, launchers and analyses (THINGS, Perturb-seq, Algonauts)
├── results/                      the result files every number and figure is generated from
├── figures/                      scripts and derived data of the paper's figures
├── theory_sims/                  numerical checks of the propositions and the 21-world simulation
├── preregistration_log.md        specifications, decision rules and predictions written before the runs
├── make_paper_numbers.py         paper macros from the result files (also make_paper_latex.py, make_fig_*.py)
└── docs/                         the interactive companion (GitHub Pages: three.js, no external requests)
```

All data are public benchmarks: Algonauts 2025 and CNeuroMod-THINGS (Courtois NeuroMod) and pseudo-bulk Perturb-seq. Raw data are **not** redistributed here and keep their own terms of use; the files in `results/` and `docs/data` are derived summaries (per-parcel correlations, per-unit scores, spectra). The scores the challenge servers returned for submitted predictions on hidden test sets are not part of the repository.

## Which loss to start with

The signal-to-noise basis showed no clear advantage over principal components at their best $K$ and was worse on Perturb-seq. When a shared network is trained on many hours of responses, the paper's advice is to start with PW-*K*, choose $K$ on validation data, and always compare with linear ridge and a recalibrated MSE, not with MSE alone.

## Limitations

These are the limitations the manuscript states:

1. There is no criterion that predicts the size or sign of the gain on a new dataset; one that was written down after the first Perturb-seq result and before the spectra it uses were computed failed its own test.
2. The theory covers a linear surrogate; the head and shuffle controls change other things along with what they target.
3. On THINGS and Perturb-seq one small network family was tuned, several arms still select grid edges even in the extended grids, and PW-cv has an additional choice of $K$ that the baselines lack.
4. On Algonauts one trunk and recipe, with its $K$ and number of epochs, were developed around the loss on two folds; the network baselines were tuned over the learning rate (and, in an earlier comparison, the epochs), and the delay window selected for linear ridge is the widest of its grid.
5. The comparisons with tuned baselines were designed after an automated review of the first results (though before their own runs); the wider grids are exploratory.

## Citation

The manuscript is in preparation; citation details will be added when it is public.

## License

Code and derived result files: [MIT](LICENSE). The viewer vendors [three.js](https://threejs.org) (MIT, see `docs/vendor/THREE_LICENSE.txt`). Data sets keep their own licences; see [`NOTICE.md`](NOTICE.md).
