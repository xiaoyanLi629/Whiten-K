# Reproducing "Whitened Output Losses Improve Movie-fMRI Encoding Beyond Tuned Baselines, Less Clearly Elsewhere"

This folder holds the code behind the THINGS and Perturb-seq experiments, the analysis scripts of every comparison in the paper, a small reference implementation of the losses and the readout refit, the simulation code of the theory section, and the pre-registration log. The Algonauts 2025 system (a two-stage pipeline with a LoRA-tuned multimodal language model and a state-space trunk) is much larger; its loss-metric code, the comparison files behind Table 1 and the appendix tables, and the generated tables are described below, and the full pipeline will be released with the camera-ready version.

## Contents

`whitened_losses.py` is a self-contained NumPy/PyTorch reference implementation of the PW-$K$ and SNR-$K$ losses, the generalised eigenproblem, the closed-form ridge refit and the gradient-share formula of Proposition 1. `test_whitened_losses.py` tests it (`python3 test_whitened_losses.py`; it also reproduces the ratios 26.9 and 0.040 quoted in Section 4).

`experiments/` contains the training scripts and launchers of the two MLP datasets. `perturb_prep.py` builds the pseudo-bulk targets, the folds and the gene embeddings from the public Perturb-seq data; `perturb_train.py` trains one cell (embedding source, cell line, outer fold) with all arms, selects the epoch and the readout ridge on an inner fold, refits the readout and scores the outer fold. The `*_nfrac.py`, `*_wo.py`, `*_shuf.py` and `*_shufb.py` variants add, respectively, a training-set fraction (q10), a head that predicts whitened coordinates (q13), a rank shuffle of the targets (q14) and a block-wise rank shuffle (q15); with their default flags they reproduce the main runs bit for bit (the `regress*.sh` scripts test this). `things/` has the corresponding THINGS scripts (`things_train.py`, `things_analyze.py`, feature extraction and parcellation). The analysis scripts (`perturb_analyze.py`, `things/things_analyze.py`, `nfrac_analyze.py`, `q12_analyze.py` to `q15_analyze.py`, `perdir_compare.py`) implement the paired cluster bootstrap and the decision rules; they refuse to run when a cell or an arm is missing. `queues/` lists the jobs, `audit/` contains the tests used in the pre-run code review (planted leaks, shuffles, recomputation of statistics).

`experiments/tuned_baselines/` holds the comparison with tuned baselines on THINGS and Perturb-seq: `fair_train.py` trains all arms, seeds and learning rates of a cell as one batch of independent networks (its `--selftest` checks the batched optimiser against torch AdamW, the readout, the recalibration, and that a rotated full-width head equals a whitened-output head) and `q16_analyze.py` applies the pre-specified readings; `fair_train_ext.py` and `q18_analyze.py` are the exploratory extension with wider grids.

`experiments/algonauts_baselines/` holds the Algonauts comparisons with tuned and correlation-based losses (job queues, the selection of learning rates on the development folds, the battery comparisons and the summary with its reading rules) and the per-rank recalibration of the mean-squared-error predictions (`an_recal.py`). `experiments/spectra_within.py` recomputes the rank profiles with the principal components of every inner fold computed from its other rows.

`experiments/algonauts_metric/` holds the evaluation script of the Algonauts comparisons (`pe_battery.py`: the metric and the paired cluster bootstrap), the cross-subject decomposition (`br_xsub.py`), the construction of the signal-to-noise and noise-whitening metrics (`br_metric.py`) and the per-direction analysis (`an_perdir.py`). These import the training module of the Algonauts pipeline, which is not yet included, so they document the computations and do not run on their own.

`experiments/algonauts_linear/` holds the linear and banded ridge regression from the stimulus features (`ridge_stim.py`), the selection of its configuration on the development folds, the comparisons with the networks and the summary with the reading rules.

`results/` contains the result files that the generator scripts read and the summary files of the later experiments.

`theory_sims/` holds the code of the simulations behind Proposition 3 and the 21-world study of when reallocation helps.

`preregistration_log.md` is the English log of the specifications, decision rules and predictions that were written before the corresponding runs, with the results that followed.

## Data

All data are public. Algonauts 2025 (Courtois NeuroMod movies) and CNeuroMod-THINGS are available from their releases; THINGS images are subject to their own licence (research and education only, no redistribution), so the image features are computed from the licensed archive and only derived features and results are shared. The Perturb-seq data are the published essential-gene screens of K562, RPE1, HepG2 and Jurkat cells; ESM-2 and GenePT embeddings are computed from public models and resources.

## Reproducing the tables and figures

From this folder, run `python3 make_paper_numbers.py`, `python3 make_paper_latex.py` and the `make_fig_*.py` scripts (NumPy and Matplotlib; the appendix figures). They read `results/` and write the LaTeX macros and tables to `gen/` and the figures to `figs/`.

Figures 1 to 3 and the appendix figure with cortical maps are made in `figures/` (NumPy, SciPy, Matplotlib, Pillow, nibabel, nilearn, PyVista and a LaTeX installation with `helvet`, `sfmath` and `fontawesome5`). Two public inputs are not shipped and have to be downloaded first: the surface label files `{lh,rh}.Schaefer2018_1000Parcels_7Networks_order.annot` for fsaverage (full resolution) from the CBIG repository of the Schaefer parcellation, into `figures/external/schaefer_fs7/`, and the fsaverage surfaces (`nilearn.datasets.fetch_surf_fsaverage('fsaverage', data_dir='external/nilearn_data')`, run inside `figures/`). Then run `fig2_ksweep.py`, `fig3_drivers.py` and `fig_app_maps.py`, and compile `fig1_architecture.tex` with `pdflatex -output-directory out` (create `out/` first). `figures/data/` holds the per-parcel correlations, the spectra and patterns and the per-cell scores they plot; `figures/thumbs/` holds the images placed inside Figure 1. Those data and images were computed from stored predictions and training responses by `fig_data.py`, `fig_data2.py`, `fig_data3.py` and `fig1_assets.py`, which need the full prediction and response files.

## Notes

Script headers describe what each script does, which arms it supports and which earlier script it extends. Placeholders such as `${PROJECT}` and `${DATA}` stand for directories of the machine the experiments ran on.

## Theory

`theory_sims/check_propositions.py` (NumPy only) checks every statement of the theory appendix on random problems: the refit invariance, the width-limited optimum against alternating least squares, the aligned-mode and whitening corollaries, the invariances of the bases, the two training heads under gradient descent, the gradient allocation by Monte Carlo, the pace under gradient flow and the finite-sample risk.
