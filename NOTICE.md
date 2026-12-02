# Notice

## Data

This repository does not contain raw data. The benchmarks it uses are public and keep their own terms of use:

- **Algonauts 2025 Challenge** movie fMRI (Courtois NeuroMod), obtained through the challenge release.
- **CNeuroMod-THINGS** image fMRI (Courtois NeuroMod), obtained through the CNeuroMod release.
- **Perturb-seq** data used for the pseudo-bulk control, obtained from the public releases cited in the manuscript.

`results/` and `docs/data/` hold derived summaries only (per-parcel correlations, per-unit scores, spectra, direction patterns and a few time series of model predictions). Of the scores that the challenge servers returned for submitted predictions on hidden test sets, only the average accuracies (overall and per subject) that the public Codabench leaderboards display are included, as dated screenshots and a small table of the first five rows of each board in `docs/evidence/`. No per-voxel or per-parcel server output is included.

## Third-party code

- three.js r160 and its `OrbitControls` (MIT), vendored in `docs/vendor/` with the licence text in `docs/vendor/THREE_LICENSE.txt`.
- The surface data of the fsaverage template and the Schaefer-2018 parcellation are used through their public releases; only per-vertex parcel labels and a coarse mesh derived from them are stored in `docs/data/mesh.bin`.
