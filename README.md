# TPRNet

Code for the article

> Supriadi, Y. I. Kurniawan, A. A. Ajhari, M. H. Hunafa, M. Pratama, W. Jatmiko.
> **TPRNet: A Trait-Preserving Riemannian Network with Adaptive Classifier Capacity for Subject-Level EEG Depression Detection.** Under review.

TPRNet classifies a person as having major depressive disorder (MDD) or not from resting-state EEG. It maps the
covariance of five frequency bands to the tangent space at a reference shared by all subjects (the healthy training
subjects, adjusted for age and sex), and blends a linear branch with a nonlinear branch (learned spatial filters and an
MLP). The blend weight λ is chosen on the training subjects by a one-standard-error rule; λ = 0 is the linear model
exactly.

## Repository layout

```
src/tprnet/            the package
  config.py            protocol constants (bands, segments, folds, seeds, grids) and the run configuration
  data.py              preprocessing, segment selection, OAS band covariances, cohort files
  geometry.py          log-Euclidean subject means, shared healthy reference, tangent maps, variants
  linear.py            linear branch: class-balanced L2 logistic regression, C chosen by inner subject-wise CV
  lsf.py               nonlinear branch: learned spatial filters + MLP, training loop
  capacity.py          subject-averaged loss and the one-standard-error rule for λ
  model.py             TPRNet on one outer fold
  variants.py          FB-TS+LR, per-subject reference, compression before the logarithm, TS+LR, power/coupling features
  evaluation.py        folds, subject decision, metrics, bootstrap, McNemar, corrected resampled t, Holm, ρw, d′
  interpret.py         activation patterns, integrated gradients, band occlusion, embedding axis
  baselines/           MDM, SPDNet, EEGNet, TSMNet, MAtt, PhaseSPDNet, GREEN, DSAINet and their training loop
scripts/               numbered steps that reproduce the article (see below)
figures/make_figs.py   Figs. 1 and 2 (draw.io + PDF), from one geometry each
tests/                 unit tests on synthetic data
config.example.yaml    data paths and options
```

## Installation

Python ≥ 3.10. A CUDA GPU is used when present (the article's runs used an NVIDIA T4).

```bash
git clone https://github.com/supriadi52-alt/TPRNet.git
cd TPRNet
pip install -e ".[baselines,test]"     # or: pip install -r requirements.txt && pip install -e .
pytest                                 # unit tests, < 1 min on a CPU
python scripts/smoke_test.py --out /tmp/tprnet_smoke   # all steps on synthetic data, a few minutes on a CPU
```

## Data

Neither dataset is redistributed here.

* **TDBRAIN** (van Dijk et al., 2022): available from the Brainclinics Foundation after registration and a data use
  agreement. We use session 1 of the participants whose diagnosis in `TDBRAIN_participants_V3.1.xlsx` is MDD or
  healthy and who have both the eyes-closed and eyes-open recording; age and sex are taken from the same file.
* **HUSM** (Mumtaz et al., 2016/2017): the 19-channel EC and EO recordings of patients with MDD and healthy controls.
  Only the signals and channel labels are read. **The EDF headers of this dataset contain personal data; the code
  never reads, stores or exports any header field other than the sampling rate and channel labels.**

Copy `config.example.yaml` to `config.yaml` and set the paths.

## Reproducing the article

| Step | Command | Output (`<output>/…`) |
|---|---|---|
| 1 | `python scripts/01_prepare_data.py --config config.yaml` | `01_data/{TDBRAIN,HUSM}.npz`, retention table (Table 1) |
| 2 | `python scripts/02_run_tprnet.py --config config.yaml --task TDBRAIN` (and `--task HUSM`) | `02_tprnet/results/*.pkl`: TPRNet, both branches, FB-TS+LR, per-subject reference, compression before the log, no γ, no spatial filters, TS+LR |
| 3 | `python scripts/03_run_baselines.py --config config.yaml --task TDBRAIN` (and `HUSM`) | `03_baselines/results/*.npz` |
| 4 | `python scripts/04_subsampling.py --config config.yaml` | `04_subsampling/draws.csv` |
| 5 | `python scripts/05_analyses.py --config config.yaml` | `05_tables/*.csv` |
| 6 | `python scripts/06_figures.py --config config.yaml` | `06_figures/*.pdf` |

Every step is resumable: finished folds are skipped when a step is run again. `--rows` in step 2 and `--models` in
step 3 run a subset.

| Article | Source |
|---|---|
| Table 1 (cohorts) | step 1, `01_data/{TDBRAIN,HUSM}_retention.csv` |
| Tables 2–3 (main results) | `05_tables/main_TDBRAIN.csv`, `main_HUSM.csv` |
| Table 4 (cost) | `05_tables/cost.csv` |
| Table 5 (power vs coupling) | `05_tables/coordinate_type.csv` |
| Tables 6–8 (capacity, representation, spatial filters) | `05_tables/capacity_cells.csv`, `capacity.csv`, `fold_tests.csv`, `diagnostics.csv`, `lambda.csv` |
| Table 9 (EC ↔ EO) | `05_tables/conditions.csv` |
| Figs. 1–2 | `figures/make_figs.py` |
| Fig. 3 (capacity vs subjects) | `06_figures/fig_capacity.pdf` |
| Fig. 4 (embedding) | `06_figures/fig_embedding.pdf` |
| Fig. 5 (activation patterns) | `06_figures/fig_haufe_ec.pdf`, `05_tables/patterns.csv` |

## Protocol (fixed before the runs)

* Preprocessing: average reference, notch at 50 Hz and harmonics, 0.5–45 Hz, resampling to 250 Hz, first 2 s
  discarded, non-overlapping 4-s segments, a segment rejected if any channel exceeds 500 µV peak to peak, subjects kept
  with ≥ 5 clean segments in both conditions.
* Evaluation: TDBRAIN stratified subject-wise 10-fold (split seed 2026); HUSM leave-one-subject-out. All segments of a
  subject are in one fold. Every choice (C, epochs, λ, the reference, standardisation) uses training subjects only.
* Subject decision: mean segment probability ≥ 0.5. Statistics use the subject or the fold as the unit, never the
  segment.
* Seeds: fold seed 2026·100 + k; model seeds 0–4.

## Notes on the implementation

* The code is a refactoring of the notebooks used for the article. On synthetic data, the representation, the linear
  branch, the nonlinear branch, λ and the TPRNet logits are bit-identical to the original functions.
* **Compression before the logarithm (variant R2).** The original code whitened the projected covariance with
  exp(−λ/2) of the reference eigenvalues λ instead of λ^{−1/2}. The function here uses λ^{−1/2}
  (`geometry.compressed_tangent`, regression test in `tests/test_geometry.py`); rerun this row with
  `python scripts/02_run_tprnet.py --config config.yaml --task TDBRAIN --rows P2 --redo` (and `--task HUSM`).
* The comparison models used a 50 Hz notch without harmonics in the original runs; this code applies the same
  preprocessing to all models.
* DSAINet keeps the training schedule of its official code (30 epochs, learning rate 1e-4, epoch selected by
  validation accuracy). The SPD networks except GREEN receive a fixed 1 % trace shrinkage after the covariance layer.

## Citation

See `CITATION.cff`.

## License

MIT, see `LICENSE`.
