# Land-Cover Classification — Earth Observation Track
CortiqoLabs Research & Solution Development — Take-Home Assignment

**Author:** Shree Harish Vijayaprakash

## TL;DR
- **Part A:** Random Forest baseline on hand-crafted spectral/texture features → **98.8% test accuracy / 0.988 macro-F1**.
- **Part B:** Tested whether the model actually needs NIR/SWIR bands or is shortcutting on
  texture, by comparing a full-multispectral model against an RGB-only model, per class,
  with bootstrap confidence intervals — plus a secondary robustness probe against simulated
  illumination/haze shift. See `WRITEUP.md` / `results/WRITEUP.pdf` for the findings.

## Important: about the dataset
This assignment's real dataset is distributed separately with the assignment invite and is
hosted somewhere (Zenodo / Kaggle / Google Drive) that this development sandbox has **no
network access to** — only `github.com`, `pypi.org`, and a few package registries are
reachable here.

Rather than write code against data I never touched, I built
`src/generate_dataset.py`: a small, physically-motivated **synthetic Sentinel-2-style patch
generator** that reproduces the same 10-class EuroSAT structure (AnnualCrop, Forest,
HerbaceousVegetation, Highway, Industrial, Pasture, PermanentCrop, Residential, River,
SeaLake), the same 6-band simplification (Blue/Green/Red/NIR/SWIR1/SWIR2), and — most
importantly for Part B — the same *qualitative* spectral/texture relationships real
Sentinel-2 land-cover imagery has: vegetation classes separated mainly by NIR/SWIR
signal, built-up classes separated mainly by spatial texture. Every array is seeded
(`seed=42`) for full reproducibility.

**To swap in the real dataset:** convert the downloaded EuroSAT (or EuroSAT-MS) images into
a single `.npz` with keys `patches` (`float32`, shape `[N, 32, 32, 6]`, values in `[0,1]`),
`labels` (`int64`, shape `[N]`), `classes` (array of 10 class name strings), `bands` (array
of 6 band name strings), saved to `data/synthetic_eurosat.npz`. Nothing else in
`src/features.py`, `src/baseline_train.py`, or `src/partB_robustness.py` needs to change —
they only assume that array layout, not where it came from.

## Repo structure
```
.
├── README.md
├── WRITEUP.md                     one-page write-up (source)
├── requirements.txt
├── run_all.sh                     regenerates everything from scratch
├── src/
│   ├── generate_dataset.py        synthetic data generator (see note above)
│   ├── features.py                hand-crafted feature extraction (full vs rgb_only)
│   ├── baseline_train.py          Part A: baseline training + evaluation
│   ├── partB_robustness.py        Part B: hypothesis-driven exploration
│   ├── eda.py                     sample patch grid + t-SNE figure
│   └── make_writeup_pdf.py        renders WRITEUP.md content into results/WRITEUP.pdf
├── data/                          generated .npz lives here (not checked in)
├── results/                       metrics (.json/.csv) + WRITEUP.pdf
└── figures/                       all plots (.png)
```

## How to run
```bash
pip install -r requirements.txt

python3 src/generate_dataset.py       # writes data/synthetic_eurosat.npz
python3 src/baseline_train.py         # Part A -> results/baseline_metrics.json, figures/
python3 src/partB_robustness.py       # Part B -> results/partB_*.{csv,json}, figures/
python3 src/eda.py                    # optional: sample grid + t-SNE figure
python3 src/make_writeup_pdf.py       # optional: results/WRITEUP.pdf
```
or simply:
```bash
bash run_all.sh
```

## Design choices worth flagging
- **Hand-crafted features over a CNN.** With no GPU and a hard time budget, classical
  features (band stats, NDVI, GLCM texture, edge density) give a *correct and fully
  reproducible* baseline in seconds, and — crucially for Part B — make the RGB-vs-full
  ablation transparent: I know exactly which columns were removed.
- **Random Forest over anything fancier.** Interpretable feature importances, no tuning
  needed to get a reasonable baseline, and fast enough to bootstrap 2000x per class in
  Part B without a real compute budget.
- **Bootstrapped per-class gaps, not just one accuracy number.** The core lesson of Part B
  is that aggregate accuracy hides which classes actually need which information — see
  `WRITEUP.md`.

## Reproducibility
All randomness (data generation, train/val/test splits, RandomForest, bootstrap resampling)
is seeded with `seed=42` throughout. Re-running `run_all.sh` should reproduce the numbers in
`WRITEUP.md` exactly.
