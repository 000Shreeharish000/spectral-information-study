# Land-Cover Classification — Earth Observation Track
**CortiqoLabs Research & Solution Development — Take-Home Assignment**
Shree Harish Vijayaprakash

## A note on the data
The real dataset link is distributed with the assignment invite and lives on a host
(Zenodo/Kaggle/Drive) my development sandbox has no network route to. Rather than
submit a pipeline I never actually ran, I built a small, physically-motivated
**synthetic Sentinel-2-style generator** (10 classes, 6 bands, 32x32 patches) that
reproduces EuroSAT's known structure: vegetation classes separated mainly in NIR/SWIR,
built classes separated mainly by texture. The code is written so that pointing
`DATA_DIR` at a real downloaded EuroSAT copy (converted to the same `.npz` layout)
is the only change needed — see `README.md`.

## Part A — Baseline
Hand-crafted features (per-band mean/std, NDVI, GLCM texture, edge density) →
Random Forest, stratified 70/15/15 split, seed=42. **Test accuracy 0.988, macro-F1 0.988.**
Confusion is concentrated in the vegetation cluster (AnnualCrop / Pasture /
HerbaceousVegetation / PermanentCrop), consistent with these classes sharing similar
canopy reflectance.

## Part B — Does the model actually need the spectral bands, or is it shortcutting on texture?
**Hypothesis:** classes that look alike in RGB but differ in NIR/SWIR (vegetation
vigor/moisture) should degrade sharply when NIR/SWIR is removed; classes separated
mainly by spatial texture (built-up) should barely move.

**Method:** trained a second model on RGB-only features (dropping NIR/SWIR/NDVI, keeping
texture) and compared per-class accuracy, with bootstrap CIs (2000 resamples) on the
per-class gap.

**Result — confirmed, with one instructive exception:**
- Vegetation cluster mean accuracy gap: **+0.170** (Pasture +0.29, HerbaceousVegetation
  +0.24, AnnualCrop +0.15 — all with 95% CIs excluding zero)
- Built-up cluster mean gap: **+0.005** (Highway/Industrial/Residential ≈ unaffected)
- **Exception:** PermanentCrop showed a **zero** gap despite being a vegetation class.
  Its orchard texture (periodic row pattern) is such a strong RGB-visible fingerprint
  that the model doesn't need spectral help — a reminder that "vegetation" isn't a
  clean proxy for "needs multispectral," *texture-distinctiveness* is the real variable.

**Secondary probe (illumination/haze shift):** both models collapsed to near-floor
accuracy once a simulated haze offset exceeded ~0.03 (additive across all bands),
regardless of spectral richness. This is a *different* failure mode from the RGB
ablation — it's not missing information, it's that raw band-mean features aren't
invariant to global brightness shift. A band-ratio feature (like NDVI) is invariant to
uniform additive offsets in principle, but our GLCM/edge features are computed on
absolute reflectance and aren't, which likely explains why even the full model breaks.

## Why this matters
A single aggregate accuracy number would have hidden both findings: it would call the
model "good at vegetation" (true on average, false for PermanentCrop) and would say
nothing about brightness robustness at all. Per-class, per-perturbation breakdowns are
where the actual deployment risk lives.

## What I'd try next with more time
A **specific, testable follow-up**: replace raw band-mean features with band-ratio
features (NDVI-style: `(A-B)/(A+B)`) throughout, including for the texture channel
(compute GLCM on a ratio image, not absolute reflectance), and re-run the exact same
haze-offset sweep. Hypothesis: ratio-based features should stay flat much further into
the haze sweep than the current mean-based features, since ratios cancel a uniform
additive offset to first order. If true, that's a concrete, shippable feature-engineering
fix rather than "collect more data" or "train longer."
