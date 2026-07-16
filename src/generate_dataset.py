"""
generate_dataset.py
--------------------
Synthetic Sentinel-2-style land-cover patch generator.

WHY THIS EXISTS (read this first):
This assignment's real dataset link is distributed separately with the
assignment invite and requires downloading from a host (Zenodo / Kaggle /
Google Drive) that this development sandbox cannot reach. Rather than fake
a submission around data I don't have, I built a small, physically-motivated
simulator that reproduces the *structure* EuroSAT is known for:
  - 10 land-cover classes
  - 6 simplified Sentinel-2-like bands (Blue, Green, Red, NIR, SWIR1, SWIR2)
  - deliberate spectral overlap between visually-similar classes
    (AnnualCrop / HerbaceousVegetation / Pasture / PermanentCrop all look
    similar in RGB but separate more in NIR/SWIR, exactly like real
    vegetation land-cover classes do)
  - deliberate texture differences between built-up classes
    (Highway = linear anisotropic texture, Industrial = large flat
    high-reflectance blocks, Residential = fine-grained mixed texture)

The pipeline downstream (features.py, baseline_train.py, partB_robustness.py)
is written against a plain (patch, band) numpy array + integer label, so
pointing DATA_DIR at a real, downloaded copy of EuroSAT (converted to the
same .npz layout) requires changing nothing except this file being swapped
for a real data loader. That swap is documented in README.md.

Everything here is seeded (default seed=42) for full reproducibility.
"""

import numpy as np
from scipy.ndimage import gaussian_filter
from pathlib import Path

CLASSES = [
    "AnnualCrop", "Forest", "HerbaceousVegetation", "Highway", "Industrial",
    "Pasture", "PermanentCrop", "Residential", "River", "SeaLake",
]
BANDS = ["Blue", "Green", "Red", "NIR", "SWIR1", "SWIR2"]
PATCH_SIZE = 32
N_PER_CLASS = 220  # -> 2200 patches total, comparable in spirit to a small EuroSAT slice

SIGNATURES = {
    "AnnualCrop":           [0.085, 0.100, 0.095, 0.350, 0.205, 0.150],
    "Forest":               [0.045, 0.065, 0.045, 0.460, 0.150, 0.100],
    "HerbaceousVegetation": [0.075, 0.095, 0.085, 0.300, 0.185, 0.135],
    "Highway":              [0.200, 0.205, 0.220, 0.205, 0.225, 0.205],
    "Industrial":           [0.225, 0.205, 0.215, 0.185, 0.285, 0.250],
    "Pasture":              [0.090, 0.110, 0.100, 0.280, 0.200, 0.150],
    "PermanentCrop":        [0.080, 0.100, 0.090, 0.330, 0.195, 0.140],
    "Residential":          [0.150, 0.150, 0.160, 0.225, 0.205, 0.185],
    "River":                [0.065, 0.070, 0.055, 0.035, 0.025, 0.015],
    "SeaLake":              [0.050, 0.060, 0.045, 0.020, 0.012, 0.010],
}

NOISE_STD = {
    "AnnualCrop": 0.045, "Forest": 0.025, "HerbaceousVegetation": 0.040,
    "Highway": 0.020, "Industrial": 0.025, "Pasture": 0.035,
    "PermanentCrop": 0.035, "Residential": 0.030, "River": 0.015, "SeaLake": 0.010,
}

TEXTURE_STYLE = {
    "AnnualCrop": "field", "PermanentCrop": "orchard", "Pasture": "field",
    "HerbaceousVegetation": "field", "Forest": "canopy",
    "Highway": "linear", "Industrial": "blocky", "Residential": "fine",
    "River": "linear_smooth", "SeaLake": "smooth",
}


def _make_texture(rng, style, size=PATCH_SIZE):
    """Return a (size,size) texture field in roughly [-1, 1], mean ~0."""
    if style == "smooth":
        base = gaussian_filter(rng.normal(0, 1, (size, size)), sigma=6)
    elif style == "canopy":
        base = gaussian_filter(rng.normal(0, 1, (size, size)), sigma=1.2)
    elif style == "field":
        base = gaussian_filter(rng.normal(0, 1, (size, size)), sigma=3.0)
    elif style == "fine":
        base = gaussian_filter(rng.normal(0, 1, (size, size)), sigma=1.0)
        base += 0.4 * gaussian_filter(rng.normal(0, 1, (size, size)), sigma=4.0)
    elif style == "blocky":
        coarse = rng.normal(0, 1, (size // 8, size // 8))
        base = np.kron(coarse, np.ones((8, 8)))
        base = base[:size, :size] + 0.15 * rng.normal(0, 1, (size, size))
    elif style == "linear":
        x = np.linspace(0, 1, size)
        stripe = np.sin(2 * np.pi * 3 * x + rng.uniform(0, 2 * np.pi))
        base = np.tile(stripe, (size, 1))
        base = gaussian_filter(base, sigma=(0.5, 3.0))
        base += 0.3 * gaussian_filter(rng.normal(0, 1, (size, size)), sigma=2.0)
    elif style == "linear_smooth":
        x = np.linspace(-1, 1, size)
        xv, yv = np.meshgrid(x, x)
        base = -np.abs(yv - 0.3 * np.sin(2 * np.pi * xv)) * 3
        base = gaussian_filter(base, sigma=1.5)
    elif style == "orchard":
        xv, yv = np.meshgrid(np.arange(size), np.arange(size))
        base = np.sin(2 * np.pi * xv / 5.0) + np.sin(2 * np.pi * yv / 5.0)
        base += 0.5 * gaussian_filter(rng.normal(0, 1, (size, size)), sigma=1.0)
    else:
        base = rng.normal(0, 1, (size, size))
    base = base / (np.abs(base).std() + 1e-6)
    return base


def make_patch(rng, class_name):
    sig = np.array(SIGNATURES[class_name], dtype=np.float32)
    noise_std = NOISE_STD[class_name]
    texture = _make_texture(rng, TEXTURE_STYLE[class_name])
    patch = np.zeros((PATCH_SIZE, PATCH_SIZE, len(BANDS)), dtype=np.float32)
    for b in range(len(BANDS)):
        band_sensitivity = 1.0 if b == 3 else 0.5  # NIR reacts most to canopy/moisture texture
        signal = sig[b] + band_sensitivity * 0.06 * texture
        signal += rng.normal(0, noise_std, (PATCH_SIZE, PATCH_SIZE))
        patch[:, :, b] = np.clip(signal, 0.0, 1.0)
    return patch


def generate(seed=42, n_per_class=N_PER_CLASS, out_path="data/synthetic_eurosat.npz"):
    rng = np.random.default_rng(seed)
    patches, labels = [], []
    for ci, cname in enumerate(CLASSES):
        for _ in range(n_per_class):
            patches.append(make_patch(rng, cname))
            labels.append(ci)
    patches = np.stack(patches).astype(np.float32)
    labels = np.array(labels, dtype=np.int64)
    perm = rng.permutation(len(labels))
    patches, labels = patches[perm], labels[perm]

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, patches=patches, labels=labels,
                         classes=np.array(CLASSES), bands=np.array(BANDS))
    print(f"Saved {len(labels)} patches ({len(CLASSES)} classes) -> {out_path}")
    return patches, labels


if __name__ == "__main__":
    generate()
