"""
features.py
-----------
Hand-crafted feature extraction for the land-cover baseline.

We deliberately use classical features (not a CNN) for Part A: the
assignment rewards a correct, reproducible baseline over sophistication,
and hand-crafted features make Part B's ablation (full spectrum vs RGB-only)
transparent -- we can literally drop NIR/SWIR-derived columns and know
exactly what information was removed.

Feature groups per patch:
  - per-band mean and std (6 bands x 2 = 12 features)
  - NDVI mean and std ((NIR-Red)/(NIR+Red)), a standard vegetation index (2)
  - GLCM texture: contrast + homogeneity, computed on the panchromatic
    (band-mean) image (2)
  - Sobel edge density, computed on the same panchromatic image (1)

Total: 17 features for the "full" (multispectral) feature set.
The "rgb_only" feature set drops NDVI and restricts band stats to
Blue/Green/Red, keeping the two texture features (texture is computable
from any single band / RGB average, so this is a fair ablation of
*spectral* information specifically, not texture).
"""

import numpy as np
from skimage.feature import graycomatrix, graycoprops
from skimage.filters import sobel

BAND_INDEX = {"Blue": 0, "Green": 1, "Red": 2, "NIR": 3, "SWIR1": 4, "SWIR2": 5}


def _panchromatic(patch, band_subset):
    return patch[:, :, band_subset].mean(axis=2)


def _glcm_features(gray_patch):
    img = (np.clip(gray_patch, 0, 1) * 15).astype(np.uint8)  # 16 gray levels
    glcm = graycomatrix(img, distances=[2], angles=[0, np.pi / 2],
                         levels=16, symmetric=True, normed=True)
    contrast = graycoprops(glcm, "contrast").mean()
    homogeneity = graycoprops(glcm, "homogeneity").mean()
    return contrast, homogeneity


def extract_features(patch, mode="full"):
    """patch: (H, W, 6) float32 array in [0,1]. mode: 'full' or 'rgb_only'."""
    feats = []
    if mode == "full":
        bands = list(range(6))
    elif mode == "rgb_only":
        bands = [BAND_INDEX["Blue"], BAND_INDEX["Green"], BAND_INDEX["Red"]]
    else:
        raise ValueError(mode)

    for b in bands:
        feats.append(patch[:, :, b].mean())
        feats.append(patch[:, :, b].std())

    if mode == "full":
        nir = patch[:, :, BAND_INDEX["NIR"]]
        red = patch[:, :, BAND_INDEX["Red"]]
        ndvi = (nir - red) / (nir + red + 1e-6)
        feats.append(ndvi.mean())
        feats.append(ndvi.std())
        gray = _panchromatic(patch, bands)
    else:
        gray = _panchromatic(patch, bands)

    contrast, homogeneity = _glcm_features(gray)
    feats.append(contrast)
    feats.append(homogeneity)

    edges = sobel(gray)
    feats.append(edges.mean())

    return np.array(feats, dtype=np.float32)


def extract_all(patches, mode="full"):
    return np.stack([extract_features(p, mode=mode) for p in patches])


def feature_names(mode="full"):
    if mode == "full":
        names = []
        for b in ["Blue", "Green", "Red", "NIR", "SWIR1", "SWIR2"]:
            names += [f"{b}_mean", f"{b}_std"]
        names += ["NDVI_mean", "NDVI_std", "GLCM_contrast", "GLCM_homogeneity", "edge_density"]
        return names
    else:
        names = []
        for b in ["Blue", "Green", "Red"]:
            names += [f"{b}_mean", f"{b}_std"]
        names += ["GLCM_contrast", "GLCM_homogeneity", "edge_density"]
        return names
