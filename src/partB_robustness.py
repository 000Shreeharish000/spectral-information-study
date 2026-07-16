"""
partB_robustness.py
--------------------
Part B: Open exploration.

HYPOTHESIS
Land-cover classes that look visually similar in true-color (RGB) but have
distinct spectral behaviour outside the visible range -- the vegetation
cluster AnnualCrop / HerbaceousVegetation / Pasture / PermanentCrop, all of
which differ mainly in NIR/SWIR moisture-and-vigor signal, not hue -- will
suffer a much larger accuracy drop when NIR/SWIR bands are removed than the
built-up cluster (Highway / Industrial / Residential), which is separated
mostly by texture/brightness that RGB already carries.

This mirrors a known failure mode in real EuroSAT-style benchmarks: papers
in this space (e.g. the "Similar but Different" Sentinel-2 benchmark) exist
specifically because RGB-only models can shortcut on texture/brightness for
some classes while genuinely needing multispectral information for others,
and a single overall accuracy number hides which classes are which.

EXPERIMENT
1. Train model_full on all 6 bands (17 features) and model_rgb on
   Blue/Green/Red only (5 features: RGB stats + texture, no NDVI).
2. Compare per-class test accuracy, not just the aggregate.
3. Bootstrap a confidence interval on the per-class accuracy gap so "which
   classes actually break" is a statistical claim, not eyeballing one run.
4. Secondary probe: inject a simulated haze/illumination shift (additive
   brightness offset across all bands, a cheap proxy for atmospheric
   variation) and re-test both models to see whether the RGB-only model is
   also more brittle to this *unrelated* nuisance shift, not just band removal.

Run:
    python3 src/partB_robustness.py
Outputs:
    results/partB_per_class_accuracy.csv
    results/partB_bootstrap_gap.json
    figures/partB_per_class_gap.png
    figures/partB_illumination_shift.png
"""

import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

from generate_dataset import generate, CLASSES
from features import extract_all

SEED = 42
RESULTS_DIR = Path("results")
FIG_DIR = Path("figures")
RESULTS_DIR.mkdir(exist_ok=True)
FIG_DIR.mkdir(exist_ok=True)

VEGETATION_CLUSTER = ["AnnualCrop", "HerbaceousVegetation", "Pasture", "PermanentCrop"]
BUILT_CLUSTER = ["Highway", "Industrial", "Residential"]


def load_data(path="data/synthetic_eurosat.npz"):
    path = Path(path)
    if not path.exists():
        return generate(seed=SEED, out_path=str(path))
    d = np.load(path, allow_pickle=True)
    return d["patches"], d["labels"]


def per_class_accuracy(y_true, y_pred, n_classes=10):
    accs = []
    for c in range(n_classes):
        mask = y_true == c
        accs.append(accuracy_score(y_true[mask], y_pred[mask]) if mask.sum() else np.nan)
    return np.array(accs)


def bootstrap_gap(y_test, pred_full, pred_rgb, class_idx, n_boot=2000, seed=SEED):
    """Bootstrap CI on (full_acc - rgb_acc) for one class over test indices of that class."""
    rng = np.random.default_rng(seed)
    idx = np.where(y_test == class_idx)[0]
    gaps = []
    for _ in range(n_boot):
        sample = rng.choice(idx, size=len(idx), replace=True)
        acc_full = (pred_full[sample] == y_test[sample]).mean()
        acc_rgb = (pred_rgb[sample] == y_test[sample]).mean()
        gaps.append(acc_full - acc_rgb)
    gaps = np.array(gaps)
    return {"mean_gap": float(gaps.mean()),
            "ci_low": float(np.percentile(gaps, 2.5)),
            "ci_high": float(np.percentile(gaps, 97.5))}


def apply_haze(patches, offset):
    """Additive brightness offset across all bands -- a cheap proxy for
    atmospheric haze / illumination shift, applied at test time only."""
    return np.clip(patches + offset, 0.0, 1.0)


def main():
    patches, labels = load_data()

    X_full = extract_all(patches, mode="full")
    X_rgb = extract_all(patches, mode="rgb_only")

    idx = np.arange(len(labels))
    idx_train, idx_test = train_test_split(idx, test_size=0.30, random_state=SEED,
                                            stratify=labels)

    y_train, y_test = labels[idx_train], labels[idx_test]

    clf_full = RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=-1,
                                       class_weight="balanced")
    clf_rgb = RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=-1,
                                      class_weight="balanced")
    clf_full.fit(X_full[idx_train], y_train)
    clf_rgb.fit(X_rgb[idx_train], y_train)

    pred_full = clf_full.predict(X_full[idx_test])
    pred_rgb = clf_rgb.predict(X_rgb[idx_test])

    acc_full = per_class_accuracy(y_test, pred_full)
    acc_rgb = per_class_accuracy(y_test, pred_rgb)
    gap = acc_full - acc_rgb

    df = pd.DataFrame({
        "class": CLASSES,
        "cluster": ["vegetation" if c in VEGETATION_CLUSTER else
                    "built" if c in BUILT_CLUSTER else "water/other" for c in CLASSES],
        "acc_full_multispectral": acc_full,
        "acc_rgb_only": acc_rgb,
        "accuracy_gap": gap,
    }).sort_values("accuracy_gap", ascending=False)
    df.to_csv(RESULTS_DIR / "partB_per_class_accuracy.csv", index=False)

    # Bootstrap CIs per class
    boot_results = {}
    for ci, cname in enumerate(CLASSES):
        boot_results[cname] = bootstrap_gap(y_test, pred_full, pred_rgb, ci)
    with open(RESULTS_DIR / "partB_bootstrap_gap.json", "w") as f:
        json.dump(boot_results, f, indent=2)

    # Cluster-level summary
    veg_gap = df[df["cluster"] == "vegetation"]["accuracy_gap"].mean()
    built_gap = df[df["cluster"] == "built"]["accuracy_gap"].mean()
    summary = {
        "vegetation_cluster_mean_gap": float(veg_gap),
        "built_cluster_mean_gap": float(built_gap),
        "overall_full_acc": float(accuracy_score(y_test, pred_full)),
        "overall_rgb_acc": float(accuracy_score(y_test, pred_rgb)),
    }
    with open(RESULTS_DIR / "partB_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    # Plot per-class gap, colored by cluster
    plt.figure(figsize=(9, 6))
    colors = {"vegetation": "#2e7d32", "built": "#c62828", "water/other": "#1565c0"}
    bar_colors = [colors[c] for c in df["cluster"]]
    plt.barh(df["class"], df["accuracy_gap"], color=bar_colors)
    plt.axvline(0, color="black", linewidth=0.8)
    plt.xlabel("Accuracy gap (full multispectral - RGB-only)")
    plt.title("Part B: where does removing NIR/SWIR actually hurt?")
    handles = [plt.Rectangle((0, 0), 1, 1, color=colors[k]) for k in colors]
    plt.legend(handles, colors.keys(), loc="lower right")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "partB_per_class_gap.png", dpi=150)
    plt.close()

    # --- Secondary probe: illumination/haze shift ---
    haze_levels = [0.0, 0.03, 0.06, 0.10, 0.15]
    results_haze = {"full": [], "rgb": []}
    test_patches = patches[idx_test]
    for h in haze_levels:
        hazy = apply_haze(test_patches, h)
        Xf = extract_all(hazy, mode="full")
        Xr = extract_all(hazy, mode="rgb_only")
        results_haze["full"].append(accuracy_score(y_test, clf_full.predict(Xf)))
        results_haze["rgb"].append(accuracy_score(y_test, clf_rgb.predict(Xr)))

    with open(RESULTS_DIR / "partB_haze_results.json", "w") as f:
        json.dump({"haze_levels": haze_levels, **results_haze}, f, indent=2)

    plt.figure(figsize=(7, 5))
    plt.plot(haze_levels, results_haze["full"], "o-", label="Full multispectral", color="#2e7d32")
    plt.plot(haze_levels, results_haze["rgb"], "o-", label="RGB-only", color="#c62828")
    plt.xlabel("Simulated haze / illumination offset (additive, all bands)")
    plt.ylabel("Overall test accuracy")
    plt.title("Part B: robustness to simulated illumination shift")
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIG_DIR / "partB_illumination_shift.png", dpi=150)
    plt.close()

    print("=== Part B summary ===")
    print(df.to_string(index=False))
    print(f"\nVegetation cluster mean gap: {veg_gap:.3f}")
    print(f"Built-up cluster mean gap:   {built_gap:.3f}")
    print(f"Overall full acc: {summary['overall_full_acc']:.3f} | "
          f"Overall RGB acc: {summary['overall_rgb_acc']:.3f}")
    print("\nHaze robustness (accuracy vs haze level):")
    for h, fa, ra in zip(haze_levels, results_haze["full"], results_haze["rgb"]):
        print(f"  offset={h:.2f}  full={fa:.3f}  rgb={ra:.3f}")


if __name__ == "__main__":
    main()
