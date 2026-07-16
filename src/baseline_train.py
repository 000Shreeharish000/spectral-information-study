"""
baseline_train.py
------------------
Part A: minimal, reproducible end-to-end land-cover classification baseline.

Pipeline: synthetic Sentinel-2-style patches -> hand-crafted spectral/texture
features -> RandomForestClassifier -> stratified train/val/test evaluation.

Run:
    python3 src/baseline_train.py
Outputs:
    results/baseline_metrics.json
    figures/confusion_matrix_full.png
    figures/feature_importance.png
"""

import json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, f1_score, classification_report,
                              confusion_matrix)

from generate_dataset import generate, CLASSES
from features import extract_all, feature_names

SEED = 42
RESULTS_DIR = Path("results")
FIG_DIR = Path("figures")
RESULTS_DIR.mkdir(exist_ok=True)
FIG_DIR.mkdir(exist_ok=True)


def load_or_generate_data(path="data/synthetic_eurosat.npz"):
    path = Path(path)
    if path.exists():
        d = np.load(path, allow_pickle=True)
        return d["patches"], d["labels"]
    return generate(seed=SEED, out_path=str(path))


def split_data(X, y):
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, random_state=SEED, stratify=y)
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, random_state=SEED, stratify=y_temp)
    return X_train, X_val, X_test, y_train, y_val, y_test


def plot_confusion(y_true, y_pred, title, out_path):
    cm = confusion_matrix(y_true, y_pred, normalize="true")
    plt.figure(figsize=(8, 6.5))
    sns.heatmap(cm, annot=True, fmt=".2f", cmap="viridis",
                xticklabels=CLASSES, yticklabels=CLASSES, cbar=True)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title(title)
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    return cm


def plot_feature_importance(model, names, out_path):
    importances = model.feature_importances_
    order = np.argsort(importances)[::-1]
    plt.figure(figsize=(8, 6))
    plt.barh([names[i] for i in order][::-1], importances[order][::-1], color="teal")
    plt.xlabel("Random Forest feature importance")
    plt.title("Baseline (full multispectral) feature importance")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def main():
    patches, labels = load_or_generate_data()
    print(f"Loaded {len(labels)} patches.")

    X = extract_all(patches, mode="full")
    names = feature_names(mode="full")
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(X, labels)

    clf = RandomForestClassifier(
        n_estimators=300, max_depth=None, random_state=SEED, n_jobs=-1,
        class_weight="balanced",
    )
    clf.fit(X_train, y_train)

    val_pred = clf.predict(X_val)
    test_pred = clf.predict(X_test)

    metrics = {
        "n_train": len(y_train), "n_val": len(y_val), "n_test": len(y_test),
        "val_accuracy": accuracy_score(y_val, val_pred),
        "val_macro_f1": f1_score(y_val, val_pred, average="macro"),
        "test_accuracy": accuracy_score(y_test, test_pred),
        "test_macro_f1": f1_score(y_test, test_pred, average="macro"),
        "test_classification_report": classification_report(
            y_test, test_pred, target_names=CLASSES, output_dict=True),
    }

    with open(RESULTS_DIR / "baseline_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    plot_confusion(y_test, test_pred, "Baseline (full multispectral) - Test Confusion Matrix",
                   FIG_DIR / "confusion_matrix_full.png")
    plot_feature_importance(clf, names, FIG_DIR / "feature_importance.png")

    print(f"Test accuracy: {metrics['test_accuracy']:.3f} | "
          f"Test macro-F1: {metrics['test_macro_f1']:.3f}")
    print("Saved metrics -> results/baseline_metrics.json")
    print("Saved figures -> figures/confusion_matrix_full.png, figures/feature_importance.png")


if __name__ == "__main__":
    main()
