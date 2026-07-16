"""
eda.py
------
Quick exploratory figures used in the write-up:
  1. A grid of sample true-color (Blue/Green/Red) composites, one per class.
  2. A 2D t-SNE projection of the full 17-D feature space, colored by class,
     to sanity-check that the vegetation cluster really does overlap more
     than the built-up cluster (visual evidence for the Part B hypothesis).
"""

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.manifold import TSNE

from generate_dataset import generate, CLASSES
from features import extract_all

SEED = 42
FIG_DIR = Path("figures")
FIG_DIR.mkdir(exist_ok=True)


def load_data(path="data/synthetic_eurosat.npz"):
    path = Path(path)
    if not path.exists():
        return generate(seed=SEED, out_path=str(path))
    d = np.load(path, allow_pickle=True)
    return d["patches"], d["labels"]


def sample_grid(patches, labels):
    fig, axes = plt.subplots(2, 5, figsize=(14, 6))
    for ci, cname in enumerate(CLASSES):
        ax = axes[ci // 5, ci % 5]
        idx = np.where(labels == ci)[0][0]
        rgb = patches[idx][:, :, [2, 1, 0]]  # Red, Green, Blue -> true color order
        rgb = np.clip(rgb / (rgb.max() + 1e-6), 0, 1)
        ax.imshow(rgb)
        ax.set_title(cname, fontsize=10)
        ax.axis("off")
    plt.suptitle("Sample synthetic patches (true-color composite), one per class")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "sample_patches_grid.png", dpi=150)
    plt.close()


def tsne_plot(patches, labels):
    X = extract_all(patches, mode="full")
    X = (X - X.mean(0)) / (X.std(0) + 1e-6)
    emb = TSNE(n_components=2, random_state=SEED, perplexity=30, init="pca").fit_transform(X)

    plt.figure(figsize=(8, 7))
    cmap = plt.get_cmap("tab10")
    for ci, cname in enumerate(CLASSES):
        mask = labels == ci
        plt.scatter(emb[mask, 0], emb[mask, 1], s=10, color=cmap(ci % 10), label=cname, alpha=0.7)
    plt.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
    plt.title("t-SNE of full 17-D feature space")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "tsne_feature_space.png", dpi=150)
    plt.close()


if __name__ == "__main__":
    patches, labels = load_data()
    sample_grid(patches, labels)
    tsne_plot(patches, labels)
    print("Saved figures/sample_patches_grid.png and figures/tsne_feature_space.png")
