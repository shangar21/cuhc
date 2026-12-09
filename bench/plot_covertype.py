"""Reproduce the README's real-data figure.

    pip install matplotlib scipy scikit-learn
    python bench/plot_covertype.py

Downloads UCI Covertype via scikit-learn the first time. The cluster panels are
recomputed; the timing panel reads the recorded three-run benchmark results in
bench/results/covertype_20k.json. The fit uses all ten continuous features; PCA
is only used to display the points in two dimensions.
"""
import json
import os
from pathlib import Path

# Match the CPU thread limit used for the recorded benchmark.
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import AgglomerativeClustering, HDBSCAN
from sklearn.datasets import fetch_covtype
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score
from sklearn.metrics.cluster import contingency_matrix
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

import cuhc

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "bench/results/covertype_20k.json"
OUTPUT = ROOT / "docs/assets/covertype_comparison.png"


def align_labels(reference, predicted):
    """Use a common color per matched cluster, leaving HDBSCAN noise gray."""
    ref_values = np.unique(reference[reference >= 0])
    pred_values = np.unique(predicted[predicted >= 0])
    valid = (reference >= 0) & (predicted >= 0)
    table = contingency_matrix(reference[valid], predicted[valid])
    row, col = linear_sum_assignment(table, maximize=True)
    ref_present = np.unique(reference[valid])
    pred_present = np.unique(predicted[valid])
    mapping = {pred_present[c]: ref_present[r] for r, c in zip(row, col)}
    next_id = int(ref_values.max()) + 1 if ref_values.size else 0
    for value in pred_values:
        if value not in mapping:
            mapping[value] = next_id
            next_id += 1
    return np.array([mapping[value] if value >= 0 else -1 for value in predicted])


def main():
    results = json.loads(RESULTS.read_text())
    data = fetch_covtype()
    indices = np.random.default_rng(42).choice(len(data.data), size=20000, replace=False)
    X = StandardScaler().fit_transform(data.data[indices, :10]).astype(np.float32)
    xy = PCA(n_components=2, random_state=42).fit_transform(X)
    with threadpool_limits(limits=1):
        ward_gpu = cuhc.AgglomerativeClustering(n_clusters=7).fit_predict(X)
        ward_cpu = AgglomerativeClustering(n_clusters=7).fit_predict(X)
        density_gpu = cuhc.HDBSCAN(min_cluster_size=50, min_samples=10).fit_predict(X)
        density_cpu = HDBSCAN(min_cluster_size=50, min_samples=10, copy=True).fit_predict(X)

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    fig = plt.figure(figsize=(15, 9), facecolor="#f7f9fc", layout="constrained")
    grid = fig.add_gridspec(2, 3, width_ratios=[1, 1, 0.95])
    colors = np.array(plt.get_cmap("tab10").colors)
    for row, title, ref, gpu in [(0, "Ward linkage · 7 clusters", ward_cpu, ward_gpu),
                                  (1, "HDBSCAN · min cluster size 50", density_cpu, density_gpu)]:
        aligned = align_labels(ref, gpu)
        for col, (name, labels) in enumerate((("cuhc · GPU", aligned), ("scikit-learn · CPU", ref))):
            ax = fig.add_subplot(grid[row, col])
            noise = labels == -1
            if noise.any():
                ax.scatter(xy[noise, 0], xy[noise, 1], c="#cbd3df", s=2, alpha=.45, rasterized=True)
            for label in np.unique(labels[~noise]):
                mask = labels == label
                ax.scatter(xy[mask, 0], xy[mask, 1], color=colors[int(label) % len(colors)],
                           s=2, alpha=.6, rasterized=True)
            ax.set_title(f"{title}\n{name}", loc="left", fontweight="bold", fontsize=11)
            ax.set_xlabel("Principal component 1")
            ax.set_ylabel("Principal component 2")
            ax.grid(alpha=.12)
            ax.set_axisbelow(True)

    ax = fig.add_subplot(grid[0, 2])
    names = ["Ward", "Single", "HDBSCAN"]
    keys = ["ward", "single", "hdbscan"]
    y = np.arange(len(names))
    for offset, library, color, label in [(-.19, "cuhc", "#176cbe", "cuhc · RTX 3080"),
                                           (.19, "sklearn", "#e59132", "scikit-learn · CPU")]:
        values = [np.median(results["seconds"][key][library]) for key in keys]
        ax.barh(y + offset, values, height=.3, color=color, label=label)
        for pos, value in zip(y + offset, values):
            ax.text(value * 1.18, pos, f"{value:.3f} s", va="center", fontsize=9)
    ax.set_xscale("log")
    ax.set_xlim(.008, 100)
    ax.set_yticks(y, names)
    ax.invert_yaxis()
    ax.set_xlabel("Fit time in seconds · log scale")
    ax.set_title("Median of 3 warmed-up runs", loc="left", fontweight="bold", fontsize=11)
    ax.grid(axis="x", alpha=.2)
    ax.set_axisbelow(True)

    ax = fig.add_subplot(grid[1, 2]); ax.axis("off")
    ward_ari = adjusted_rand_score(ward_cpu, ward_gpu)
    density_ari = adjusted_rand_score(density_cpu, density_gpu)
    note = ("20,000 real forest observations\n"
            "10 standardized continuous features\n\n"
            f"Ward agreement: ARI {ward_ari:.5f}\n"
            f"HDBSCAN agreement: ARI {density_ari:.5f}\n\n"
            "Points show a 2D PCA projection;\n"
            "clustering uses all 10 features.\n"
            "Gray points are HDBSCAN noise.")
    ax.text(.02, .95, note, va="top", fontsize=11, linespacing=1.7, transform=ax.transAxes)
    ax.legend(handles=[Patch(color="#176cbe", label="cuhc · RTX 3080"),
                       Patch(color="#e59132", label="scikit-learn · CPU")],
              loc="lower left", frameon=False, fontsize=9, bbox_to_anchor=(0, -0.02))
    fig.suptitle("Forest CoverType: cuhc and scikit-learn", x=.015, ha="left", fontsize=18, fontweight="bold")
    fig.savefig(OUTPUT, dpi=170, facecolor=fig.get_facecolor())
    print(f"Saved {OUTPUT}; ARI: Ward {ward_ari:.6f}, HDBSCAN {density_ari:.6f}")


if __name__ == "__main__":
    main()
