from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from scipy.cluster.hierarchy import (
    linkage,
    dendrogram,
    cut_tree
)

from sklearn.metrics import (
    silhouette_score,
    adjusted_rand_score
)

from sklearn.metrics.pairwise import cosine_similarity
from threadpoolctl import threadpool_limits

from src.clustering import load_features

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data" / "processed"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports" / "hierarchical"

COLORS = [
    "#6366F1",
    "#14B8A6",
    "#F59E0B",
    "#EC4899",
    "#8B5CF6",
    "#3B82F6",
    "#10B981",
    "#EF4444",
    "#06B6D4",
    "#F97316"
]

plt.rcParams.update({
    "figure.facecolor": "#F8FAFC",
    "axes.facecolor": "#FFFFFF",
    "axes.titlecolor": "#0F172A",
    "axes.labelcolor": "#334155",
    "axes.titlesize": 17,
    "axes.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "grid.color": "#E2E8F0"
})


def save_chart(fig, filename):

    fig.tight_layout()

    fig.savefig(
        REPORT_DIR / filename,
        dpi=180,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(f"Chart generated: {filename}")


def create_dendrogram(linkage_matrix):

    fig, ax = plt.subplots(
        figsize=(15, 8)
    )

    dendrogram(
        linkage_matrix,
        truncate_mode="lastp",
        p=30,
        show_leaf_counts=True,
        leaf_rotation=90,
        leaf_font_size=9,
        above_threshold_color="#64748B",
        ax=ax
    )

    ax.set_title(
        "EduPro Hierarchical Clustering - Dendrogram",
        pad=20
    )

    ax.set_xlabel(
        "Learner Groups / Group Sizes"
    )

    ax.set_ylabel(
        "Ward Linkage Distance"
    )

    ax.grid(
        axis="y",
        alpha=0.4
    )

    save_chart(
        fig,
        "01_hierarchical_dendrogram.png"
    )


def create_comparison_chart(metrics):

    algorithms = [
        "K-Means",
        "Hierarchical"
    ]

    silhouette_values = [
        metrics["kmeans_silhouette_score"],
        metrics["hierarchical_silhouette_score"]
    ]

    similarity_values = [
        metrics["kmeans_intra_cluster_similarity"],
        metrics["hierarchical_intra_cluster_similarity"]
    ]

    x = np.arange(len(algorithms))
    width = 0.30

    fig, ax = plt.subplots(
        figsize=(11, 7)
    )

    bars1 = ax.bar(
        x - width / 2,
        silhouette_values,
        width,
        color="#6366F1",
        label="Silhouette Score"
    )

    bars2 = ax.bar(
        x + width / 2,
        similarity_values,
        width,
        color="#14B8A6",
        label="Intra-Cluster Similarity"
    )

    ax.bar_label(
        bars1,
        fmt="%.4f",
        padding=5
    )

    ax.bar_label(
        bars2,
        fmt="%.4f",
        padding=5
    )

    ax.set_xticks(x)
    ax.set_xticklabels(algorithms)

    ax.set_ylim(-1.05, 1.15)

    ax.set_title(
        "Clustering Algorithm Comparison"
    )

    ax.set_ylabel("Score")

    ax.axhline(
        0,
        color="#94A3B8",
        linewidth=1
    )

    ax.legend()
    ax.grid(axis="y", alpha=0.4)
    ax.set_axisbelow(True)

    save_chart(
        fig,
        "02_algorithm_comparison.png"
    )


def create_agreement_chart(comparison):

    fig, ax = plt.subplots(
        figsize=(10, 8)
    )

    matrix = comparison.to_numpy()

    heatmap = ax.imshow(
        matrix,
        cmap="Purples",
        aspect="auto"
    )

    ax.set_xticks(
        range(len(comparison.columns))
    )

    ax.set_xticklabels(
        comparison.columns
    )

    ax.set_yticks(
        range(len(comparison.index))
    )

    ax.set_yticklabels(
        comparison.index
    )

    threshold = matrix.max() / 2

    for i in range(matrix.shape[0]):

        for j in range(matrix.shape[1]):

            value = matrix[i, j]

            ax.text(
                j,
                i,
                str(value),
                ha="center",
                va="center",
                color=(
                    "white"
                    if value > threshold
                    else "#0F172A"
                )
            )

    ax.set_title(
        "Cluster Assignment Agreement"
    )

    ax.set_xlabel(
        "Hierarchical Cluster"
    )

    ax.set_ylabel(
        "K-Means Cluster"
    )

    fig.colorbar(
        heatmap,
        ax=ax,
        label="Number of Learners"
    )

    save_chart(
        fig,
        "03_cluster_agreement.png"
    )

