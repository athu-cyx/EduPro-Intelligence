from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "processed"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports" / "clustering"

RANDOM_STATE = 42

COLORS = [
    "#6366F1", "#14B8A6", "#F59E0B",
    "#EC4899", "#8B5CF6", "#3B82F6",
    "#10B981", "#EF4444", "#06B6D4",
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


def save_figure(fig, filename):

    fig.tight_layout()

    fig.savefig(
        REPORT_DIR / filename,
        dpi=180,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(f"Chart generated: {filename}")


def create_selection_charts(
    results,
    best_k,
    elbow_k
):

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.plot(
        results["Clusters"],
        results["Inertia"],
        marker="o",
        linewidth=3,
        color="#6366F1"
    )

    if elbow_k is not None:
        ax.axvline(
            elbow_k,
            color="#F59E0B",
            linestyle="--",
            label=f"Elbow candidate: K={elbow_k}"
        )
        ax.legend()

    ax.set_title("Elbow Method - Cluster Selection")
    ax.set_xlabel("Number of Clusters")
    ax.set_ylabel("Inertia / WCSS")
    ax.set_xticks(results["Clusters"])
    ax.grid(alpha=0.5)

    save_figure(fig, "01_elbow_method.png")

    fig, ax = plt.subplots(figsize=(10, 6))

    colors = [
        "#14B8A6" if k == best_k else "#818CF8"
        for k in results["Clusters"]
    ]

    bars = ax.bar(
        results["Clusters"].astype(str),
        results["SilhouetteScore"],
        color=colors,
        width=0.65
    )

    ax.bar_label(
        bars,
        fmt="%.3f",
        padding=4
    )

    ax.set_title("Silhouette Score Comparison")
    ax.set_xlabel("Number of Clusters")
    ax.set_ylabel("Silhouette Score")
    ax.set_ylim(-1, 1)
    ax.grid(axis="y", alpha=0.5)
    ax.set_axisbelow(True)

    save_figure(
        fig,
        "02_silhouette_comparison.png"
    )


def create_pca_visualization(
    X,
    training_mask,
    labels
):

    pca = PCA(
        n_components=2,
        random_state=RANDOM_STATE
    )

    pca.fit(X[training_mask])
    coordinates = pca.transform(X)

    fig, ax = plt.subplots(figsize=(12, 8))

    for label in sorted(np.unique(labels)):

        reliable = (
            (labels == label)
            & training_mask
        )

        sparse = (
            (labels == label)
            & ~training_mask
        )

        color = COLORS[label % len(COLORS)]

        ax.scatter(
            coordinates[reliable, 0],
            coordinates[reliable, 1],
            color=color,
            alpha=0.65,
            s=27,
            label=f"Segment {label + 1}"
        )

        ax.scatter(
            coordinates[sparse, 0],
            coordinates[sparse, 1],
            facecolors="none",
            edgecolors=color,
            alpha=0.25,
            s=24
        )

    variance = (
        pca.explained_variance_ratio_ * 100
    )

    ax.set_title("EduPro Learner Segmentation")

    ax.set_xlabel(
        f"Principal Component 1 ({variance[0]:.1f}%)"
    )

    ax.set_ylabel(
        f"Principal Component 2 ({variance[1]:.1f}%)"
    )

    ax.text(
        0.02, 0.02,
        "Filled: training profiles | Outline: sparse profiles",
        transform=ax.transAxes,
        fontsize=9
    )

    ax.legend()
    ax.grid(alpha=0.3)

    save_figure(
        fig,
        "03_learner_clusters.png"
    )

    joblib.dump(
        pca,
        MODEL_DIR / "pca.joblib"
    )

    return coordinates, variance


def most_common(series):

    modes = series.dropna().mode()

    if modes.empty:
        return "Unknown"

    return str(modes.iloc[0])


def summarize_segments(segmented):

    assigned = segmented[
        segmented["Cluster"] >= 0
    ]

    summary = (
        assigned.groupby(["Cluster", "Segment"])
        .agg(
            LearnerCount=("UserID", "size"),
            TrainingLearners=("EligibleForTraining", "sum"),
            AverageAge=("Age", "mean"),
            AverageCourses=("TotalCourses", "mean"),
            AverageFrequency=("EnrollmentFrequency", "mean"),
            AverageRating=("AverageCourseRating", "mean"),
            AverageSpending=("AverageSpending", "mean"),
            AverageDiversity=("DiversityScore", "mean"),
            AverageDepth=("LearningDepthIndex", "mean"),
            DominantCategory=("PreferredCategory", most_common),
            DominantLevel=("PreferredLevel", most_common)
        )
        .reset_index()
    )

    summary["SparseLearners"] = (
        summary["LearnerCount"]
        - summary["TrainingLearners"]
    )

    summary["Percentage"] = (
        summary["LearnerCount"]
        / len(segmented)
        * 100
    )

    summary = summary.round(4)

    summary.to_csv(
        REPORT_DIR / "segment_summary.csv",
        index=False,
        encoding="utf-8-sig"
    )

    fig, ax = plt.subplots(figsize=(10, 6))

    bars = ax.bar(
        summary["Segment"],
        summary["LearnerCount"],
        color=COLORS[:len(summary)]
    )

    ax.bar_label(bars, padding=5)

    ax.set_title("Learner Segment Distribution")
    ax.set_xlabel("Learner Segment")
    ax.set_ylabel("Number of Learners")

    ax.set_ylim(
        0,
        summary["LearnerCount"].max() * 1.2
    )

    ax.grid(axis="y", alpha=0.5)
    ax.set_axisbelow(True)

    save_figure(
        fig,
        "04_segment_distribution.png"
    )

    return summary

