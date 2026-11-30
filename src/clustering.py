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


from src.clustering_visuals import (
    save_figure,
    create_selection_charts,
    create_pca_visualization,
    most_common,
    summarize_segments,
)

def load_features():

    with np.load(
        DATA_DIR / "preprocessed_features.npz",
        allow_pickle=False
    ) as data:

        X = data["X"]
        user_ids = data["user_ids"]
        feature_names = data["feature_names"]
        training_mask = data["training_mask"].astype(bool)

    if len(X) != len(user_ids):
        raise ValueError("Feature and learner count mismatch")

    if len(training_mask) != len(X):
        raise ValueError("Invalid training mask")

    if not np.isfinite(X).all():
        raise ValueError("Invalid feature matrix")

    if len(set(user_ids)) != len(user_ids):
        raise ValueError("Duplicate learner IDs")

    return X, user_ids, feature_names, training_mask


def calculate_elbow(results):

    x = results["Clusters"].to_numpy(dtype=float)
    y = results["Inertia"].to_numpy(dtype=float)

    if len(x) < 3 or np.ptp(y) == 0:
        return None

    x = (x - x.min()) / np.ptp(x)
    y = (y - y.min()) / np.ptp(y)

    start = np.array([x[0], y[0]])
    end = np.array([x[-1], y[-1]])

    direction = end - start
    points = np.column_stack([x, y]) - start

    distances = np.abs(
        direction[0] * points[:, 1]
        - direction[1] * points[:, 0]
    ) / np.linalg.norm(direction)

    index = int(np.argmax(distances))

    return int(results.iloc[index]["Clusters"])


def select_clusters(X_train, verbose=True):

    unique_count = len(
        np.unique(X_train, axis=0)
    )

    max_k = min(
        10,
        len(X_train) - 1,
        unique_count
    )

    if max_k < 2:
        raise ValueError(
            "Insufficient distinct profiles for clustering"
        )

    results = []
    models = {}

    if verbose:
        print("\n========== CLUSTER SELECTION ==========\n")

    with threadpool_limits(limits=1):

        for k in range(2, max_k + 1):

            model = KMeans(
                n_clusters=k,
                random_state=RANDOM_STATE,
                n_init=20,
                max_iter=300
            )

            labels = model.fit_predict(X_train)

            if len(np.unique(labels)) != k:
                continue

            score = silhouette_score(
                X_train,
                labels
            )

            results.append({
                "Clusters": k,
                "Inertia": float(model.inertia_),
                "SilhouetteScore": float(score)
            })

            models[k] = model

            if verbose:
                print(
                    f"K={k} | "
                    f"Inertia={model.inertia_:.4f} | "
                    f"Silhouette={score:.4f}"
                )

    results = pd.DataFrame(results)

    if results.empty:
        raise ValueError("No valid clustering model")

    best_row = results.sort_values(
        ["SilhouetteScore", "Clusters"],
        ascending=[False, True]
    ).iloc[0]

    best_k = int(best_row["Clusters"])
    elbow_k = calculate_elbow(results)

    return (
        models[best_k],
        results,
        best_k,
        elbow_k
    )








def create_segment_profiles(
    user_ids,
    labels,
    coordinates,
    training_mask
):

    assignments = pd.DataFrame({
        "UserID": user_ids.astype(str),
        "Cluster": labels,
        "Segment": [
            f"Segment {label + 1}"
            for label in labels
        ],
        "PCA1": coordinates[:, 0],
        "PCA2": coordinates[:, 1],
        "EligibleForTraining": training_mask
    })

    profiles = pd.read_csv(
        DATA_DIR / "learner_profiles.csv",
        dtype={"UserID": str}
    )

    segmented = profiles.merge(
        assignments,
        on="UserID",
        how="left",
        validate="one_to_one"
    )

    if len(segmented) != len(profiles):
        raise ValueError("Learner profile count changed")

    missing = segmented["Cluster"].isna()

    if segmented.loc[
        missing, "TotalCourses"
    ].gt(0).any():
        raise ValueError("Active learner assignment missing")

    segmented["Cluster"] = (
        segmented["Cluster"].fillna(-1).astype(int)
    )

    segmented["Segment"] = (
        segmented["Segment"].fillna("Unassigned")
    )

    segmented.to_csv(
        DATA_DIR / "segmented_learners.csv",
        index=False,
        encoding="utf-8-sig"
    )

    return segmented






def run_clustering():

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("\n========== K-MEANS CLUSTERING ==========")

    X, user_ids, feature_names, training_mask = (
        load_features()
    )

    X_train = X[training_mask]

    model, results, best_k, elbow_k = (
        select_clusters(X_train)
    )

    labels = model.predict(X)

    training_score = silhouette_score(
        X_train,
        labels[training_mask]
    )

    all_score = silhouette_score(
        X,
        labels
    )

    joblib.dump(
        model,
        MODEL_DIR / "kmeans.joblib"
    )

    results.to_csv(
        REPORT_DIR / "cluster_selection.csv",
        index=False
    )

    create_selection_charts(
        results,
        best_k,
        elbow_k
    )

    coordinates, variance = (
        create_pca_visualization(
            X,
            training_mask,
            labels
        )
    )

    segmented = create_segment_profiles(
        user_ids,
        labels,
        coordinates,
        training_mask
    )

    summary = summarize_segments(segmented)

    metrics = {
        "algorithm": "K-Means",
        "selected_clusters": best_k,
        "elbow_candidate": elbow_k,
        "selection_method": "Maximum training silhouette",
        "training_silhouette_score": float(training_score),
        "all_assigned_silhouette_score": float(all_score),
        "inertia": float(model.inertia_),
        "total_learners": int(len(segmented)),
        "training_learners": int(training_mask.sum()),
        "assigned_learners": int(len(labels)),
        "sparse_learners_assigned": int((~training_mask).sum()),
        "unassigned_learners": int(
            segmented["Cluster"].eq(-1).sum()
        ),
        "encoded_features": int(len(feature_names)),
        "pca_explained_variance_percent": variance.tolist(),
        "random_state": RANDOM_STATE
    }

    with open(
        REPORT_DIR / "clustering_metrics.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(metrics, file, indent=4)

    print("\n========== MODEL RESULTS ==========\n")

    for key, value in metrics.items():
        print(f"{key}: {value}")

    print("\n========== SEGMENT SUMMARY ==========\n")

    print(
        summary[
            [
                "Segment",
                "LearnerCount",
                "SparseLearners",
                "AverageCourses",
                "DominantCategory",
                "DominantLevel"
            ]
        ].to_string(index=False)
    )

    print(
        "\nSUCCESS: K-Means clustering completed"
    )


if __name__ == "__main__":
    run_clustering()
