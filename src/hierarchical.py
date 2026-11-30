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


from src.hierarchical_visuals import (
    save_chart,
    create_dendrogram,
    create_comparison_chart,
    create_agreement_chart,
)



def calculate_intra_cluster_similarity(
    X,
    labels
):

    results = []
    total_similarity = 0.0
    total_pairs = 0

    for label in sorted(np.unique(labels)):

        members = X[labels == label]

        count = len(members)

        if count < 2:

            results.append({
                "Cluster": int(label),
                "Learners": count,
                "IntraClusterSimilarity": None,
                "ComparedPairs": 0
            })

            continue

        similarity = cosine_similarity(members)

        pair_indices = np.triu_indices(
            count,
            k=1
        )

        pair_values = similarity[pair_indices]

        mean_similarity = float(
            pair_values.mean()
        )

        total_similarity += float(
            pair_values.sum()
        )

        total_pairs += len(pair_values)

        results.append({
            "Cluster": int(label),
            "Learners": count,
            "IntraClusterSimilarity": mean_similarity,
            "ComparedPairs": len(pair_values)
        })

    if total_pairs == 0:

        raise ValueError(
            "Insufficient learner pairs for similarity"
        )

    overall = (
        total_similarity / total_pairs
    )

    return pd.DataFrame(results), float(overall)








def run_hierarchical():

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print(
        "\n========== HIERARCHICAL CLUSTERING ==========\n"
    )

    X, user_ids, feature_names, training_mask = (
        load_features()
    )

    X_train = X[training_mask]
    training_ids = user_ids[training_mask]

    kmeans = joblib.load(
        MODEL_DIR / "kmeans.joblib"
    )

    selected_k = int(
        kmeans.n_clusters
    )

    if not 2 <= selected_k < len(X_train):

        raise ValueError(
            "Invalid cluster count"
        )

    print(
        f"Training learners: {len(X_train):,}"
    )

    print(
        f"Selected cluster count: {selected_k}"
    )

    print(
        "Linkage method: Ward"
    )

    print(
        "Distance metric: Euclidean"
    )

    with threadpool_limits(limits=1):

        kmeans_labels = kmeans.predict(
            X_train
        )

        linkage_matrix = linkage(
            X_train,
            method="ward",
            metric="euclidean"
        )

        hierarchical_labels = cut_tree(
            linkage_matrix,
            n_clusters=[selected_k]
        ).reshape(-1)

        if (
            len(np.unique(hierarchical_labels))
            != selected_k
        ):

            raise ValueError(
                "Unexpected hierarchical cluster count"
            )

        kmeans_score = silhouette_score(
            X_train,
            kmeans_labels
        )

        hierarchical_score = silhouette_score(
            X_train,
            hierarchical_labels
        )

        agreement_score = adjusted_rand_score(
            kmeans_labels,
            hierarchical_labels
        )

        kmeans_similarity, kmeans_mean = (
            calculate_intra_cluster_similarity(
                X_train,
                kmeans_labels
            )
        )

        hierarchical_similarity, hierarchical_mean = (
            calculate_intra_cluster_similarity(
                X_train,
                hierarchical_labels
            )
        )

    assignments = pd.DataFrame({
        "UserID": training_ids,
        "KMeansCluster": kmeans_labels,
        "HierarchicalCluster": hierarchical_labels
    })

    assignments.to_csv(
        DATA_DIR / "hierarchical_assignments.csv",
        index=False,
        encoding="utf-8-sig"
    )

    comparison = pd.crosstab(
        assignments["KMeansCluster"],
        assignments["HierarchicalCluster"]
    )

    comparison.to_csv(
        REPORT_DIR / "cluster_agreement.csv"
    )

    if len(assignments) != int(training_mask.sum()):

        raise ValueError(
            "Training learner count mismatch"
        )

    if assignments["UserID"].duplicated().any():

        raise ValueError(
            "Duplicate learner assignments"
        )

    if int(comparison.to_numpy().sum()) != len(assignments):

        raise ValueError(
            "Cluster comparison count mismatch"
        )

    kmeans_similarity.insert(
        0,
        "Algorithm",
        "K-Means"
    )

    hierarchical_similarity.insert(
        0,
        "Algorithm",
        "Hierarchical"
    )

    similarity_summary = pd.concat(
        [
            kmeans_similarity,
            hierarchical_similarity
        ],
        ignore_index=True
    )

    similarity_summary.to_csv(
        REPORT_DIR / "intra_cluster_similarity.csv",
        index=False
    )

    np.save(
        MODEL_DIR / "hierarchical_linkage.npy",
        linkage_matrix
    )

    metrics = {
        "primary_algorithm": "K-Means",
        "validation_algorithm": "Hierarchical",
        "linkage_method": "Ward",
        "distance_metric": "Euclidean",
        "similarity_metric": "Cosine Similarity",
        "training_learners": int(len(X_train)),
        "encoded_features": int(len(feature_names)),
        "cluster_count": selected_k,
        "kmeans_silhouette_score": float(kmeans_score),
        "hierarchical_silhouette_score": float(
            hierarchical_score
        ),
        "kmeans_intra_cluster_similarity": float(
            kmeans_mean
        ),
        "hierarchical_intra_cluster_similarity": float(
            hierarchical_mean
        ),
        "adjusted_rand_index": float(
            agreement_score
        ),
        "higher_silhouette_algorithm": (
            "K-Means"
            if kmeans_score > hierarchical_score
            else "Hierarchical"
            if hierarchical_score > kmeans_score
            else "Tie"
        )
    }

    with open(
        REPORT_DIR / "validation_metrics.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            metrics,
            file,
            indent=4,
            allow_nan=False
        )

    create_dendrogram(
        linkage_matrix
    )

    create_comparison_chart(
        metrics
    )

    create_agreement_chart(
        comparison
    )

    print(
        "\n========== MODEL VALIDATION RESULTS ==========\n"
    )

    for key, value in metrics.items():

        if isinstance(value, float):

            print(f"{key}: {value:.6f}")

        else:

            print(f"{key}: {value}")

    print(
        "\n========== INTRA-CLUSTER SIMILARITY ==========\n"
    )

    print(
        similarity_summary.round(4).to_string(
            index=False
        )
    )

    print(
        "\n========== CLUSTER AGREEMENT ==========\n"
    )

    print(
        comparison.to_string()
    )

    print(
        "\nSUCCESS: Hierarchical clustering and validation completed"
    )

    return metrics


if __name__ == "__main__":

    run_hierarchical()
