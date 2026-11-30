from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from threadpoolctl import threadpool_limits

from src.feature_engineering import build_learner_profiles
from src.preprocessing import fit_preprocessing
from src.clustering import select_clusters
from src.recommendation import RecommendationEngine

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "processed"
REPORT_DIR = ROOT / "reports" / "evaluation"

TOP_K = 5
TRAIN_RATIO = 0.80


from src.evaluation_metrics import (
    popularity_recommendations,
    precision_at_k,
    hit_rate,
    evaluate_recommendations,
    calculate_metrics,
    create_evaluation_chart,
)

def load_data():

    users = pd.read_csv(
        DATA_DIR / "cleaned_users.csv",
        dtype={"UserID": str}
    )

    courses = pd.read_csv(
        DATA_DIR / "cleaned_courses.csv",
        dtype={"CourseID": str}
    )

    transactions = pd.read_csv(
        DATA_DIR / "integrated_dataset.csv",
        dtype={
            "UserID": str,
            "CourseID": str
        },
        parse_dates=["TransactionDate"]
    )

    return users, courses, transactions


def chronological_split(transactions):

    transactions = transactions.sort_values(
        "TransactionDate"
    ).copy()

    dates = transactions["TransactionDate"].dt.normalize()

    daily_counts = (
        transactions.groupby(dates)
        .size()
        .sort_index()
    )

    if len(daily_counts) < 2:
        raise ValueError(
            "Insufficient transaction dates"
        )

    cumulative = daily_counts.cumsum().iloc[:-1]

    target = len(transactions) * TRAIN_RATIO

    cutoff = (
        cumulative.sub(target)
        .abs()
        .idxmin()
    )

    train = transactions.loc[
        dates <= cutoff
    ].copy()

    test = transactions.loc[
        dates > cutoff
    ].copy()

    if train.empty or test.empty:
        raise ValueError("Invalid dataset split")

    if (
        train["TransactionDate"].max()
        >= test["TransactionDate"].min()
    ):
        raise ValueError(
            "Temporal data leakage detected"
        )

    if len(train) + len(test) != len(transactions):
        raise ValueError(
            "Transaction count mismatch"
        )

    return train, test, cutoff


def build_evaluation_engine(users, courses, train):

    print("\nTraining historical learner profiles...")

    profiles = build_learner_profiles(
        users,
        train
    )

    (
        preprocessor,
        X,
        feature_names,
        active_profiles,
        training_mask
    ) = fit_preprocessing(profiles)

    X_train = X[training_mask]

    print(
        f"Reliable training learners: {len(X_train):,}"
    )

    model, results, best_k, elbow_k = (
        select_clusters(
            X_train,
            verbose=False
        )
    )

    labels = model.predict(X)

    engine = RecommendationEngine(
        courses=courses,
        merged=train,
        user_ids=users["UserID"].to_numpy(),
        X=X,
        feature_user_ids=active_profiles[
            "UserID"
        ].astype(str).to_numpy(),
        labels=labels
    )

    model_info = {
        "evaluation_clusters": int(best_k),
        "evaluation_elbow_candidate": elbow_k,
        "evaluation_training_learners": int(
            training_mask.sum()
        ),
        "evaluation_active_learners": int(
            len(active_profiles)
        )
    }

    print("Historical model training: PASSED")

    return engine, model_info












def load_clustering_metrics():

    path = (
        ROOT / "reports" / "hierarchical"
        / "validation_metrics.json"
    )

    with open(
        path,
        "r",
        encoding="utf-8"
    ) as file:

        metrics = json.load(file)

    return {
        "silhouette_score": metrics[
            "kmeans_silhouette_score"
        ],
        "intra_cluster_similarity": metrics[
            "kmeans_intra_cluster_similarity"
        ],
        "hierarchical_silhouette_score": metrics[
            "hierarchical_silhouette_score"
        ],
        "hierarchical_intra_cluster_similarity": metrics[
            "hierarchical_intra_cluster_similarity"
        ],
        "adjusted_rand_index": metrics[
            "adjusted_rand_index"
        ]
    }




def run_evaluation():

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("\n========== EDUPRO MODEL EVALUATION ==========\n")

    users, courses, transactions = load_data()

    train, test, cutoff = chronological_split(
        transactions
    )

    print(f"Total transactions: {len(transactions):,}")
    print(f"Training transactions: {len(train):,}")
    print(f"Testing transactions: {len(test):,}")
    print(f"Training cutoff date: {cutoff.date()}")
    print("Temporal split validation: PASSED")

    with threadpool_limits(limits=1):

        engine, model_info = build_evaluation_engine(
            users,
            courses,
            train
        )

        results, skipped = evaluate_recommendations(
            engine,
            train,
            test
        )

    recommendation_metrics = calculate_metrics(
        results
    )

    clustering_metrics = load_clustering_metrics()

    metrics = {
        "evaluation_method": "Global chronological holdout",
        "total_transactions": int(len(transactions)),
        "training_transactions": int(len(train)),
        "testing_transactions": int(len(test)),
        "actual_training_ratio": len(train) / len(transactions),
        "training_cutoff_date": str(cutoff.date()),
        "first_testing_date": str(
            test["TransactionDate"].min().date()
        ),
        **model_info,
        **skipped,
        **clustering_metrics,
        **recommendation_metrics,
        "actual_engagement_lift_measured": False,
        "evaluation_limitations": [
            "Enrollment transactions are an engagement proxy.",
            "Evaluation excludes learners without prior history.",
            "Previously enrolled courses are excluded.",
            "Course rating timestamps are unavailable.",
            "Course metadata is assumed available at prediction time.",
            "Clustering scores are internal validation metrics."
        ]
    }

    results.to_csv(
        REPORT_DIR / "learner_evaluation.csv",
        index=False,
        encoding="utf-8-sig"
    )

    with open(
        REPORT_DIR / "evaluation_metrics.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            metrics,
            file,
            indent=4,
            allow_nan=False
        )

    create_evaluation_chart(metrics)

    print("\n========== FINAL REQUIRED METRICS ==========\n")

    print(
        f"Silhouette Score: "
        f"{metrics['silhouette_score']:.6f}"
    )

    print(
        f"Intra-Cluster Similarity: "
        f"{metrics['intra_cluster_similarity']:.6f}"
    )

    print(
        f"Recommendation Precision@5: "
        f"{metrics['personalized_precision_at_5']:.4%}"
    )

    print(
        f"Baseline Precision@5: "
        f"{metrics['baseline_precision_at_5']:.4%}"
    )

    print(
        f"Personalized Hit Rate@5: "
        f"{metrics['personalized_hit_rate_at_5']:.4%}"
    )

    print(
        f"Baseline Hit Rate@5: "
        f"{metrics['baseline_hit_rate_at_5']:.4%}"
    )

    lift = metrics["engagement_lift_proxy_percent"]

    if lift is None:

        print(
            "Relative Engagement Lift: Undefined "
            "(zero baseline hit rate)"
        )

    else:

        print(
            f"Engagement Lift Proxy: {lift:.4f}%"
        )

    print("\n========== EVALUATION COVERAGE ==========\n")

    for key, value in skipped.items():
        print(f"{key}: {value}")

    print("\n========== VALIDATION ==========\n")

    print("Historical model retraining: PASSED")
    print("Chronological separation: PASSED")
    print("Baseline comparison: COMPLETED")
    print("Required evaluation metrics: 4/4 implemented")

    print(
        "\nSUCCESS: Evaluation and validation completed"
    )

    return metrics


if __name__ == "__main__":

    run_evaluation()
