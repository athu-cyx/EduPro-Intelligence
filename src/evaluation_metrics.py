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


def popularity_recommendations(engine, user_id):

    row = engine.user_index[user_id]

    candidates = np.flatnonzero(
        engine.interactions[row] == 0
    )

    popularity = engine.global_popularity[
        candidates
    ]

    ranking = np.argsort(
        -popularity,
        kind="stable"
    )

    selected = candidates[
        ranking[:TOP_K]
    ]

    return (
        engine.courses.iloc[selected]["CourseID"]
        .astype(str)
        .tolist()
    )


def precision_at_k(recommended, actual):

    if not recommended:
        return 0.0

    hits = len(
        set(recommended) & actual
    )

    return hits / TOP_K


def hit_rate(recommended, actual):

    return int(
        bool(set(recommended) & actual)
    )


def evaluate_recommendations(engine, train, test):

    train_history = (
        train.groupby("UserID")["CourseID"]
        .agg(set)
        .to_dict()
    )

    test_history = (
        test.groupby("UserID")["CourseID"]
        .agg(set)
        .to_dict()
    )

    results = []

    skipped_no_history = 0
    skipped_no_new_courses = 0

    print("\n========== RECOMMENDATION EVALUATION ==========\n")

    for user_id, test_courses in test_history.items():

        if user_id not in train_history:

            skipped_no_history += 1

            continue

        actual_courses = (
            test_courses - train_history[user_id]
        )

        if not actual_courses:

            skipped_no_new_courses += 1

            continue

        personalized = (
            engine.rank(user_id)
            .head(TOP_K)["CourseID"]
            .astype(str)
            .tolist()
        )

        baseline = popularity_recommendations(
            engine,
            user_id
        )

        if (
            set(personalized)
            & train_history[user_id]
        ):
            raise ValueError(
                "Previously enrolled course recommended"
            )

        if (
            set(baseline)
            & train_history[user_id]
        ):
            raise ValueError(
                "Invalid baseline recommendation"
            )

        results.append({
            "UserID": user_id,
            "ActualNewCourses": len(actual_courses),
            "PersonalizedPrecisionAt5": precision_at_k(
                personalized,
                actual_courses
            ),
            "BaselinePrecisionAt5": precision_at_k(
                baseline,
                actual_courses
            ),
            "PersonalizedHit": hit_rate(
                personalized,
                actual_courses
            ),
            "BaselineHit": hit_rate(
                baseline,
                actual_courses
            )
        })

    if not results:

        raise ValueError(
            "No eligible learners for evaluation"
        )

    results = pd.DataFrame(results)

    if results["UserID"].duplicated().any():

        raise ValueError(
            "Duplicate evaluation learners"
        )

    skipped = {
        "test_learners": len(test_history),
        "skipped_no_training_history": skipped_no_history,
        "skipped_no_new_courses": skipped_no_new_courses,
        "evaluated_learners": int(len(results))
    }

    if (
        len(results)
        + skipped_no_history
        + skipped_no_new_courses
        != len(test_history)
    ):
        raise ValueError(
            "Evaluation learner count mismatch"
        )

    return results, skipped


def calculate_metrics(results):

    personalized_precision = float(
        results["PersonalizedPrecisionAt5"].mean()
    )

    baseline_precision = float(
        results["BaselinePrecisionAt5"].mean()
    )

    personalized_hit_rate = float(
        results["PersonalizedHit"].mean()
    )

    baseline_hit_rate = float(
        results["BaselineHit"].mean()
    )

    absolute_lift = (
        personalized_hit_rate - baseline_hit_rate
    ) * 100

    relative_lift = (
        (
            personalized_hit_rate - baseline_hit_rate
        ) / baseline_hit_rate * 100
        if baseline_hit_rate > 0
        else None
    )

    return {
        "top_k": TOP_K,
        "personalized_precision_at_5": personalized_precision,
        "baseline_precision_at_5": baseline_precision,
        "personalized_hit_rate_at_5": personalized_hit_rate,
        "baseline_hit_rate_at_5": baseline_hit_rate,
        "engagement_lift_proxy_percent": relative_lift,
        "absolute_hit_rate_lift_percentage_points": absolute_lift,
        "engagement_proxy_definition": (
            "Relative improvement in future enrollment "
            "HitRate@5 compared with popularity baseline"
        )
    }


def create_evaluation_chart(metrics):

    labels = [
        "Precision@5",
        "Hit Rate@5"
    ]

    personalized = [
        metrics["personalized_precision_at_5"] * 100,
        metrics["personalized_hit_rate_at_5"] * 100
    ]

    baseline = [
        metrics["baseline_precision_at_5"] * 100,
        metrics["baseline_hit_rate_at_5"] * 100
    ]

    x = np.arange(len(labels))

    fig, ax = plt.subplots(
        figsize=(11, 7)
    )

    fig.patch.set_facecolor("#F8FAFC")
    ax.set_facecolor("#FFFFFF")

    width = 0.32

    bars1 = ax.bar(
        x - width / 2,
        baseline,
        width,
        color="#94A3B8",
        label="Popularity Baseline"
    )

    bars2 = ax.bar(
        x + width / 2,
        personalized,
        width,
        color="#6366F1",
        label="Personalized Engine"
    )

    ax.bar_label(
        bars1,
        fmt="%.2f%%",
        padding=5
    )

    ax.bar_label(
        bars2,
        fmt="%.2f%%",
        padding=5
    )

    ax.set_xticks(x)
    ax.set_xticklabels(labels)

    ax.set_title(
        "EduPro - Recommendation Performance",
        fontsize=18,
        fontweight="bold",
        pad=20
    )

    ax.set_ylabel("Score (%)")

    upper = max(
        max(personalized),
        max(baseline),
        5
    )

    ax.set_ylim(0, upper * 1.30)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.grid(
        axis="y",
        alpha=0.25
    )

    ax.set_axisbelow(True)
    ax.legend()

    fig.tight_layout()

    fig.savefig(
        REPORT_DIR / "recommendation_performance.png",
        dpi=180,
        bbox_inches="tight"
    )

    plt.close(fig)

