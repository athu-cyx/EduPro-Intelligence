from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd

from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits
from src.clustering import load_features

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "processed"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports" / "recommendations"

WEIGHTS = {
    "ContentScore": 0.35,
    "ClusterScore": 0.30,
    "SimilarityScore": 0.20,
    "RatingScore": 0.15
}

NEIGHBOR_COUNT = 30

LEVELS = [
    "Beginner",
    "Intermediate",
    "Advanced"
]


from src.recommendation_engine import (
    RecommendationEngine,
    WEIGHTS,
    NEIGHBOR_COUNT,
    LEVELS,
)



def get_learning_path(
    recommendations,
    category=None
):

    if recommendations.empty:
        return recommendations.copy().assign(
            PathStep=pd.Series(dtype=int)
        )

    ranked = recommendations.sort_values(
        "Rank"
    )

    if category is None:
        category = ranked.iloc[0]["CourseCategory"]

    selected = ranked[
        ranked["CourseCategory"] == category
    ]

    parts = []

    for level in LEVELS:

        candidates = selected[
            selected["CourseLevel"] == level
        ]

        if not candidates.empty:
            parts.append(candidates.head(1))

    if not parts:
        return ranked.head(0).assign(
            PathStep=pd.Series(dtype=int)
        )

    path = pd.concat(
        parts,
        ignore_index=True
    )

    path["PathStep"] = np.arange(
        1,
        len(path) + 1
    )

    return path


def validate_recommendations(
    recommendations,
    merged,
    engine
):

    if recommendations.empty:
        raise ValueError("No recommendations generated")

    if recommendations.duplicated(
        ["UserID", "CourseID"]
    ).any():
        raise ValueError("Duplicate recommendations")

    history = merged[
        ["UserID", "CourseID"]
    ].astype(str).drop_duplicates()

    overlap = recommendations[
        ["UserID", "CourseID"]
    ].merge(
        history,
        on=["UserID", "CourseID"],
        how="inner"
    )

    if not overlap.empty:
        raise ValueError(
            "Already enrolled courses recommended"
        )

    score_columns = list(WEIGHTS) + [
        "RecommendationScore"
    ]

    for column in score_columns:

        values = recommendations[column]

        if not np.isfinite(values).all():
            raise ValueError(
                f"Invalid score: {column}"
            )

        if not values.between(
            -1e-9,
            1 + 1e-9
        ).all():
            raise ValueError(
                f"Score outside valid range: {column}"
            )

    expected = int(
        engine.interactions.size
        - engine.interactions.sum()
    )

    if len(recommendations) != expected:
        raise ValueError(
            "Recommendation candidate count mismatch"
        )

    print("Duplicate recommendations: 0")
    print("Already enrolled recommendations: 0")
    print("Invalid recommendation scores: 0")
    print("Candidate count validation: PASSED")


def run_recommendations():

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print(
        "\n========== RECOMMENDATION ENGINE ==========\n"
    )

    courses = pd.read_csv(
        DATA_DIR / "cleaned_courses.csv",
        dtype={"CourseID": str}
    )

    merged = pd.read_csv(
        DATA_DIR / "integrated_dataset.csv",
        dtype={
            "UserID": str,
            "CourseID": str
        }
    )

    profiles = pd.read_csv(
        DATA_DIR / "learner_profiles.csv",
        dtype={"UserID": str}
    )

    X, feature_ids, _, training_mask = (
        load_features()
    )

    model = joblib.load(
        MODEL_DIR / "kmeans.joblib"
    )

    labels = model.predict(X)

    engine = RecommendationEngine(
        courses=courses,
        merged=merged,
        user_ids=profiles["UserID"].to_numpy(),
        X=X,
        feature_user_ids=feature_ids,
        labels=labels
    )

    recommendations = []
    learning_paths = []

    total = len(profiles)

    with threadpool_limits(limits=1):

        for i, user_id in enumerate(
            profiles["UserID"],
            start=1
        ):

            ranked = engine.rank(user_id)

            if not ranked.empty:

                recommendations.append(ranked)

                path = get_learning_path(ranked)

                if not path.empty:
                    learning_paths.append(path)

            if i % 500 == 0 or i == total:

                print(
                    f"Processed learners: {i:,}/{total:,}"
                )

    if not recommendations:
        raise ValueError("No eligible courses found")

    results = pd.concat(
        recommendations,
        ignore_index=True
    )

    paths = (
        pd.concat(
            learning_paths,
            ignore_index=True
        )
        if learning_paths
        else results.head(0).assign(
            PathStep=pd.Series(dtype=int)
        )
    )

    validate_recommendations(
        results,
        merged,
        engine
    )

    results.to_csv(
        DATA_DIR / "course_recommendations.csv",
        index=False,
        encoding="utf-8-sig"
    )

    paths.to_csv(
        DATA_DIR / "personalized_learning_paths.csv",
        index=False,
        encoding="utf-8-sig"
    )

    top_five = results[
        results["Rank"] <= 5
    ]

    summary = {
        "total_learners": total,
        "learners_with_recommendations": int(
            results["UserID"].nunique()
        ),
        "total_ranked_candidates": int(len(results)),
        "top_five_recommendations": int(len(top_five)),
        "learners_with_learning_paths": int(
            paths["UserID"].nunique()
        ),
        "learning_path_courses": int(len(paths)),
        "average_recommendation_score": float(
            top_five["RecommendationScore"].mean()
        ),
        "similar_learner_neighbors": NEIGHBOR_COUNT,
        "weights": WEIGHTS,
        "already_enrolled_courses_excluded": True
    }

    with open(
        REPORT_DIR / "recommendation_summary.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            summary,
            file,
            indent=4,
            allow_nan=False
        )

    print(
        "\n========== RECOMMENDATION SUMMARY ==========\n"
    )

    for key, value in summary.items():
        print(f"{key}: {value}")

    sample_user = results.iloc[0]["UserID"]

    sample = results[
        (results["UserID"] == sample_user)
        & (results["Rank"] <= 5)
    ]

    print(
        f"\n========== SAMPLE LEARNER: {sample_user} ==========\n"
    )

    print(
        sample[
            [
                "Rank",
                "CourseName",
                "CourseCategory",
                "CourseLevel",
                "RecommendationScore"
            ]
        ].round(4).to_string(index=False)
    )

    print(
        "\n========== SAMPLE LEARNING PATH ==========\n"
    )

    print(
        paths.loc[
            paths["UserID"] == sample_user,
            [
                "PathStep",
                "CourseName",
                "CourseCategory",
                "CourseLevel"
            ]
        ].to_string(index=False)
    )

    print(
        "\nSUCCESS: Personalized recommendation engine completed"
    )

    return results, paths


if __name__ == "__main__":

    run_recommendations()
