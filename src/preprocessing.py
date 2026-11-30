from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import (
    StandardScaler,
    OneHotEncoder
)
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "processed"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports" / "preprocessing"

NUMERICAL_FEATURES = [
    "TotalCourses",
    "AverageCoursesPerCategory",
    "EnrollmentFrequency",
    "AverageCourseRating",
    "AverageSpending",
    "DiversityScore",
    "LearningDepthIndex"
]

CATEGORICAL_FEATURES = [
    "PreferredCategory",
    "PreferredLevel"
]

ALL_FEATURES = (
    NUMERICAL_FEATURES
    + CATEGORICAL_FEATURES
)

MIN_COURSES_FOR_TRAINING = 2


def create_preprocessor():

    numerical_pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="median")
        ),
        (
            "scaler",
            StandardScaler()
        )
    ])

    categorical_pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(
                strategy="constant",
                fill_value="Unknown"
            )
        ),
        (
            "encoder",
            OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=False
            )
        )
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numeric",
                numerical_pipeline,
                NUMERICAL_FEATURES
            ),
            (
                "categorical",
                categorical_pipeline,
                CATEGORICAL_FEATURES
            )
        ],
        remainder="drop"
    )

    return preprocessor


def prepare_features(profiles):

    required_columns = [
        "UserID",
        "Age",
        "Gender"
    ] + ALL_FEATURES

    missing_columns = [
        col for col in required_columns
        if col not in profiles.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing columns: {missing_columns}"
        )

    if profiles["UserID"].isna().any():
        raise ValueError("Missing learner IDs")

    if profiles["UserID"].duplicated().any():
        raise ValueError("Duplicate learner profiles")

    profiles = profiles.copy()

    for column in NUMERICAL_FEATURES:
        profiles[column] = pd.to_numeric(
            profiles[column],
            errors="raise"
        )

    profiles[NUMERICAL_FEATURES] = (
        profiles[NUMERICAL_FEATURES]
        .replace([np.inf, -np.inf], np.nan)
    )

    if profiles["TotalCourses"].isna().any():
        raise ValueError("Missing course counts")

    if profiles["TotalCourses"].lt(0).any():
        raise ValueError("Negative course counts")

    for column in CATEGORICAL_FEATURES:
        profiles[column] = (
            profiles[column]
            .fillna("Unknown")
            .astype(str)
            .str.strip()
            .replace("", "Unknown")
        )

    # Preserve every learner profile.
    # Users without enrollment history are not
    # included in behavioral clustering.

    active_profiles = profiles[
        profiles["TotalCourses"] > 0
    ].copy().reset_index(drop=True)

    # Sparse learners are retained for prediction,
    # but excluded from fitting the model.

    training_mask = (
        active_profiles["TotalCourses"]
        >= MIN_COURSES_FOR_TRAINING
    ).to_numpy()

    if training_mask.sum() < 3:
        raise ValueError(
            "Insufficient reliable learner profiles"
        )

    return active_profiles, training_mask


def fit_preprocessing(profiles):

    active_profiles, training_mask = (
        prepare_features(profiles)
    )

    training_profiles = active_profiles.loc[
        training_mask,
        ALL_FEATURES
    ]

    if training_profiles[
        NUMERICAL_FEATURES
    ].isna().all().any():
        raise ValueError(
            "A numerical feature is entirely missing"
        )

    preprocessor = create_preprocessor()

    preprocessor.fit(training_profiles)

    feature_matrix = preprocessor.transform(
        active_profiles[ALL_FEATURES]
    )

    feature_names = (
        preprocessor.get_feature_names_out()
    )

    feature_matrix = np.asarray(
        feature_matrix,
        dtype=np.float64
    )

    if not np.isfinite(feature_matrix).all():
        raise ValueError(
            "Non-finite values in feature matrix"
        )

    if feature_matrix.shape[0] != len(
        active_profiles
    ):
        raise ValueError(
            "Learner count mismatch"
        )

    return (
        preprocessor,
        feature_matrix,
        feature_names,
        active_profiles,
        training_mask
    )


def save_preprocessing_results(
    profiles,
    preprocessor,
    feature_matrix,
    feature_names,
    active_profiles,
    training_mask
):

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    joblib.dump(
        preprocessor,
        MODEL_DIR / "preprocessor.joblib"
    )

    np.savez_compressed(
        DATA_DIR / "preprocessed_features.npz",
        X=feature_matrix,
        user_ids=active_profiles[
            "UserID"
        ].astype(str).to_numpy(dtype=str),
        feature_names=np.asarray(
            feature_names,
            dtype=str
        ),
        training_mask=training_mask
    )

    processed_df = pd.DataFrame(
        feature_matrix,
        columns=feature_names
    )

    processed_df.insert(
        0,
        "UserID",
        active_profiles["UserID"].to_numpy()
    )

    processed_df.insert(
        1,
        "EligibleForTraining",
        training_mask
    )

    processed_df.to_csv(
        DATA_DIR / "preprocessed_features.csv",
        index=False,
        encoding="utf-8-sig"
    )

    learner_status = profiles[
        ["UserID", "TotalCourses"]
    ].copy()

    learner_status["ProfileStatus"] = np.select(
        [
            learner_status["TotalCourses"].eq(0),
            learner_status["TotalCourses"].lt(
                MIN_COURSES_FOR_TRAINING
            )
        ],
        [
            "No Enrollment History",
            "Sparse History"
        ],
        default="Reliable History"
    )

    learner_status.to_csv(
        DATA_DIR / "learner_profile_status.csv",
        index=False
    )

    summary = {
        "total_learners": int(len(profiles)),
        "active_learners": int(
            len(active_profiles)
        ),
        "training_learners": int(
            training_mask.sum()
        ),
        "sparse_learners": int(
            (~training_mask).sum()
        ),
        "learners_without_enrollments": int(
            profiles["TotalCourses"].eq(0).sum()
        ),
        "original_features": len(ALL_FEATURES),
        "numerical_features": len(
            NUMERICAL_FEATURES
        ),
        "categorical_features": len(
            CATEGORICAL_FEATURES
        ),
        "encoded_features": int(
            feature_matrix.shape[1]
        ),
        "missing_values_after_preprocessing": int(
            np.isnan(feature_matrix).sum()
        ),
        "minimum_courses_for_training": (
            MIN_COURSES_FOR_TRAINING
        ),
        "normalization": "StandardScaler",
        "encoding": "OneHotEncoder",
        "demographics_used_for_clustering": False,
        "feature_names": feature_names.tolist()
    }

    with open(
        REPORT_DIR / "preprocessing_summary.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(summary, file, indent=4)

    return summary


def run_preprocessing():

    print(
        "\n========== DATA PREPROCESSING ==========\n"
    )

    profiles = pd.read_csv(
        DATA_DIR / "learner_profiles.csv"
    )

    (
        preprocessor,
        feature_matrix,
        feature_names,
        active_profiles,
        training_mask
    ) = fit_preprocessing(profiles)

    print("Numerical normalization: SUCCESS")
    print("Categorical encoding: SUCCESS")
    print("Sparse history handling: SUCCESS")

    summary = save_preprocessing_results(
        profiles,
        preprocessor,
        feature_matrix,
        feature_names,
        active_profiles,
        training_mask
    )

    print(
        "\n========== PREPROCESSING SUMMARY ==========\n"
    )

    for key, value in summary.items():
        if key != "feature_names":
            print(f"{key}: {value}")

    print("\n========== MATRIX VALIDATION ==========\n")

    print(
        "Feature matrix shape:",
        feature_matrix.shape
    )

    print(
        "Training matrix shape:",
        feature_matrix[training_mask].shape
    )

    print(
        "All numerical values finite:",
        np.isfinite(feature_matrix).all()
    )

    print("\n========== GENERATED FILES ==========\n")

    print("models/preprocessor.joblib")
    print("data/processed/preprocessed_features.npz")
    print("data/processed/preprocessed_features.csv")
    print("data/processed/learner_profile_status.csv")
    print("reports/preprocessing/preprocessing_summary.json")

    print(
        "\nSUCCESS: Data preprocessing completed"
    )

    return summary


if __name__ == "__main__":
    run_preprocessing()
