from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "processed"

FEATURE_COLUMNS = [
    "TotalCourses",
    "AverageCoursesPerCategory",
    "EnrollmentFrequency",
    "PreferredCategory",
    "PreferredLevel",
    "AverageCourseRating",
    "AverageSpending",
    "DiversityScore",
    "LearningDepthIndex"
]


def preferred_value(data, column):
    counts = (
        data.groupby(["UserID", column])
        .size()
        .rename("Count")
        .reset_index()
    )

    counts = counts.sort_values(
        ["UserID", "Count", column],
        ascending=[True, False, True]
    )

    return (
        counts.drop_duplicates("UserID")
        .set_index("UserID")[column]
    )


def observation_months(data):
    if data.empty:
        return 1

    first = data["TransactionDate"].min()
    last = data["TransactionDate"].max()

    months = (
        (last.year - first.year) * 12
        + last.month - first.month
        + 1
    )

    return max(months, 1)


def build_learner_profiles(users, merged):
    users = users.copy()
    merged = merged.copy()

    merged["TransactionDate"] = pd.to_datetime(
        merged["TransactionDate"],
        errors="raise"
    )

    months = observation_months(merged)

    profiles = users[
        ["UserID", "Age", "Gender"]
    ].set_index("UserID").copy()

    # Distinct enrollments prevent repeated purchases
    # from inflating course diversity and preferences.

    enrollments = merged.drop_duplicates(
        subset=["UserID", "CourseID"]
    ).copy()

    course_groups = enrollments.groupby("UserID")
    transaction_groups = merged.groupby("UserID")

    # Engagement features

    profiles["TotalCourses"] = (
        course_groups["CourseID"]
        .nunique()
        .reindex(profiles.index, fill_value=0)
    )

    profiles["TotalTransactions"] = (
        transaction_groups.size()
        .reindex(profiles.index, fill_value=0)
    )

    profiles["DiversityScore"] = (
        course_groups["CourseCategory"]
        .nunique()
        .reindex(profiles.index, fill_value=0)
    )

    profiles["AverageCoursesPerCategory"] = (
        profiles["TotalCourses"]
        .div(
            profiles["DiversityScore"]
            .replace(0, np.nan)
        )
        .fillna(0)
    )

    profiles["EnrollmentFrequency"] = (
        profiles["TotalTransactions"] / months
    )

    # Preference features

    profiles["PreferredCategory"] = (
        preferred_value(
            enrollments,
            "CourseCategory"
        )
        .reindex(profiles.index)
        .fillna("Unknown")
    )

    profiles["PreferredLevel"] = (
        preferred_value(
            enrollments,
            "CourseLevel"
        )
        .reindex(profiles.index)
        .fillna("Unknown")
    )

    profiles["AverageCourseRating"] = (
        course_groups["CourseRating"]
        .mean()
        .reindex(profiles.index)
    )

    # Behavioral features

    profiles["AverageSpending"] = (
        transaction_groups["Amount"]
        .mean()
        .reindex(profiles.index)
    )

    profiles["TotalSpending"] = (
        transaction_groups["Amount"]
        .sum()
        .reindex(profiles.index, fill_value=0)
    )

    # Course-level counts

    level_counts = pd.crosstab(
        enrollments["UserID"],
        enrollments["CourseLevel"]
    )

    level_counts = level_counts.reindex(
        index=profiles.index,
        columns=[
            "Beginner",
            "Intermediate",
            "Advanced"
        ],
        fill_value=0
    )

    profiles["BeginnerCourses"] = (
        level_counts["Beginner"]
    )

    profiles["IntermediateCourses"] = (
        level_counts["Intermediate"]
    )

    profiles["AdvancedCourses"] = (
        level_counts["Advanced"]
    )

    # Smoothed advanced-to-beginner ratio.
    # Smoothing avoids division by zero.

    profiles["LearningDepthIndex"] = (
        (profiles["AdvancedCourses"] + 1)
        / (profiles["BeginnerCourses"] + 1)
    )

    profiles.loc[
        profiles["TotalCourses"].eq(0),
        "LearningDepthIndex"
    ] = np.nan

    # Identify sparse learning histories for preprocessing.

    profiles["SparseEnrollment"] = (
        profiles["TotalCourses"] <= 1
    )

    profiles["ObservationMonths"] = months

    return profiles.reset_index()


def validate_profiles(profiles, users, merged):

    if len(profiles) != len(users):
        raise ValueError("Learner count mismatch")

    if profiles["UserID"].duplicated().any():
        raise ValueError("Duplicate learner profiles")

    missing_features = [
        column for column in FEATURE_COLUMNS
        if column not in profiles.columns
    ]

    if missing_features:
        raise ValueError(
            f"Missing features: {missing_features}"
        )

    active = profiles[
        profiles["TotalCourses"] > 0
    ]

    if active[FEATURE_COLUMNS].isna().any().any():
        raise ValueError(
            "Missing engineered features in active profiles"
        )

    if (
        profiles["DiversityScore"]
        > profiles["TotalCourses"]
    ).any():
        raise ValueError("Invalid diversity score")

    level_totals = (
        profiles["BeginnerCourses"]
        + profiles["IntermediateCourses"]
        + profiles["AdvancedCourses"]
    )

    if not level_totals.eq(
        profiles["TotalCourses"]
    ).all():
        raise ValueError("Course-level count mismatch")

    if profiles["TotalTransactions"].sum() != len(merged):
        raise ValueError("Transaction aggregation mismatch")

    if not np.isclose(
        profiles["TotalSpending"].sum(),
        merged["Amount"].sum()
    ):
        raise ValueError("Spending aggregation mismatch")

    numerical = active.select_dtypes(
        include="number"
    )

    if not np.isfinite(
        numerical.to_numpy(dtype=float)
    ).all():
        raise ValueError(
            "Invalid numerical features"
        )

    print("SUCCESS: All feature validation checks passed")


def run_feature_engineering():

    print("\n========== FEATURE ENGINEERING ==========\n")

    users = pd.read_csv(
        DATA_DIR / "cleaned_users.csv"
    )

    merged = pd.read_csv(
        DATA_DIR / "integrated_dataset.csv",
        parse_dates=["TransactionDate"]
    )

    profiles = build_learner_profiles(
        users,
        merged
    )

    validate_profiles(
        profiles,
        users,
        merged
    )

    output_path = (
        DATA_DIR / "learner_profiles.csv"
    )

    profiles.to_csv(
        output_path,
        index=False,
        encoding="utf-8-sig"
    )

    print("\n========== FEATURE SUMMARY ==========\n")

    print(f"Learner profiles: {len(profiles):,}")
    print(f"Required features: {len(FEATURE_COLUMNS)}/9")
    print(f"Total columns: {len(profiles.columns)}")

    print(
        "Observation months:",
        profiles["ObservationMonths"].iloc[0]
    )

    print(
        "Sparse enrollment profiles:",
        profiles["SparseEnrollment"].sum()
    )

    print(
        "Learners without enrollments:",
        profiles["TotalCourses"].eq(0).sum()
    )

    print(
        "Duplicate learner IDs:",
        profiles["UserID"].duplicated().sum()
    )

    print("\n========== ENGINEERED FEATURES ==========\n")

    for number, feature in enumerate(
        FEATURE_COLUMNS,
        start=1
    ):
        print(f"{number}. {feature}")

    print("\n========== NUMERICAL SUMMARY ==========\n")

    print(
        profiles[
            [
                "TotalCourses",
                "AverageCoursesPerCategory",
                "EnrollmentFrequency",
                "AverageCourseRating",
                "AverageSpending",
                "DiversityScore",
                "LearningDepthIndex"
            ]
        ].describe().round(2).to_string()
    )

    print("\n========== PREFERRED CATEGORIES ==========\n")

    print(
        profiles["PreferredCategory"]
        .value_counts()
        .to_string()
    )

    print("\n========== PREFERRED LEVELS ==========\n")

    print(
        profiles["PreferredLevel"]
        .value_counts()
        .to_string()
    )

    print(f"\nSaved: {output_path}")

    print(
        "\nSUCCESS: Feature engineering completed"
    )

    return profiles


if __name__ == "__main__":
    run_feature_engineering()
