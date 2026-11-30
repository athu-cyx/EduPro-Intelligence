from pathlib import Path
import pandas as pd
from src.data_loader import load_data, validate_data

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "data" / "processed"


def clean_text(df):
    df = df.copy()

    for col in df.select_dtypes(
        include=["object", "string"]
    ).columns:
        df[col] = df[col].astype("string").str.strip()

    return df


def clean_data(users, courses, transactions):
    users = clean_text(users)
    courses = clean_text(courses)
    transactions = clean_text(transactions)

    users = users.drop_duplicates().copy()
    courses = courses.drop_duplicates().copy()
    transactions = transactions.drop_duplicates().copy()

    users = users[[
        "UserID",
        "Age",
        "Gender"
    ]].copy()

    course_columns = [
        "CourseID",
        "CourseCategory",
        "CourseType",
        "CourseLevel",
        "CourseRating"
    ]

    if "CourseName" in courses.columns:
        course_columns.append("CourseName")

    courses = courses[course_columns].copy()

    transaction_columns = [
        "UserID",
        "CourseID",
        "TransactionDate",
        "Amount"
    ]

    if "TransactionID" in transactions.columns:
        transaction_columns.append("TransactionID")

    transactions = transactions[
        transaction_columns
    ].copy()

    users["Age"] = pd.to_numeric(
        users["Age"], errors="coerce"
    )

    courses["CourseRating"] = pd.to_numeric(
        courses["CourseRating"], errors="coerce"
    )

    transactions["Amount"] = pd.to_numeric(
        transactions["Amount"], errors="coerce"
    )

    transactions["TransactionDate"] = pd.to_datetime(
        transactions["TransactionDate"],
        errors="coerce"
    )

    users["Gender"] = users["Gender"].str.title()

    courses["CourseLevel"] = (
        courses["CourseLevel"].str.title()
    )

    courses["CourseType"] = (
        courses["CourseType"].str.title()
    )

    courses["CourseCategory"] = (
        courses["CourseCategory"].str.title()
    )

    valid_levels = [
        "Beginner",
        "Intermediate",
        "Advanced"
    ]

    if not courses["CourseLevel"].isin(valid_levels).all():
        raise ValueError("Invalid course level found")

    for name, df in [
        ("Users", users),
        ("Courses", courses),
        ("Transactions", transactions)
    ]:
        if df.isna().any().any():
            raise ValueError(
                f"{name} contains missing values"
            )

        for col in df.select_dtypes(
            include=["object", "string"]
        ).columns:
            if df[col].eq("").any():
                raise ValueError(
                    f"{name}: Empty value in {col}"
                )

    if not users["Age"].between(1, 120).all():
        raise ValueError("Invalid learner age found")

    if "TransactionID" in transactions.columns:
        if transactions["TransactionID"].duplicated().any():
            raise ValueError("Duplicate transaction IDs")

    validate_data(users, courses, transactions)

    transactions = transactions.sort_values(
        "TransactionDate"
    ).reset_index(drop=True)

    return users, courses, transactions


def integrate_data(users, courses, transactions):
    merged = transactions.merge(
        users,
        on="UserID",
        how="left",
        validate="many_to_one"
    )

    merged = merged.merge(
        courses,
        on="CourseID",
        how="left",
        validate="many_to_one"
    )

    if len(merged) != len(transactions):
        raise ValueError(
            "Transaction count changed during integration"
        )

    if merged.isna().any().any():
        raise ValueError(
            "Missing values found after integration"
        )

    return merged


def save_processed_data(
    users, courses, transactions, merged
):
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    datasets = {
        "cleaned_users.csv": users,
        "cleaned_courses.csv": courses,
        "cleaned_transactions.csv": transactions,
        "integrated_dataset.csv": merged
    }

    for filename, df in datasets.items():
        path = OUTPUT_DIR / filename
        df.to_csv(
            path,
            index=False,
            encoding="utf-8-sig"
        )
        print(f"Saved: {filename} | {len(df):,} records")


def run_cleaning():
    users, courses, transactions = load_data()

    print("\n========== DATA CLEANING ==========")

    users, courses, transactions = clean_data(
        users, courses, transactions
    )

    print("\n========== DATA INTEGRATION ==========")

    merged = integrate_data(
        users, courses, transactions
    )

    print(f"Total users: {len(users):,}")
    print(f"Total courses: {len(courses):,}")
    print(f"Total transactions: {len(transactions):,}")
    print(f"Integrated records: {len(merged):,}")
    print(f"Unique learners: {merged['UserID'].nunique():,}")
    print(f"Categories: {merged['CourseCategory'].nunique()}")
    print(f"Missing values: {merged.isna().sum().sum()}")
    print(f"Duplicate rows: {merged.duplicated().sum()}")

    print("\n========== SAVING DATA ==========")

    save_processed_data(
        users, courses, transactions, merged
    )

    print("\nSUCCESS: Data cleaning and integration completed")

    return users, courses, transactions, merged


if __name__ == "__main__":
    run_cleaning()
