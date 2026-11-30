from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "raw" / "EduPro Online Platform.xlsx"

REQUIRED_COLUMNS = {
    "Users": ["UserID", "Age", "Gender"],
    "Courses": [
        "CourseID",
        "CourseCategory",
        "CourseType",
        "CourseLevel",
        "CourseRating"
    ],
    "Transactions": [
        "UserID",
        "CourseID",
        "TransactionDate",
        "Amount"
    ]
}


def load_data(file_path=DATA_PATH):
    file_path = Path(file_path)

    if not file_path.is_file():
        raise FileNotFoundError(
            f"Dataset not found: {file_path}"
        )

    with pd.ExcelFile(file_path, engine="openpyxl") as workbook:
        missing_sheets = [
            sheet for sheet in REQUIRED_COLUMNS
            if sheet not in workbook.sheet_names
        ]

        if missing_sheets:
            raise ValueError(
                f"Missing sheets: {missing_sheets}"
            )

        datasets = {}

        for sheet, required in REQUIRED_COLUMNS.items():
            df = pd.read_excel(workbook, sheet_name=sheet)
            df.columns = df.columns.str.strip()

            missing_columns = [
                col for col in required
                if col not in df.columns
            ]

            if missing_columns:
                raise ValueError(
                    f"{sheet}: Missing columns {missing_columns}"
                )

            if df.empty:
                raise ValueError(f"{sheet} is empty")

            datasets[sheet] = df

    return (
        datasets["Users"],
        datasets["Courses"],
        datasets["Transactions"]
    )


def validate_data(users, courses, transactions):
    print("\n========== DATASET VALIDATION ==========")

    for name, df in [
        ("Users", users),
        ("Courses", courses),
        ("Transactions", transactions)
    ]:
        print(f"\n{name}")
        print(f"Records: {len(df):,}")
        print(f"Columns: {len(df.columns)}")
        print(f"Missing values: {df.isna().sum().sum()}")
        print(f"Duplicate rows: {df.duplicated().sum()}")

    invalid_users = (
        ~transactions["UserID"].isin(users["UserID"])
    ).sum()

    invalid_courses = (
        ~transactions["CourseID"].isin(courses["CourseID"])
    ).sum()

    invalid_dates = pd.to_datetime(
        transactions["TransactionDate"],
        errors="coerce"
    ).isna().sum()

    amounts = pd.to_numeric(
        transactions["Amount"], errors="coerce"
    )

    ratings = pd.to_numeric(
        courses["CourseRating"], errors="coerce"
    )

    checks = {
        "Invalid UserIDs": invalid_users,
        "Invalid CourseIDs": invalid_courses,
        "Invalid dates": invalid_dates,
        "Duplicate UserIDs": users["UserID"].duplicated().sum(),
        "Duplicate CourseIDs": courses["CourseID"].duplicated().sum(),
        "Invalid amounts": (amounts.isna() | (amounts < 0)).sum(),
        "Invalid ratings": (
            ratings.isna() | ~ratings.between(0, 5)
        ).sum()
    }

    print("\n========== INTEGRITY CHECK ==========")

    for name, count in checks.items():
        print(f"{name}: {count}")

    if any(checks.values()):
        raise ValueError("Dataset integrity validation failed")

    print("\nSUCCESS: Dataset integrity checks passed")


if __name__ == "__main__":
    users, courses, transactions = load_data()
    validate_data(users, courses, transactions)
