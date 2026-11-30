from pathlib import Path
import json
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.ticker import StrMethodFormatter

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "processed"
OUTPUT_DIR = ROOT / "reports" / "eda"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

COLORS = [
    "#6366F1",
    "#14B8A6",
    "#F59E0B",
    "#EC4899",
    "#8B5CF6",
    "#3B82F6",
    "#10B981",
    "#F97316",
    "#06B6D4",
    "#EF4444",
    "#84CC16",
    "#A855F7"
]

plt.rcParams.update({
    "figure.facecolor": "#F8FAFC",
    "axes.facecolor": "#FFFFFF",
    "axes.edgecolor": "#CBD5E1",
    "axes.labelcolor": "#334155",
    "axes.titlecolor": "#0F172A",
    "axes.titlesize": 17,
    "axes.titleweight": "bold",
    "axes.labelsize": 11,
    "xtick.color": "#475569",
    "ytick.color": "#475569",
    "font.family": "DejaVu Sans",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "grid.color": "#E2E8F0"
})


def load_processed_data():
    users = pd.read_csv(
        DATA_DIR / "cleaned_users.csv"
    )

    courses = pd.read_csv(
        DATA_DIR / "cleaned_courses.csv"
    )

    transactions = pd.read_csv(
        DATA_DIR / "cleaned_transactions.csv",
        parse_dates=["TransactionDate"]
    )

    merged = pd.read_csv(
        DATA_DIR / "integrated_dataset.csv",
        parse_dates=["TransactionDate"]
    )

    return users, courses, transactions, merged


def save_chart(fig, filename):
    path = OUTPUT_DIR / filename

    fig.tight_layout()
    fig.savefig(
        path,
        dpi=180,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(f"Chart generated: {filename}")


def histogram(values, title, xlabel, filename, color):
    fig, ax = plt.subplots(figsize=(10, 6))

    ax.hist(
        values,
        bins=20,
        color=color,
        edgecolor="white",
        alpha=0.90
    )

    ax.set_title(title, pad=18)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Frequency")
    ax.grid(axis="y", alpha=0.5)
    ax.set_axisbelow(True)

    save_chart(fig, filename)


def bar_chart(series, title, xlabel, ylabel, filename):
    fig, ax = plt.subplots(figsize=(12, 6))

    colors = [
        COLORS[i % len(COLORS)]
        for i in range(len(series))
    ]

    bars = ax.bar(
        series.index.astype(str),
        series.values,
        color=colors,
        width=0.65
    )

    ax.bar_label(
        bars,
        fmt="%d",
        padding=4,
        fontsize=9
    )

    ax.set_title(title, pad=18)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_ylim(0, max(series.max() * 1.15, 1))

    ax.tick_params(axis="x", rotation=30)
    ax.grid(axis="y", alpha=0.5)
    ax.set_axisbelow(True)

    save_chart(fig, filename)


def gender_chart(users):
    gender = users["Gender"].value_counts()

    fig, ax = plt.subplots(figsize=(8, 6))

    ax.pie(
        gender.values,
        labels=gender.index,
        autopct="%1.1f%%",
        startangle=90,
        colors=[
            COLORS[i % len(COLORS)]
            for i in range(len(gender))
        ],
        wedgeprops={
            "width": 0.42,
            "edgecolor": "white"
        }
    )

    ax.text(
        0, 0,
        f"{len(users):,}\nLearners",
        ha="center",
        va="center",
        fontsize=15,
        fontweight="bold"
    )

    ax.set_title(
        "Learner Gender Distribution",
        pad=20
    )

    save_chart(fig, "02_gender_distribution.png")


def category_chart(merged):
    category = merged[
        "CourseCategory"
    ].value_counts().sort_values()

    fig, ax = plt.subplots(figsize=(12, 8))

    bars = ax.barh(
        category.index,
        category.values,
        color=[
            COLORS[i % len(COLORS)]
            for i in range(len(category))
        ]
    )

    ax.bar_label(
        bars,
        padding=5,
        fontsize=10
    )

    ax.set_title(
        "Course Category Popularity",
        pad=18
    )

    ax.set_xlabel("Enrollment Transactions")

    ax.set_xlim(
        0,
        category.max() * 1.20
    )

    ax.grid(axis="x", alpha=0.5)
    ax.set_axisbelow(True)

    save_chart(fig, "03_category_popularity.png")


def monthly_chart(transactions):
    monthly = (
        transactions
        .set_index("TransactionDate")
        .resample("MS")
        .size()
    )

    fig, ax = plt.subplots(figsize=(12, 6))

    ax.plot(
        monthly.index,
        monthly.values,
        color="#6366F1",
        linewidth=3,
        marker="o",
        markersize=7
    )

    ax.fill_between(
        monthly.index,
        monthly.values,
        color="#6366F1",
        alpha=0.14
    )

    ax.set_title(
        "Monthly Enrollment Trends",
        pad=18
    )

    ax.set_xlabel("Month")
    ax.set_ylabel("Enrollment Transactions")
    ax.grid(alpha=0.5)
    ax.set_ylim(bottom=0)

    fig.autofmt_xdate()

    save_chart(fig, "05_monthly_enrollment.png")

    return monthly


def create_summary(users, courses, transactions, merged):
    spending = (
        transactions.groupby("UserID")["Amount"]
        .sum()
        .reindex(users["UserID"], fill_value=0)
    )

    summary = {
        "total_learners": int(len(users)),
        "total_courses": int(len(courses)),
        "total_transactions": int(len(transactions)),
        "active_learners": int(
            transactions["UserID"].nunique()
        ),
        "total_categories": int(
            courses["CourseCategory"].nunique()
        ),
        "average_learner_age": round(
            float(users["Age"].mean()), 2
        ),
        "average_course_rating": round(
            float(courses["CourseRating"].mean()), 2
        ),
        "average_transactions_per_learner": round(
            len(transactions) / len(users), 2
        ),
        "total_transaction_amount": round(
            float(transactions["Amount"].sum()), 2
        ),
        "average_spending_per_learner": round(
            float(spending.mean()), 2
        ),
        "most_popular_category": str(
            merged["CourseCategory"]
            .value_counts().idxmax()
        ),
        "most_popular_course_level": str(
            merged["CourseLevel"]
            .value_counts().idxmax()
        ),
        "most_popular_course_type": str(
            merged["CourseType"]
            .value_counts().idxmax()
        ),
        "first_transaction_date": str(
            transactions["TransactionDate"].min().date()
        ),
        "last_transaction_date": str(
            transactions["TransactionDate"].max().date()
        )
    }

    with open(
        OUTPUT_DIR / "eda_summary.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(summary, file, indent=4)

    category_summary = (
        merged.groupby("CourseCategory")
        .agg(
            EnrollmentTransactions=("CourseID", "size"),
            UniqueLearners=("UserID", "nunique"),
            AverageRating=("CourseRating", "mean"),
            TotalAmount=("Amount", "sum")
        )
        .reset_index()
    )

    category_summary.to_csv(
        OUTPUT_DIR / "category_summary.csv",
        index=False
    )

    return summary, spending


def run_eda():
    print("\n========== EDUPRO EDA ==========\n")

    users, courses, transactions, merged = (
        load_processed_data()
    )

    summary, spending = create_summary(
        users,
        courses,
        transactions,
        merged
    )

    histogram(
        users["Age"],
        "Learner Age Distribution",
        "Age",
        "01_age_distribution.png",
        "#6366F1"
    )

    gender_chart(users)

    category_chart(merged)

    levels = (
        merged["CourseLevel"]
        .value_counts()
        .reindex(
            ["Beginner", "Intermediate", "Advanced"],
            fill_value=0
        )
    )

    bar_chart(
        levels,
        "Course Level Preferences",
        "Course Level",
        "Enrollment Transactions",
        "04_course_levels.png"
    )

    monthly = monthly_chart(transactions)

    monthly.rename(
        "EnrollmentTransactions"
    ).to_csv(
        OUTPUT_DIR / "monthly_summary.csv"
    )

    histogram(
        spending,
        "Learner Spending Distribution",
        "Total Transaction Amount per Learner",
        "06_spending_distribution.png",
        "#14B8A6"
    )

    histogram(
        courses["CourseRating"],
        "Course Rating Distribution",
        "Course Rating",
        "07_course_ratings.png",
        "#F59E0B"
    )

    bar_chart(
        merged["CourseType"].value_counts(),
        "Course Type Preferences",
        "Course Type",
        "Enrollment Transactions",
        "08_course_types.png"
    )

    print("\n========== KEY INSIGHTS ==========\n")

    for key, value in summary.items():
        print(f"{key}: {value}")

    print("\n========== EDA COMPLETED ==========")
    print("8 charts generated")
    print("3 analytical data files generated")
    print(f"Output folder: {OUTPUT_DIR}")
    print("SUCCESS: EDA completed successfully")


if __name__ == "__main__":
    run_eda()
