import pandas as pd
import plotly.express as px
import streamlit as st

from components.ui import hero, section
from components.charts import show_chart, COLORS
from components.dashboard_data import (
    load_table,
    load_report,
    get_profiles
)

hero(
    "EduPro Intelligence",
    "Student segmentation and personalized "
    "course recommendation analytics"
)

users = load_table("cleaned_users.csv")
courses = load_table("cleaned_courses.csv")
data = load_table("integrated_dataset.csv")
profiles = get_profiles()

eda = load_report("eda/eda_summary.json")
metrics = load_report(
    "evaluation/evaluation_metrics.json"
)

data["TransactionDate"] = pd.to_datetime(
    data["TransactionDate"]
)

c1, c2, c3, c4 = st.columns(4)

c1.metric("Total Learners", f"{len(users):,}")
c2.metric("Available Courses", f"{len(courses):,}")
c3.metric("Transactions", f"{len(data):,}")
c4.metric(
    "Course Categories",
    courses["CourseCategory"].nunique()
)

section("Enrollment Intelligence")

monthly = (
    data.set_index("TransactionDate")
    .resample("MS")
    .size()
    .rename("Enrollments")
    .reset_index()
)

fig = px.area(
    monthly,
    x="TransactionDate",
    y="Enrollments",
    title="Monthly Enrollment Trend",
    color_discrete_sequence=["#6366F1"],
    markers=True
)

show_chart(fig)

left, right = st.columns([1.5, 1])

with left:

    categories = (
        data["CourseCategory"]
        .value_counts()
        .rename_axis("Category")
        .reset_index(name="Enrollments")
        .sort_values("Enrollments")
    )

    fig = px.bar(
        categories,
        x="Enrollments",
        y="Category",
        orientation="h",
        color="Category",
        color_discrete_sequence=COLORS,
        title="Course Category Popularity"
    )

    fig.update_layout(showlegend=False)
    show_chart(fig, height=500)

with right:

    levels = (
        data["CourseLevel"]
        .value_counts()
        .rename_axis("Level")
        .reset_index(name="Enrollments")
    )

    fig = px.pie(
        levels,
        names="Level",
        values="Enrollments",
        hole=0.60,
        color_discrete_sequence=COLORS,
        title="Course Level Preferences"
    )

    show_chart(fig, height=500)

section("Learner Demographics")

left, right = st.columns(2)

with left:

    fig = px.histogram(
        users,
        x="Age",
        nbins=20,
        color_discrete_sequence=["#6366F1"],
        title="Learner Age Distribution"
    )

    show_chart(fig)

with right:

    gender = (
        users["Gender"]
        .value_counts()
        .rename_axis("Gender")
        .reset_index(name="Learners")
    )

    fig = px.pie(
        gender,
        names="Gender",
        values="Learners",
        hole=0.55,
        title="Gender Distribution",
        color_discrete_sequence=COLORS
    )

    show_chart(fig)

section("Learning and Spending Patterns")

left, right = st.columns(2)

with left:

    fig = px.histogram(
        profiles,
        x="TotalSpending",
        nbins=25,
        title="Learner Spending Distribution",
        color_discrete_sequence=["#14B8A6"]
    )

    show_chart(fig)

with right:

    fig = px.histogram(
        courses,
        x="CourseRating",
        nbins=15,
        title="Course Rating Distribution",
        color_discrete_sequence=["#F59E0B"]
    )

    show_chart(fig)

types = (
    data["CourseType"]
    .value_counts()
    .rename_axis("Course Type")
    .reset_index(name="Enrollments")
)

fig = px.bar(
    types,
    x="Course Type",
    y="Enrollments",
    color="Course Type",
    color_discrete_sequence=COLORS,
    title="Course Type Preferences"
)

fig.update_layout(showlegend=False)
show_chart(fig)

section("Key Dataset Findings")

c1, c2, c3 = st.columns(3)

c1.metric(
    "Average Learner Age",
    f"{eda['average_learner_age']:.1f}"
)

c2.metric(
    "Average Course Rating",
    f"{eda['average_course_rating']:.2f}/5"
)

c3.metric(
    "Average Spending per Learner",
    f"{eda['average_spending_per_learner']:,.2f}"
)

st.info(
    f"Most popular category: "
    f"{eda['most_popular_category']} | "
    f"Preferred level: "
    f"{eda['most_popular_course_level']} | "
    f"Most popular course type: "
    f"{eda['most_popular_course_type']}"
)

section("Model Evaluation")

lift = metrics["engagement_lift_proxy_percent"]

c1, c2, c3, c4 = st.columns(4)

c1.metric(
    "Silhouette Score",
    f"{metrics['silhouette_score']:.3f}"
)

c2.metric(
    "Intra-Cluster Similarity",
    f"{metrics['intra_cluster_similarity']:.3f}"
)

c3.metric(
    "Precision@5",
    f"{metrics['personalized_precision_at_5']:.2%}"
)

c4.metric(
    "Engagement Lift Proxy",
    "N/A" if lift is None else f"{lift:.2f}%"
)

comparison = pd.DataFrame({
    "Metric": [
        "Precision@5",
        "Hit Rate@5",
        "Precision@5",
        "Hit Rate@5"
    ],
    "Algorithm": [
        "Personalized",
        "Personalized",
        "Popularity Baseline",
        "Popularity Baseline"
    ],
    "Score": [
        metrics["personalized_precision_at_5"] * 100,
        metrics["personalized_hit_rate_at_5"] * 100,
        metrics["baseline_precision_at_5"] * 100,
        metrics["baseline_hit_rate_at_5"] * 100
    ]
})

fig = px.bar(
    comparison,
    x="Metric",
    y="Score",
    color="Algorithm",
    barmode="group",
    color_discrete_sequence=[
        "#6366F1",
        "#94A3B8"
    ],
    title="Personalized Engine vs Popularity Baseline"
)

fig.update_yaxes(ticksuffix="%")
show_chart(fig)

st.caption(
    "Engagement lift is an offline enrollment-based "
    "proxy, not measured retention or course completion."
)

with st.expander("Evaluation Method and Limitations"):

    st.write(
        "Training cutoff:",
        metrics["training_cutoff_date"]
    )

    st.write(
        "Evaluated learners:",
        metrics["evaluated_learners"]
    )

    for limitation in metrics["evaluation_limitations"]:
        st.write("- " + limitation)
