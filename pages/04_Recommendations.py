import plotly.express as px
import streamlit as st

from components.ui import hero, section
from components.charts import show_chart
from components.dashboard_data import (
    get_learner,
    get_recommendations
)

from src.recommendation import get_learning_path

learner = get_learner()
user_id = learner["UserID"]

hero(
    "Personalized Recommendations",
    f"Recommended learning opportunities for {user_id}"
)

from components.evidence import ranking_panel
ranking_panel()

c1, c2, c3 = st.columns(3)

c1.metric(
    "Assigned Segment",
    learner["Segment"]
)

c2.metric(
    "Preferred Category",
    learner["PreferredCategory"]
)

c3.metric(
    "Preferred Level",
    learner["PreferredLevel"]
)

if learner["TotalCourses"] <= 1:
    st.warning(
        "Recommendations are based on a limited "
        "enrollment history."
    )

recommendations = get_recommendations(user_id)

if recommendations.empty:
    st.info("No eligible courses available.")
    st.stop()

section("Filter Recommendations")

c1, c2 = st.columns(2)

categories = sorted(
    recommendations["CourseCategory"].unique()
)

with c1:

    category = st.selectbox(
        "Course Category",
        ["All Categories"] + categories
    )

with c2:

    level = st.selectbox(
        "Course Level",
        [
            "All Levels",
            "Beginner",
            "Intermediate",
            "Advanced"
        ]
    )

filtered = recommendations.copy()

if category != "All Categories":
    filtered = filtered[
        filtered["CourseCategory"] == category
    ]

if level != "All Levels":
    filtered = filtered[
        filtered["CourseLevel"] == level
    ]

section("Top Personalized Courses")

st.caption(
    f"{len(filtered)} eligible courses match your filters."
)

if filtered.empty:

    st.info(
        "No courses match these filters. "
        "Try another category or level."
    )

else:

    for position, (_, course) in enumerate(
        filtered.head(5).iterrows(),
        start=1
    ):

        with st.container(border=True):

            left, right = st.columns([3, 1])

            with left:

                st.subheader(
                    f"{position}. {course['CourseName']}"
                )

                st.caption(
                    f"{course['CourseCategory']} | "
                    f"{course['CourseLevel']} | "
                    f"{course['CourseType']}"
                )

                st.write(
                    f"Course Rating: "
                    f"{course['CourseRating']:.1f}/5"
                )

            with right:

                score = float(
                    course["RecommendationScore"]
                )

                st.metric(
                    "Relevance",
                    f"{score * 100:.1f}/100"
                )

            st.progress(
                max(0.0, min(score, 1.0))
            )

            with st.expander(
                "Recommendation Score Breakdown"
            ):

                cols = st.columns(4)

                scores = [
                    (
                        "Content Match",
                        "ContentScore"
                    ),
                    (
                        "Cluster Popularity",
                        "ClusterScore"
                    ),
                    (
                        "Similar Learners",
                        "SimilarityScore"
                    ),
                    (
                        "Course Rating",
                        "RatingScore"
                    )
                ]

                for col, (label, key) in zip(
                    cols, scores
                ):

                    col.metric(
                        label,
                        f"{course[key]:.3f}"
                    )

    chart_data = filtered.head(10).copy()

    fig = px.bar(
        chart_data.sort_values(
            "RecommendationScore"
        ),
        x="RecommendationScore",
        y="CourseName",
        orientation="h",
        color="RecommendationScore",
        color_continuous_scale="Purples",
        title="Recommended Course Relevance"
    )

    show_chart(fig, height=500)

    with st.expander("View All Matching Courses"):

        st.dataframe(
            filtered[
                [
                    "Rank",
                    "CourseName",
                    "CourseCategory",
                    "CourseLevel",
                    "CourseRating",
                    "RecommendationScore"
                ]
            ],
            width="stretch",
            hide_index=True
        )

section("Personalized Learning Path")

path = get_learning_path(
    recommendations,
    category=(
        None
        if category == "All Categories"
        else category
    )
)

if path.empty:

    st.info("No suitable learning path available.")

else:

    st.write(
        "Suggested learning category:",
        path.iloc[0]["CourseCategory"]
    )

    for _, course in path.iterrows():

        with st.container(border=True):

            st.markdown(
                f"**Step {int(course['PathStep'])} - "
                f"{course['CourseLevel']}**"
            )

            st.subheader(course["CourseName"])

            st.caption(
                f"Course rating: "
                f"{course['CourseRating']:.1f}/5"
            )

st.caption(
    "The learning path follows available course levels "
    "within a category. The level filter applies to "
    "recommendations, while the path shows progression "
    "across levels. Actual prerequisites and completion "
    "records are unavailable."
)

st.caption(
    "Recommendation relevance is a ranking score, "
    "not a probability of enrollment or model accuracy."
)
