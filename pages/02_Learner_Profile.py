import pandas as pd
import plotly.express as px
import streamlit as st

from components.ui import hero, section, format_number
from components.charts import show_chart, COLORS
from components.dashboard_data import (
    get_learner,
    get_history
)

learner = get_learner()
user_id = learner["UserID"]

hero(
    f"Learner Profile - {user_id}",
    "Explore individual learning preferences, "
    "engagement and behavioral characteristics"
)

c1, c2, c3, c4 = st.columns(4)

c1.metric("Learner ID", user_id)
c2.metric("Age", int(learner["Age"]))
c3.metric("Gender", learner["Gender"])
c4.metric("Assigned Segment", learner["Segment"])

if learner["TotalCourses"] <= 1:
    st.warning(
        "Limited learning history. "
        "Segment and recommendation results "
        "should be interpreted cautiously."
    )

section("Engagement Features")

c1, c2, c3 = st.columns(3)

c1.metric(
    "Total Courses Enrolled",
    int(learner["TotalCourses"])
)

c2.metric(
    "Average Courses per Category",
    format_number(
        learner["AverageCoursesPerCategory"], 2
    )
)

c3.metric(
    "Monthly Enrollment Frequency",
    format_number(
        learner["EnrollmentFrequency"], 2
    )
)

section("Preference Features")

c1, c2, c3 = st.columns(3)

c1.metric(
    "Preferred Category",
    learner["PreferredCategory"]
)

c2.metric(
    "Preferred Level",
    learner["PreferredLevel"]
)

c3.metric(
    "Average Course Rating",
    format_number(
        learner["AverageCourseRating"], 2
    )
)

section("Behavioral Features")

c1, c2, c3 = st.columns(3)

c1.metric(
    "Average Spending per Transaction",
    format_number(
        learner["AverageSpending"], 2
    )
)

c2.metric(
    "Diversity Score",
    int(learner["DiversityScore"])
)

c3.metric(
    "Learning Depth Index",
    format_number(
        learner["LearningDepthIndex"], 2
    )
)

st.caption(
    "Learning depth = (Advanced courses + 1) / "
    "(Beginner courses + 1)."
)

section("Learning History")

history = get_history(user_id)

if history.empty:
    st.info("No enrollment history available.")

else:

    left, right = st.columns(2)

    with left:

        categories = (
            history.drop_duplicates("CourseID")
            ["CourseCategory"]
            .value_counts()
            .rename_axis("Category")
            .reset_index(name="Courses")
        )

        fig = px.pie(
            categories,
            names="Category",
            values="Courses",
            hole=0.55,
            color_discrete_sequence=COLORS,
            title="Learning Category Preferences"
        )

        show_chart(fig)

    with right:

        levels = pd.DataFrame({
            "Level": [
                "Beginner",
                "Intermediate",
                "Advanced"
            ],
            "Courses": [
                learner["BeginnerCourses"],
                learner["IntermediateCourses"],
                learner["AdvancedCourses"]
            ]
        })

        fig = px.bar(
            levels,
            x="Level",
            y="Courses",
            color="Level",
            color_discrete_sequence=COLORS,
            title="Learning Level Distribution"
        )

        fig.update_layout(showlegend=False)
        show_chart(fig)

    columns = [
        "TransactionDate",
        "CourseName",
        "CourseCategory",
        "CourseType",
        "CourseLevel",
        "CourseRating",
        "Amount"
    ]

    history["TransactionDate"] = (
        history["TransactionDate"]
        .dt.strftime("%d %b %Y")
    )

    st.dataframe(
        history[
            [c for c in columns if c in history.columns]
        ],
        width="stretch",
        hide_index=True
    )
