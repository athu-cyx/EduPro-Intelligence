import plotly.express as px
import streamlit as st

from components.ui import hero, section
from components.charts import show_chart, COLORS
from components.dashboard_data import (
    load_report,
    get_profiles
)

hero(
    "Segment Comparison",
    "Compare learning behaviors and preferences "
    "across student segments"
)

summary = load_report(
    "clustering/segment_summary.csv"
)

profiles = get_profiles()

segments = summary["Segment"].tolist()

selected = st.multiselect(
    "Choose segments for comparison",
    options=segments,
    default=segments
)

data = summary[
    summary["Segment"].isin(selected)
].copy()

if data.empty:
    st.info("Select at least one segment.")
    st.stop()

c1, c2, c3 = st.columns(3)

c1.metric("Selected Segments", len(data))

c2.metric(
    "Learners",
    f"{data['LearnerCount'].sum():,}"
)

c3.metric(
    "Sparse Profiles",
    f"{data['SparseLearners'].sum():,}"
)

section("Behavioral Comparison")

metric_options = {
    "Total Learners": "LearnerCount",
    "Average Courses": "AverageCourses",
    "Enrollment Frequency": "AverageFrequency",
    "Average Course Rating": "AverageRating",
    "Average Spending": "AverageSpending",
    "Learning Diversity": "AverageDiversity",
    "Learning Depth": "AverageDepth",
    "Average Age": "AverageAge"
}

metric = st.selectbox(
    "Choose comparison metric",
    list(metric_options)
)

fig = px.bar(
    data,
    x="Segment",
    y=metric_options[metric],
    color="Segment",
    color_discrete_sequence=COLORS,
    category_orders={"Segment": segments},
    title=f"{metric} by Learner Segment"
)

fig.update_layout(showlegend=False)
show_chart(fig, height=460)

section("Preference Comparison")

filtered_profiles = profiles[
    profiles["Segment"].isin(selected)
]

left, right = st.columns(2)

with left:

    category = (
        filtered_profiles
        .groupby(
            ["Segment", "PreferredCategory"]
        )
        .size()
        .reset_index(name="Learners")
    )

    fig = px.bar(
        category,
        x="Segment",
        y="Learners",
        color="PreferredCategory",
        barmode="stack",
        color_discrete_sequence=COLORS,
        title="Preferred Categories by Segment"
    )

    show_chart(fig, height=470)

with right:

    level = (
        filtered_profiles
        .groupby(
            ["Segment", "PreferredLevel"]
        )
        .size()
        .reset_index(name="Learners")
    )

    fig = px.bar(
        level,
        x="Segment",
        y="Learners",
        color="PreferredLevel",
        barmode="stack",
        color_discrete_sequence=COLORS,
        title="Preferred Course Levels"
    )

    show_chart(fig, height=470)

section("Individual Segment Profiles")

for _, segment in data.iterrows():

    with st.container(border=True):

        st.subheader(segment["Segment"])

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Learners",
            int(segment["LearnerCount"])
        )

        c2.metric(
            "Average Courses",
            f"{segment['AverageCourses']:.2f}"
        )

        c3.metric(
            "Average Diversity",
            f"{segment['AverageDiversity']:.2f}"
        )

        st.write(
            f"Dominant category: "
            f"{segment['DominantCategory']}"
        )

        st.write(
            f"Dominant course level: "
            f"{segment['DominantLevel']}"
        )

        st.write(
            f"Average spending per transaction: "
            f"{segment['AverageSpending']:.2f}"
        )

        st.caption(
            f"Reliable profiles: "
            f"{int(segment['TrainingLearners'])} | "
            f"Sparse profiles: "
            f"{int(segment['SparseLearners'])}"
        )

section("Complete Segment Comparison Table")

st.dataframe(
    data.round(3),
    width="stretch",
    hide_index=True
)

st.caption(
    "Segment descriptions are derived from observed "
    "learning behavior, rather than assumed career goals."
)
