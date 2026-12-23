import plotly.express as px
import streamlit as st

from components.ui import hero, section
from components.charts import show_chart, COLORS
from components.dashboard_data import (
    get_profiles,
    load_report,
    REPORT_DIR
)

hero(
    "Student Segmentation",
    "Discover learner groups through "
    "unsupervised machine learning"
)

profiles = get_profiles()

metrics = load_report(
    "clustering/clustering_metrics.json"
)

validation = load_report(
    "hierarchical/validation_metrics.json"
)

summary = load_report(
    "clustering/segment_summary.csv"
)

selection = load_report(
    "clustering/cluster_selection.csv"
)

c1, c2, c3, c4 = st.columns(4)

c1.metric(
    "Selected Clusters",
    metrics["selected_clusters"]
)

c2.metric(
    "Training Learners",
    f"{metrics['training_learners']:,}"
)

c3.metric(
    "Assigned Learners",
    f"{metrics['assigned_learners']:,}"
)

c4.metric(
    "Silhouette Score",
    f"{metrics['training_silhouette_score']:.3f}"
)

from components.evidence import cluster_panel
cluster_panel(profiles, metrics)

section("Interactive Cluster Visualization")

assigned = profiles[
    profiles["Cluster"] >= 0
].copy()

segments = sorted(
    assigned["Segment"].unique()
)

selected_segments = st.multiselect(
    "Select segments to display",
    options=segments,
    default=segments
)

filtered = assigned[
    assigned["Segment"].isin(selected_segments)
].copy()

if not filtered.empty:

    filtered["History Quality"] = (
        filtered["TotalCourses"]
        .apply(
            lambda n: "Reliable History"
            if n >= 2 else "Sparse History"
        )
    )

    fig = px.scatter(
        filtered,
        x="PCA1",
        y="PCA2",
        color="Segment",
        symbol="History Quality",
        hover_name="UserID",
        hover_data=[
            "TotalCourses",
            "PreferredCategory",
            "PreferredLevel"
        ],
        color_discrete_sequence=COLORS,
        category_orders={"Segment": segments},
        title="Learner Clusters - PCA Projection"
    )

    fig.update_traces(
        marker=dict(size=7, opacity=0.70)
    )

    show_chart(fig, height=590)

else:
    st.info("Select at least one learner segment.")

st.caption(
    "PCA is used for visualization only. "
    "The clustering model uses the complete "
    "preprocessed feature matrix."
)

section("Segment Distribution")

fig = px.bar(
    summary,
    x="Segment",
    y="LearnerCount",
    color="Segment",
    text="LearnerCount",
    color_discrete_sequence=COLORS,
    title="Learners Assigned to Each Segment"
)

fig.update_layout(showlegend=False)
show_chart(fig)

section("Optimal Cluster Selection")

left, right = st.columns(2)

with left:

    fig = px.line(
        selection,
        x="Clusters",
        y="Inertia",
        markers=True,
        title="Elbow Method",
        color_discrete_sequence=["#6366F1"]
    )

    if metrics["elbow_candidate"] is not None:
        fig.add_vline(
            x=metrics["elbow_candidate"],
            line_dash="dash",
            line_color="#F59E0B"
        )

    show_chart(fig)

with right:

    fig = px.bar(
        selection,
        x="Clusters",
        y="SilhouetteScore",
        title="Silhouette Score Comparison",
        color_discrete_sequence=["#14B8A6"]
    )

    fig.add_vline(
        x=metrics["selected_clusters"],
        line_dash="dash",
        line_color="#6366F1"
    )

    show_chart(fig)

section("Hierarchical Clustering Validation")

c1, c2, c3 = st.columns(3)

c1.metric(
    "Hierarchical Silhouette",
    f"{validation['hierarchical_silhouette_score']:.3f}"
)

c2.metric(
    "Intra-Cluster Similarity",
    f"{validation['hierarchical_intra_cluster_similarity']:.3f}"
)

c3.metric(
    "Adjusted Rand Index",
    f"{validation['adjusted_rand_index']:.3f}"
)

st.image(
    str(
        REPORT_DIR / "hierarchical"
        / "01_hierarchical_dendrogram.png"
    ),
    width="stretch"
)

left, right = st.columns(2)

with left:
    st.image(
        str(
            REPORT_DIR / "hierarchical"
            / "02_algorithm_comparison.png"
        ),
        width="stretch"
    )

with right:
    st.image(
        str(
            REPORT_DIR / "hierarchical"
            / "03_cluster_agreement.png"
        ),
        width="stretch"
    )

st.caption(
    "Hierarchical clustering validates the K-Means "
    "results on the same reliable learner profiles. "
    "These metrics are not classification accuracy."
)
