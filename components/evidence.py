import streamlit as st
from sklearn.metrics import davies_bouldin_score, calinski_harabasz_score
from components.validation import training_data, comparison
from components.dashboard_data import load_report


def cluster_panel(profiles, metrics):
    X, labels = training_data(profiles)
    if len(X) != metrics["training_learners"]:
        raise ValueError("Clustering report and training set disagree.")
    a, b = st.columns(2)
    a.metric("Davies–Bouldin index", f"{davies_bouldin_score(X, labels):.4f}")
    b.metric("Calinski–Harabasz score", f"{calinski_harabasz_score(X, labels):,.2f}")
    st.caption("Training profiles only. Lower Davies–Bouldin and higher silhouette "
               "and Calinski–Harabasz indicate better separation on the same features.")
    with st.expander("How were features scaled and clusters chosen?"):
        st.write("The pipeline fits on learners with at least two courses. It fills "
                 "missing numeric values with training medians and applies StandardScaler "
                 "to center each feature and scale by its standard deviation. This prevents "
                 "spending units from dominating course counts. Preferred category and "
                 "level are one-hot encoded. Age and gender are excluded.")
        st.write(f"The elbow in inertia suggested k = {metrics['elbow_candidate']}. "
                 f"Among 2–10 clusters, k = {metrics['selected_clusters']} had the highest "
                 "training silhouette, so that was the final choice. Sparse learners "
                 "were assigned afterwards. PCA is used for visualization only.")


def ranking_panel():
    with st.expander("How recommendations are ranked and tested"):
        st.write("Each learner’s enrolled courses form a preference vector from "
                 "course categories, types and difficulty levels. Cosine similarity "
                 "measures how closely each candidate matches that history.")
        st.markdown("**35%** content similarity · **30%** share of segment learners "
                    "enrolled · **20%** enrollment by up to 30 similar learners, "
                    "weighted by similarity · **15%** course rating divided by five.")
        st.write("Previously enrolled courses are excluded. Higher weighted scores "
                 "rank first, with ties sorted by course ID. Scores are not probabilities.")
        report = load_report("evaluation/evaluation_metrics.json")
        st.markdown("**Offline evaluation**")
        st.write(f"Train through {report['training_cutoff_date']}. Check the top five "
                 f"against later enrollments for {report['evaluated_learners']:,} eligible learners.")
        st.table(comparison(report))
        st.caption("Hit rate counts learners with at least one match. Precision counts "
                   "matches among the five suggestions. Differences are percentage points. "
                   "Hit rate improved slightly while precision fell slightly. "
                   "This test does not measure live engagement.")
