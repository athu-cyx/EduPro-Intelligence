from pathlib import Path
import json
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "processed"
REPORT_DIR = ROOT / "reports"


@st.cache_data(show_spinner=False)
def load_table(filename):
    path = DATA_DIR / filename

    if not path.is_file():
        raise FileNotFoundError(
            f"Required file missing: {path}"
        )

    return pd.read_csv(
        path,
        dtype={
            "UserID": str,
            "CourseID": str
        }
    )


@st.cache_data(show_spinner=False)
def load_report(filename):
    path = REPORT_DIR / filename

    if not path.is_file():
        raise FileNotFoundError(
            f"Required report missing: {path}"
        )

    if path.suffix == ".json":
        with open(path, encoding="utf-8") as file:
            return json.load(file)

    return pd.read_csv(path)


def get_profiles():
    return load_table("segmented_learners.csv")


def get_learner():
    profiles = get_profiles()
    user_id = st.session_state.get("selected_learner")

    if user_id not in profiles["UserID"].astype(str).values:
        user_id = sorted(
            profiles["UserID"].astype(str).unique()
        )[0]
        st.session_state["selected_learner"] = user_id

    selected = profiles[
        profiles["UserID"] == user_id
    ]

    if selected.empty:
        raise ValueError("Learner profile not found")

    return selected.iloc[0]


def get_history(user_id):
    data = load_table("integrated_dataset.csv")

    history = data[
        data["UserID"] == str(user_id)
    ].copy()

    history["TransactionDate"] = pd.to_datetime(
        history["TransactionDate"]
    )

    return history.sort_values(
        "TransactionDate",
        ascending=False
    )


def get_recommendations(user_id):
    data = load_table("course_recommendations.csv")

    return data[
        data["UserID"] == str(user_id)
    ].sort_values("Rank").copy()


def render_learner_selector(profiles):

    options = sorted(
        profiles["UserID"].astype(str).unique()
    )

    if not options:
        st.error("No learner profiles available.")
        st.stop()

    selected = st.session_state.get("selected_learner")

    if selected not in options:
        selected = options[0]

    st.session_state["selected_learner"] = selected

    widget_key = "ed_learner_widget"

    if st.session_state.get(widget_key) != selected:
        st.session_state[widget_key] = selected

    def update_selection():
        st.session_state["selected_learner"] = (
            st.session_state[widget_key]
        )

    return st.sidebar.selectbox(
        "Select Learner ID",
        options=options,
        key=widget_key,
        on_change=update_selection
    )
