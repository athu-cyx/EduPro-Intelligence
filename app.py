import streamlit as st

st.set_page_config(
    page_title="EduPro Intelligence",
    page_icon=":material/school:",
    layout="wide",
    initial_sidebar_state="expanded"
)

from components.premium import apply_premium_theme
from components.dashboard_data import (
    get_profiles,
)

# Apply the stylesheet on every page and every rerun.
apply_premium_theme()
from components.student_search import polish, student_picker
polish()

try:
    profiles = get_profiles()
    from components.validation import validate_profiles
    validate_profiles(profiles)
except FileNotFoundError:
    st.error("Learner profiles are unavailable. Restore segmented_learners.csv.")
    st.stop()
except (ValueError, KeyError) as error:
    st.error(f"Unable to load EduPro data: {error}")
    st.stop()

pages = [
    st.Page(
        "pages/01_Overview.py",
        title="Overview",
        icon=":material/dashboard:",
        default=True
    ),
    st.Page(
        "pages/02_Learner_Profile.py",
        title="Learner Profile",
        icon=":material/person:"
    ),
    st.Page(
        "pages/03_Segmentation.py",
        title="Student Segmentation",
        icon=":material/hub:"
    ),
    st.Page(
        "pages/04_Recommendations.py",
        title="Course Recommendations",
        icon=":material/auto_stories:"
    ),
    st.Page(
        "pages/05_Segment_Comparison.py",
        title="Segment Comparison",
        icon=":material/analytics:"
    )
]

navigation = st.navigation(
    pages,
    position="hidden"
)

with st.sidebar:

    st.markdown("""
    <div class="ed-brand">
        <div class="ed-logo">E</div>
        <div>
            <div class="ed-brand-name">EduPro.</div>
            <div class="ed-brand-caption">
                INTELLIGENCE SYSTEM
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown(
        '<div class="ed-menu-label">WORKSPACE</div>',
        unsafe_allow_html=True
    )

    for index, page in enumerate(pages):

        active = page.url_path == navigation.url_path

        with st.container(
            key="active_nav" if active else f"nav_{index}"
        ):
            st.page_link(page)

    st.divider()

    st.markdown(
        '<div class="ed-menu-label">STUDENT SEARCH</div>',
        unsafe_allow_html=True
    )

    student_picker(profiles)



    st.divider()

    st.markdown(
        '<div class="ed-menu-label">INTELLIGENCE ENGINE</div>',
        unsafe_allow_html=True
    )

    st.markdown("**K-Means Clustering**")
    st.caption("Learner segmentation")

    st.markdown("**Hierarchical Clustering**")
    st.caption("Model validation")

    st.markdown("**Hybrid Recommendations**")
    st.caption("Personalized education")

    st.divider()
    st.caption("EduPro | Machine Learning Platform")

st.markdown("""
<div class="ed-topbar">
    <div class="ed-topbar-name">
        EduPro Intelligence
    </div>
    <div class="ed-topbar-tag">
        ML ANALYTICS PLATFORM
    </div>
</div>
""", unsafe_allow_html=True)

try:
    navigation.run()
except FileNotFoundError:
    st.error("A required dataset or report is missing. Restore the processed files.")
except (KeyError, ValueError) as error:
    st.error(f"Check the selected page's data and columns: {error}")
except PermissionError:
    st.error("Read access to the project data is required.")
