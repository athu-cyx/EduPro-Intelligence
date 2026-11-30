import streamlit as st

def apply_premium_theme():

    st.markdown("""
    <style>

    .stApp {
        background: #08090B !important;
        color: #F4F4F5 !important;
    }

    .block-container {
        max-width: 1700px !important;
        padding: 3.8rem 2rem 3rem !important;
    }

    [data-testid="stHeader"] {
        background: #08090B !important;
        border-bottom: 1px solid #242831 !important;
    }

    [data-testid="stHeader"] button {
        color: #E4E4E7 !important;
    }

    .stAppDeployButton,
    [data-testid="stAppDeployButton"] {
        display: none !important;
    }

    /* TOP BRANDING */

    .ed-topbar {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 12px;
        background: #101216;
        border: 1px solid #30343D;
        border-radius: 12px;
        padding: 15px 20px;
        margin-bottom: 8px;
    }

    .ed-topbar-name {
        color: #FAFAFA;
        font-size: 18px;
        font-weight: 750;
        letter-spacing: -.5px;
    }

    .ed-topbar-tag {
        color: #93C5FD;
        background: #14243B;
        border: 1px solid #29466E;
        border-radius: 6px;
        padding: 6px 10px;
        font-size: 10px;
        font-weight: 700;
        letter-spacing: 1.3px;
    }

    /* SIDEBAR */

    [data-testid="stSidebar"] {
        background: #101216 !important;
        border-right: 1px solid #30343D !important;
    }

    [data-testid="stSidebar"] p,
    [data-testid="stSidebar"] label,
    [data-testid="stSidebar"] a {
        color: #D4D4D8 !important;
    }

    [data-testid="stSidebar"] hr {
        border-color: #30343D !important;
    }

    [data-testid="stSidebar"]
    [data-testid="stVerticalBlock"] {
        gap: .55rem !important;
    }

    .ed-brand {
        display: flex;
        align-items: center;
        gap: 12px;
        padding: 5px 0 20px;
    }

    .ed-logo {
        flex-shrink: 0;
        width: 44px;
        height: 44px;
        border-radius: 12px;
        display: flex;
        align-items: center;
        justify-content: center;
        background: #2563EB;
        color: white;
        font-size: 25px;
        font-weight: 800;
        box-shadow: 0 4px 24px #2563EB33;
    }

    .ed-brand-name {
        color: #FAFAFA !important;
        font-size: 27px;
        font-weight: 800;
        letter-spacing: -1px;
    }

    .ed-brand-caption {
        color: #94A3B8;
        font-size: 9px;
        letter-spacing: 1.2px;
        font-weight: 600;
    }

    .ed-menu-label {
        color: #94A3B8;
        font-size: 10px;
        font-weight: 700;
        letter-spacing: 1.7px;
        margin: 12px 0 7px;
    }

    [data-testid="stPageLink"] a {
        padding: 12px 13px !important;
        border: 1px solid transparent !important;
        border-radius: 9px !important;
        transition: background .2s, transform .2s;
    }

    [data-testid="stPageLink"] a:hover {
        background: #1C222C !important;
        border-color: #363C48 !important;
        transform: translateX(3px);
    }

    .st-key-active_nav a {
        background: #172740 !important;
        border: 1px solid #345681 !important;
        border-left: 3px solid #60A5FA !important;
    }

    .st-key-active_nav a * {
        color: #93C5FD !important;
    }

    /* HERO */

    .hero {
        position: relative;
        overflow: hidden;
        background: linear-gradient(
            115deg, #12151B, #151E2C
        ) !important;
        border: 1px solid #34455E !important;
        border-left: 4px solid #60A5FA !important;
        border-radius: 16px !important;
        padding: 25px 30px !important;
        margin-bottom: 12px !important;
        box-shadow: 0 8px 30px #00000040;
        animation: edEnter .45s ease-out;
    }

    .hero::after {
        content: "";
        position: absolute;
        top: -105px;
        right: -35px;
        width: 250px;
        height: 250px;
        border: 30px solid #60A5FA0D;
        border-radius: 50%;
        pointer-events: none;
    }

    .hero-tag {
        color: #60A5FA !important;
        font-size: 10px !important;
        font-weight: 750;
        letter-spacing: 2px;
        margin-bottom: 12px;
    }

    .hero h1 {
        color: #FAFAFA !important;
        font-size: clamp(26px, 3vw, 38px) !important;
        font-weight: 800 !important;
        letter-spacing: -1px;
        line-height: 1.2;
        margin: 0 !important;
        padding: 0 !important;
    }

    .hero p {
        color: #A1A1AA !important;
        font-size: 14px !important;
        margin: 12px 0 0 !important;
        line-height: 1.6;
    }

    /* KPI CARDS - VISIBLE OUTLINES */

    [data-testid="stMetric"] {
        box-sizing: border-box !important;
        position: relative !important;
        width: 100% !important;
        min-height: 115px !important;
        background: #15181E !important;
        border: 1px solid #3B414D !important;
        border-top: 3px solid #60A5FA !important;
        border-radius: 13px !important;
        padding: 20px !important;
        box-shadow: 0 5px 20px #00000040 !important;
        animation: edEnter .5s ease-out;
        transition: transform .22s ease,
                    border-color .22s ease,
                    box-shadow .22s ease;
    }

    [data-testid="stColumn"]:nth-child(2)
    [data-testid="stMetric"] {
        border-top-color: #34D399 !important;
    }

    [data-testid="stColumn"]:nth-child(3)
    [data-testid="stMetric"] {
        border-top-color: #FBBF24 !important;
    }

    [data-testid="stColumn"]:nth-child(4)
    [data-testid="stMetric"] {
        border-top-color: #A78BFA !important;
    }

    [data-testid="stMetric"]:hover {
        transform: translateY(-4px);
        border-right-color: #64748B !important;
        border-left-color: #64748B !important;
        border-bottom-color: #64748B !important;
        box-shadow: 0 10px 28px #00000070 !important;
    }

    [data-testid="stMetricLabel"],
    [data-testid="stMetricLabel"] p,
    [data-testid="stMetricLabel"] span {
        color: #AEB8C8 !important;
        font-size: 13px !important;
        font-weight: 600 !important;
        white-space: normal !important;
    }

    [data-testid="stMetricValue"],
    [data-testid="stMetricValue"] div {
        color: #FAFAFA !important;
        font-size: clamp(21px, 2vw, 32px) !important;
        font-weight: 750 !important;
        letter-spacing: -.6px;
        white-space: normal !important;
        overflow-wrap: anywhere !important;
        text-overflow: unset !important;
    }

    /* SECTION HEADINGS */

    .section-title {
        display: block !important;
        color: #F4F4F5 !important;
        font-size: 22px !important;
        font-weight: 750 !important;
        letter-spacing: -.4px;
        padding: 4px 12px !important;
        border-left: 3px solid #60A5FA !important;
        margin: 20px 0 10px !important;
    }

    [data-testid="stCaptionContainer"] p {
        color: #A1A1AA !important;
    }

    [data-testid="stWidgetLabel"] p {
        color: #D4D4D8 !important;
        font-weight: 600 !important;
    }

    /* GRAPH OUTLINES */

    [data-testid="stPlotlyChart"] {
        background: #15181E !important;
        border: 1px solid #363C48 !important;
        border-radius: 14px !important;
        padding: 10px !important;
        box-shadow: 0 5px 20px #00000030;
        animation: edEnter .55s ease-out;
    }

    /* PANELS */

    [data-testid="stVerticalBlockBorderWrapper"],
    [data-testid="stExpander"] {
        background: #15181E !important;
        border-color: #363C48 !important;
        border-radius: 12px !important;
    }

    [data-testid="stDataFrame"] {
        border: 1px solid #363C48 !important;
        border-radius: 12px !important;
        overflow: hidden;
    }

    [data-testid="stAlert"] {
        border: 1px solid #45454A;
        border-radius: 10px;
    }

    /* INPUTS */

    [data-baseweb="select"] > div {
        background: #181B22 !important;
        border: 1px solid #414753 !important;
        border-radius: 9px !important;
        color: #FAFAFA !important;
    }

    [data-baseweb="select"] input {
        color: #FAFAFA !important;
    }

    [data-baseweb="popover"] [role="listbox"] {
        background: #181B22 !important;
    }

    [role="option"] {
        color: #FAFAFA !important;
    }

    /* ANIMATIONS */

    @keyframes edEnter {
        from {
            opacity: 0;
            transform: translateY(7px);
        }
        to {
            opacity: 1;
            transform: translateY(0);
        }
    }

    ::-webkit-scrollbar {
        width: 6px;
    }

    ::-webkit-scrollbar-thumb {
        background: #414753;
        border-radius: 6px;
    }

    @media (max-width: 768px) {
        .block-container {
            padding-left: 1rem !important;
            padding-right: 1rem !important;
        }

        .hero {
            padding: 20px !important;
        }

        .ed-topbar-tag {
            display: none;
        }
    }

    @media (prefers-reduced-motion: reduce) {
        *, *::before, *::after {
            animation: none !important;
            transition: none !important;
        }
    }

    </style>
    """, unsafe_allow_html=True)
