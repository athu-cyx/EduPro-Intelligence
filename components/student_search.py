def matches(ids, query):
    term = query.strip().upper()
    if not term:
        return ids
    digits = term.removeprefix("U")
    if not digits.isascii() or not digits.isdigit() or len(digits) > 5:
        return []
    exact = "U" + digits.zfill(5)
    return sorted((uid for uid in ids if digits in uid),
                  key=lambda uid: (uid != exact, uid))


def student_picker(profiles):
    import streamlit as st
    ids = sorted(profiles["UserID"].dropna().astype(str).unique())
    if not ids:
        st.error("No student records available.")
        st.stop()
    state = st.session_state
    if state.get("selected_learner") not in ids:
        state.selected_learner = ids[0]

    def reset():
        state.ed_query = ""

    query = st.text_input("Search by student ID", key="ed_query",
                          placeholder="U00042 or 42", max_chars=12)
    found = matches(ids, query)
    current = state.selected_learner
    if query.strip():
        if found:
            st.caption(f"{len(found):,} matches · Select an ID below")
        else:
            st.warning(f"No matching ID. Still viewing {current}.")
        st.button("Clear search", key="ed_clear", on_click=reset)
    if found:
        def choose():
            if state.ed_pick is not None:
                state.selected_learner = state.ed_pick

        st.selectbox("Select Learner ID", found,
                     index=found.index(current) if current in found else None,
                     placeholder="Choose a student", key="ed_pick",
                     on_change=choose)
    st.caption(f"Viewing {state.selected_learner}")
    return state.selected_learner


def polish():
    import streamlit as st
    st.markdown("""
    <style>
    .stApp .hero {
      background:radial-gradient(ellipse at 96% 0%,#153b43,transparent 57%),
        linear-gradient(115deg,#10131c,#111c31) !important;
      border:1px solid #395572 !important;
      border-left:4px solid #54dfc5 !important;
      border-radius:18px !important;
    }
    .stApp .hero::after {
      border:1px solid #64f5dd40 !important;
      box-shadow:0 0 0 22px #6af2e008,0 0 0 48px #6af2e008;
    }
    .stApp .hero-tag,.stApp .ed-menu-label {color:#72e8d5 !important}
    .stApp .hero p {color:#c4d2e5 !important}
    .stApp [data-testid="stMetric"] {
      background:linear-gradient(135deg,#171f2c,#10141c) !important;
      border:1px solid #47596f !important;
      border-top:3px solid #6caaff !important;
    }
    .stApp [data-testid="stMetric"]:hover {
      border-color:#64dec6 !important;
      box-shadow:0 8px 24px #02061180 !important;
    }
    .stApp [data-testid="stPlotlyChart"] {
      border:1px solid #39495c !important;
      border-radius:16px !important;
    }
    .stApp .st-key-ed_query [data-baseweb="input"] {
      border:1px solid #52748b !important;
      background:#0c141e !important;
      border-radius:12px !important;
      transition:box-shadow .18s ease;
    }
    .stApp .st-key-ed_query input {color:#f3f7ff !important}
    .stApp .st-key-ed_query [data-baseweb="input"]:focus-within {
      border-color:#54dfc5 !important;box-shadow:0 0 0 3px #54dfc51c;
    }
    .stApp .st-key-active_nav a {
      background:linear-gradient(100deg,#123738,#152439) !important;
      border:1px solid #377577 !important;
    }
    @media(max-width:768px){
      .stApp .hero {padding:18px !important}
      .stApp .hero::after {display:none}
      .stApp [data-testid="stMetric"] {padding:14px !important}
    }
    @media(prefers-reduced-motion:reduce){
      .stApp .st-key-ed_query [data-baseweb="input"] {transition:none}
    }
    </style>
    """, unsafe_allow_html=True)
