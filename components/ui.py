from html import escape
import streamlit as st

def apply_theme():
    pass

def hero(title, subtitle):
    st.markdown(
        f'<div class="hero">'
        f'<div class="hero-tag">EDUPRO / STUDENT INTELLIGENCE</div>'
        f'<h1>{escape(title)}</h1>'
        f'<p>{escape(subtitle)}</p>'
        f'</div>',
        unsafe_allow_html=True
    )

def section(title):
    st.markdown(
        f'<div class="section-title">{escape(title)}</div>',
        unsafe_allow_html=True
    )

def format_number(value, decimals=0):
    return f"{float(value):,.{decimals}f}"
