import streamlit as st

COLORS = [
    "#60A5FA", "#34D399", "#A78BFA",
    "#FBBF24", "#F472B6", "#22D3EE",
    "#818CF8", "#FB7185", "#2DD4BF",
    "#FB923C", "#A3E635", "#C084FC"
]

def show_chart(fig, height=420):

    fig.update_layout(
        template="plotly_dark",
        height=height,
        paper_bgcolor="#141416",
        plot_bgcolor="#141416",
        font=dict(
            family="Arial, sans-serif",
            color="#D4D4D8",
            size=12
        ),
        title_font=dict(
            size=19,
            color="#FAFAFA"
        ),
        margin=dict(l=25, r=25, t=60, b=35),
        legend_title_text="",
        hoverlabel=dict(
            bgcolor="#18181B",
            font_color="#FAFAFA",
            bordercolor="#3F3F46"
        ),
        transition_duration=350,
        colorway=COLORS
    )

    fig.update_xaxes(
        gridcolor="#27272A",
        linecolor="#3F3F46",
        zerolinecolor="#27272A"
    )

    fig.update_yaxes(
        gridcolor="#27272A",
        linecolor="#3F3F46",
        zerolinecolor="#27272A"
    )

    st.plotly_chart(
        fig,
        width="stretch",
        theme=None,
        config={
            "displaylogo": False,
            "responsive": True
        }
    )
