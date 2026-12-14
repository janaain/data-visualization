"""Render the RQ4–RQ5 scatter and combined quality-of-life score breakdown.

The selected indicator determines the scatter's horizontal axis. Each GDP
group has a linear fit over its displayed observations. The lower chart
uses the same normalized values and chooses a country from the selection.
"""
if not __package__:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from dashboard.config.country_highlight import country_chart, selected_country
from dashboard.config.dashboard_theme import BLUE, GREEN, HIGHLIGHT, MUTED, PAPER, PURPLE
from dashboard.Questions.rq5_data_utils import (
    COMBINED,
    GDP_COLORS,
    GDP_GROUPS,
    HLY,
    HLY_MEASURES,
    INDICATORS,
    LIFE_SAT,
    POVERTY,
    RENEWABLE_MEASURES,
    build_dataset,
)


@st.cache_data
def load(renewable_measure, hly_measure, sex):
    """Cache the quality-of-life dataset for the selected measure, age definition, and sex."""
    return build_dataset(renewable_measure, hly_measure, sex)


def combined_score_figure(data):
    """Show the normalized indicators and the stored combined score.

    Use the highlighted country when it has rows in the current selection.
    Otherwise use the first country alphabetically in the latest available year.
    Hover labels include the raw observations and the example year.
    """
    highlighted = data[data["country"] == selected_country()]
    example = (highlighted if not highlighted.empty else data).sort_values(
        ["year", "country"], ascending=[False, True],
    ).iloc[0]

    # Use stored normalized and combined values so the breakdown matches the scatter.
    labels = [
        "Low poverty or social exclusion",
        "Healthy life years at birth",
        "Life satisfaction",
        "Combined score",
    ]
    scores = [example[key] for key in (POVERTY, HLY, LIFE_SAT, COMBINED)]
    descriptions = [
        f"Raw rate: {example['poverty_raw']:.1f}%. Lower rates score higher.",
        f"Raw value: {example['hly_raw']:.1f} healthy years.",
        f"Raw rating: {example['life_sat_raw']:.1f} out of 10.",
        "Arithmetic mean of the three scaled scores.",
    ]
    fig = go.Figure(go.Bar(
        x=scores,
        y=labels,
        orientation="h",
        marker_color=[PURPLE, BLUE, GREEN, HIGHLIGHT],
        text=scores,
        texttemplate="%{x:.1f}",
        textposition="auto",
        customdata=descriptions,
        hovertemplate=(
            f"<b>%{{y}}</b><br>{example['country']} · {example['year']}"
            "<br>%{x:.1f} / 100<br>%{customdata}<extra></extra>"
        ),
    ))
    fig.update_layout(
        title=dict(
            text=f"How the combined score is calculated · {example['country']}",
            subtitle=dict(text="Each indicator is scaled to 0–100 across the dataset, then the three scores are averaged."),
        ),
        xaxis=dict(title="Score (0–100)", range=[0, 100]),
        yaxis=dict(autorange="reversed"),
        height=330,
        margin=dict(l=12, r=20, t=80, b=55),
    )
    return fig


def show_page(*, year_range=None, countries=None):
    # Standalone mode supplies local filters. The dashboard supplies its shared country and year filters.
    """Render renewable share against the chosen indicator and show its score breakdown.

    Build scores before applying the year and country filters so filtering
    preserves the original normalization. Use the filtered rows for the
    scatter and its within-group least-squares fits.
    """
    if year_range is None:
        renewable_measure = st.sidebar.selectbox(
            "Renewable share measure", RENEWABLE_MEASURES, index=0,
            format_func=lambda s: s.replace("Renewable energy - ", "").capitalize(),
        )
    else:
        renewable_measure = RENEWABLE_MEASURES[0]
    sex = st.sidebar.radio("Sex", ["Both", "Females", "Males"], horizontal=True)

    # Healthy life years is always measured "at birth"
    data = load(renewable_measure, HLY_MEASURES["At birth"], sex)

    all_years = sorted(data["year"].unique())
    if year_range is None:
        years = st.sidebar.multiselect("Years", all_years, default=all_years)
    else:
        years = [year for year in all_years if year_range[0] <= year <= year_range[1]]

    if countries is None:
        all_countries = sorted(data["country"].unique())
        if "countries" not in st.session_state:
            st.session_state["countries"] = all_countries
        c1, c2 = st.sidebar.columns(2)
        if c1.button("Select all", width="stretch"):
            st.session_state["countries"] = all_countries
        if c2.button("Clear", width="stretch"):
            st.session_state["countries"] = []
        countries = st.sidebar.multiselect("Countries", all_countries, key="countries")

    # Filter normalized rows without recomputing scores for the visible sample.
    filtered = data[data["year"].isin(years) & data["country"].isin(countries)]

    if filtered.empty:
        st.warning("No data for this selection. Choose at least one country and one year.")
        return

    x_choice = st.sidebar.selectbox("Quality-of-life indicator", INDICATORS, index=INDICATORS.index(COMBINED))
    show_labels = st.sidebar.checkbox("Show country labels", value=len(filtered) <= 80)

    years_shown = sorted(filtered["year"].unique())
    multi_year = len(years_shown) > 1
    symbols = ["circle", "square", "diamond", "triangle-up", "star", "hexagon"]
    symbol_of = {y: symbols[i % len(symbols)] for i, y in enumerate(years_shown)}

    fig = go.Figure()
    # Keep each group’s points and trend line under one legend entry.
    for grp in GDP_GROUPS:
        g = filtered[filtered["gdp_group"] == grp]
        if g.empty:
            continue
        fig.add_trace(go.Scatter(
            x=g[x_choice], y=g["renewable_share"],
            mode="markers+text" if show_labels else "markers",
            ids=g["country"], text=g["country"], textposition="top center",
            name=f"{grp} (n={g['country'].nunique()})", legendgroup=grp,
            marker=dict(size=12, color=GDP_COLORS[grp],
                        symbol=[symbol_of[y] for y in g["year"]],
                        line=dict(width=1, color=PAPER)),
            customdata=np.stack([g["country"], g["year"], g["gdp_pps"].round(0)], axis=-1),
            hovertemplate=("<b>%{customdata[0]}</b> (%{customdata[1]})<br>"
                           + x_choice + ": %{x:.1f}<br>"
                           "Renewable share: %{y:.1f}%<br>"
                           "GDP per capita (PPS): %{customdata[2]:,.0f}"
                           "<extra>" + grp + "</extra>"),
        ))
        # Fit the trend only over this group’s visible observations.
        fit = g[[x_choice, "renewable_share"]].dropna()
        x = fit[x_choice]
        if x.nunique() >= 2:
            slope, intercept = np.polyfit(x, fit["renewable_share"], 1)
            endpoints = np.array([x.min(), x.max()])
            fig.add_trace(go.Scatter(
                x=endpoints, y=slope * endpoints + intercept,
                mode="lines", name=f"{grp} trend", legendgroup=grp,
                showlegend=False, hoverinfo="skip",
                line=dict(color=GDP_COLORS[grp], width=2, dash="dash"),
            ))

    # Marker shape = year (only needed when more than one year is selected)
    if multi_year:
        for y in years_shown:
            fig.add_trace(go.Scatter(
                x=[None], y=[None], mode="markers", name=f"Year {y}",
                marker=dict(size=10, color=MUTED, symbol=symbol_of[y]),
            ))

    # Layout is applied once, after all traces (works for one year or many)
    fig.update_layout(
        title="Renewable share and quality of life",
        height=480,
        margin=dict(l=10, r=160, t=55, b=10),
        xaxis_title=x_choice,
        yaxis_title="Renewable share (%)",
        # legend on the right side (vertical) so it never collides with the plot or toolbar
        legend=dict(font=dict(size=11), orientation="v", x=1.01, xanchor="left",
                    y=1, yanchor="top"),
    )
    country_chart(st, fig, "rq45")
    country_chart(st, combined_score_figure(filtered), "rq45-score")


if __name__ == "__main__":
    st.set_page_config(page_title="Renewables vs quality of life", layout="wide")
    # Compact page: tighter spacing, smaller title, no visible page scrollbar
    st.markdown(
        """
        <style>
        .block-container { padding-top: 3rem; padding-bottom: 0.5rem; }
        [data-testid="stMain"] h1 { font-size: 1.6rem; padding: 0 0 0.2rem 0; }
        [data-testid="stVerticalBlock"] { gap: 0.5rem; }
        [data-testid="stSidebarHeader"] { height: 2.5rem; padding-bottom: 0; }
        [data-testid="stSidebarUserContent"] { padding-top: 0.5rem; }
        /* keep long country lists from stretching the sidebar */
        [data-testid="stSidebar"] [data-baseweb="select"] > div { max-height: 130px; overflow-y: auto; }
        /* hide the page scrollbar (mouse wheel still scrolls if needed) */
        [data-testid="stMain"], [data-testid="stAppViewContainer"], section.main { scrollbar-width: none; }
        [data-testid="stMain"]::-webkit-scrollbar,
        [data-testid="stAppViewContainer"]::-webkit-scrollbar,
        section.main::-webkit-scrollbar { display: none; }
        </style>
        """,
        unsafe_allow_html=True,
    )


    show_page()
