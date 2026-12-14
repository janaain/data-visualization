"""
Streamlit page for RQ2.

Run alone:   .venv\\Scripts\\python -m streamlit run dashboard/Questions/rq2_page.py
Or call show_rq2() from the team's main app.
"""

if not __package__:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import streamlit as st
from dashboard.config.country_highlight import COUNTRY_COLOR, country_chart, selected_country
import plotly.graph_objects as go
from dashboard.Questions.rq2 import START_YEAR, END_YEAR, load_rq2_data, change_per_country, gap_chart, speed_scatter


def show_rq2(*, side_by_side=False, year_range=None, countries=None, log_x=False):
    # ---- FILTERS -------------------------------------------------------------
    # Year slicer: pick the start and end year. ✏️ EDIT: range (2016, 2025) or default period
    """Render the GDP-group trends and country-level change comparison.

    The range defines both comparison endpoints. The country filter is
    applied after the reference GDP groups are assigned.
    """
    if year_range is None:
        year_range = st.sidebar.slider("Comparison period", 2016, 2025, (START_YEAR, END_YEAR), key="rq2_years")
    start, end = year_range
    if start == end:
        st.warning("Pick at least two different years.")
        return

    df = load_rq2_data(start, end)
    if countries is not None:
        df = df[df["country"].isin(countries)]
    t = change_per_country(df, start, end)
    if t.empty:
        st.info("No selected countries have renewable-share data in both comparison years.")
        return

    gap_panel, change_panel = st.columns(2) if side_by_side else (st, st)
    gap_figure = gap_chart(df)
    change_figure = speed_scatter(df, start, end, log_x=log_x)
    country = selected_country()
    if country:
        series = df[df["country"] == country].sort_values("year")
        if not series.empty:
            gap_figure.add_trace(go.Scatter(
                x=series["year"], y=series["renewable_share"], ids=series["country"],
                mode="lines+markers", name=country, line=dict(color=COUNTRY_COLOR, width=3),
            ))
    country_chart(gap_panel, gap_figure, "rq2-gap")
    country_chart(change_panel, change_figure, "rq2-change")


if __name__ == "__main__":
    st.set_page_config(page_title="RQ2", layout="wide")
    show_rq2()
