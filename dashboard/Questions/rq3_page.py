"""
Streamlit page for RQ3.

Run alone:   .venv\\Scripts\\python -m streamlit run dashboard/Questions/rq3_page.py
Or call show_rq3() from the team's main app.
"""

if not __package__:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import streamlit as st
from dashboard.config.country_highlight import country_chart, selected_country
from dashboard.Questions.rq3 import YEAR, load_sectors, load_sources, sector_bars, source_mix


def show_rq3(*, year_range=None, countries=None):
    # ---- FILTERS -------------------------------------------------------------
    # Year slicer (one year). ✏️ EDIT: range 2016–2024 (capacity data ends in 2024)
    """Render the sector and capacity charts and handle their different data coverage."""
    if year_range is None:
        year = st.sidebar.slider("Year", 2016, YEAR, YEAR, key="rq3_year")
    else:
        year = max(year_range[0], min(year_range[1], YEAR))

    sectors = load_sectors(year)
    if countries is not None:
        sectors = sectors[sectors["country"].isin(countries)]
    country = selected_country()
    if sectors.empty:
        st.info(f"No renewable energy use by sector for the selected filters in {year}.")
    else:
        country_chart(st, sector_bars(sectors, year, country=country), "rq3-sectors")

    if year > YEAR:
        st.info(f"Installed renewable-capacity data ends in {YEAR}.")
        return
    sources = load_sources(year)
    if countries is not None:
        sources = sources[sources.index.isin(countries)]
    if sources.empty:
        st.info(f"No installed renewable capacity for the selected filters in {year}.")
        return

    view = st.sidebar.radio("Show sources by", ["Wealth group", "Country"], horizontal=True, key="rq3_view")
    mode = "group" if view == "Wealth group" else "country"
    country_chart(st, source_mix(sources, year, by=mode, country=country), "rq3-sources")


if __name__ == "__main__":
    st.set_page_config(page_title="RQ3", layout="wide")
    show_rq3()
