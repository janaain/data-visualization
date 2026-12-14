"""Streamlit entry point and navigation for the European energy dashboard.

The entry point owns the sidebar filters and shared country selection. It
passes a year range to time-series views and a single year to snapshot
views when a fixed year is selected. Individual question pages handle the
data and figure construction.
"""

import sys
from pathlib import Path

import streamlit as st

# Allow Streamlit to import dashboard packages when it runs this file as a script.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dashboard.Questions.rq2 import END_YEAR, START_YEAR
from dashboard.config.country_highlight import enable_country_highlight, selected_country
from dashboard.config.data_utils import load_renewable_data
from dashboard.config.overview_page import TITLE, load_gdp, show_page as show_overview_maps
from dashboard.Questions.rq1_page import show_rq1
from dashboard.Questions.rq2_page import show_rq2
from dashboard.Questions.rq3_page import show_rq3
from dashboard.Questions.RQ_4_5 import show_page as show_quality_of_life
from dashboard.Questions.RQ_6 import show_page as show_rq6
from dashboard.Questions.RQ7_page import show_page as show_rq7
from dashboard.Questions.RQ8_page import show_page as show_country_profiles

def show_overview():
    """Render the three overview maps using the dashboard's snapshot filters."""
    show_overview_maps(**snapshot_filters)


@st.cache_data
def country_options():
    """Return the sorted set of countries observed in GDP or renewable data."""
    return sorted(set(load_renewable_data()["country"]) | set(load_gdp()["country"]))


def sidebar_filters():
    """Read the inclusive year range, optional snapshot year, and country filter.

    An empty country selection means all available countries. Automatic
    leaves the snapshot year to the receiving page's default behavior.
    """
    year_range = st.sidebar.slider("Years", START_YEAR, 2025, (START_YEAR, END_YEAR), key="dashboard_years")
    fixed_years = list(range(year_range[1], year_range[0] - 1, -1))
    fixed_year = st.sidebar.selectbox(
        "Fixed year",
        [*fixed_years, None],
        index=len(fixed_years),
        format_func=lambda year: "Automatic" if year is None else str(year),
        key="dashboard_fixed_year",
    )
    options = country_options()
    selected = st.sidebar.multiselect("Countries", options, placeholder="All countries", key="dashboard_countries")
    countries = set(selected or options)
    return year_range, countries, fixed_year


# Tab renderers pass the appropriate filter context to each research question.
def show_wealth():
    """Render RQ1–RQ3 and share one GDP log-scale control between the two GDP scatters."""
    log_x = st.sidebar.checkbox("Log scale for GDP", key="wealth_gdp_log")
    show_rq1(log_x=log_x, comparison_range=shared_filters["year_range"], **snapshot_filters)
    show_rq2(side_by_side=True, log_x=log_x, **shared_filters)
    show_rq3(**snapshot_filters)


def show_electricity_prices():
    """Render the price trend over the year range and the scatter for a chosen semester."""
    show_rq6(**shared_filters)
    semester = st.sidebar.selectbox(
        "Price-change semester", [None, 1, 2],
        format_func=lambda half: "Latest available" if half is None else f"H{half}",
        key="electricity_semester",
    )
    st.caption("For the price-change scatter below, choose Fixed year → 2022 and Price-change semester → H1.")
    show_rq7(semester=semester, **snapshot_filters)


def show_quality_section():
    """Use a single year for both quality-of-life charts, defaulting to the dashboard end year."""
    quality_year = END_YEAR if fixed_year is None else fixed_year
    show_quality_of_life(year_range=(quality_year, quality_year), countries=countries)


def show_profiles_section():
    """Render the three views of the selected year's country clusters."""
    show_country_profiles(**snapshot_filters)


if __name__ == "__main__":
    # Configure the dashboard shell before mounting navigation or widgets.
    st.set_page_config(page_title=TITLE, layout="wide")
    st.html("""
        <style>
        [data-testid="stMainBlockContainer"] { padding-top: 3.25rem; }
        [data-testid="stMainBlockContainer"] h1 { padding-top: 0; }
        @media (max-width: 640px) {
            [data-testid="stMainBlockContainer"] { padding-top: 4rem; }
        }
        </style>
    """)
    overview = st.Page(show_overview, title="Overview", default=True)
    analysis_pages = [
        st.Page(show_wealth, title="Wealth and the energy transition", url_path="wealth"),
        st.Page(show_quality_section, title="Quality of life", url_path="quality-of-life"),
        st.Page(show_electricity_prices, title="Household electricity prices", url_path="electricity-prices"),
        st.Page(show_profiles_section, title="Country profiles", url_path="country-profiles"),
    ]
    page = st.navigation([overview, *analysis_pages])
    # Build separate filter contexts for time-series and snapshot charts.
    year_range, countries, fixed_year = sidebar_filters()
    shared_filters = {"year_range": year_range, "countries": countries}
    snapshot_filters = {
        **shared_filters,
        "year_range": (fixed_year, fixed_year) if fixed_year is not None else year_range,
    }
    # Mount the selection handler before drawing charts so all tabs use the same country.
    with st.sidebar:
        enable_country_highlight(country_options())
        if selected_country():
            st.caption(f"Highlighted country: {selected_country()}")
    if page.url_path:
        st.title(page.title)
    page.run()
