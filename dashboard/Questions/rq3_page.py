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
from dashboard.Questions.rq3 import (
    YEAR, load_sectors, load_sources, sector_bars, source_mix, wind_solar_correlation,
)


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

    hydro = sources.groupby("wealth_group")["Hydropower"].mean().dropna()
    lower = hydro.get("Lower GDP")
    other = hydro.drop(index="Lower GDP", errors="ignore")
    higher_value = "Unavailable"
    if len(other) == 1:
        higher_value = f"{other.iloc[0]:.0f}%"
    elif len(other) > 1:
        higher_value = f"{other.min():.0f}–{other.max():.0f}%"

    baseline_year = 2016
    baseline = sources if year == baseline_year else load_sources(baseline_year)
    if countries is not None:
        baseline = baseline[baseline.index.isin(countries)]
    baseline_r, _ = wind_solar_correlation(baseline)
    current_r, _ = wind_solar_correlation(sources)

    low_card, other_card, correlation_card = st.columns(3)
    low_card.metric("Hydropower · lower GDP", f"{lower:.0f}%" if lower is not None else "Unavailable",
                    help=f"Average share of installed renewable electricity capacity in {year}.", border=True)
    other_card.metric("Hydropower · other GDP groups", higher_value,
                      help=f"Average capacity shares for the middle- and higher-GDP groups in {year}, where available.",
                      border=True)
    if baseline_r is not None and current_r is not None and year != baseline_year:
        correlation_card.metric(f"GDP vs. wind + solar · {baseline_year}–{year}", f"{baseline_r:.2f} → {current_r:.2f}",
                                help="Pearson’s r across the selected countries with data in each year.", border=True)
    else:
        correlation_card.metric(f"GDP vs. wind + solar · {year}", f"{current_r:.2f}" if current_r is not None else "Unavailable",
                                help="Pearson’s r across the selected countries with data.", border=True)


if __name__ == "__main__":
    st.set_page_config(page_title="RQ3", layout="wide")
    show_rq3()
