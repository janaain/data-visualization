"""
Streamlit page for RQ3.

Run alone:   .venv\\Scripts\\python -m streamlit run dashboard/rq3_page.py
Or call show_rq3() from the team's main app.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # lets Python find the "dashboard" folder

import streamlit as st
from dashboard.rq1 import HYDRO_COUNTRIES
from dashboard.rq3 import YEAR, load_sectors, load_sources, sector_bars, source_mix


def show_rq3(exclude_hydro=None):
    st.header("RQ3 · Which renewable sources drive each country's transition, and does this differ by wealth?")

    # ---- FILTERS -------------------------------------------------------------
    # Year slicer (one year). ✏️ EDIT: range 2016–2024 (capacity data ends in 2024)
    year = st.slider("Year", 2016, 2024, YEAR, key="rq3_year")

    # Hydro checkbox in the sidebar (same key as RQ1/RQ2 → one checkbox controls all in the combined app)
    if exclude_hydro is None:
        exclude_hydro = st.sidebar.checkbox(f"Exclude hydropower-rich countries ({', '.join(HYDRO_COUNTRIES)})",
                                            key="exclude_hydro")

    sectors = load_sectors(year, exclude_hydro)
    sources = load_sources(year, exclude_hydro)

    # ---- ACTIVE STATE --------------------------------------------------------
    st.info(f"Showing **{year}** · {sources.index.nunique()} countries · "
            f"hydro countries **{'excluded' if exclude_hydro else 'included'}**")

    # ---- CHART 1: by sector --------------------------------------------------
    st.plotly_chart(sector_bars(sectors, year), width="stretch")

    # ---- KEY NUMBERS: wind + solar share per wealth group --------------------
    ws = (sources["Wind"] + sources["Solar"]).groupby(sources["wealth_group"]).mean()
    c1, c2, c3 = st.columns(3)
    c1.metric("Wind + solar, higher GDP", f"{ws['Higher GDP']:.0f}% of capacity")
    c2.metric("Wind + solar, middle GDP", f"{ws['Middle GDP']:.0f}% of capacity")
    c3.metric("Wind + solar, lower GDP", f"{ws['Lower GDP']:.0f}% of capacity")

    # ---- CHART 2: by source --------------------------------------------------
    view = st.radio("Show sources by", ["Wealth group", "Country"], horizontal=True, key="rq3_view")
    st.plotly_chart(source_mix(sources, year, by="group" if view == "Wealth group" else "country"),
                    width="stretch")

    st.caption("Wealth groups = GDP per capita (PPS) in the selected year, split into 3 equal-sized groups. "
               "Electricity share can exceed 100% when a country produces more renewable electricity than it uses. "
               "Source: Eurostat nrg_ind_ren, nrg_inf_epcrw, nama_10_pc.")


if __name__ == "__main__":
    st.set_page_config(page_title="RQ3", layout="wide")
    show_rq3()
