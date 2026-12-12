"""
Streamlit page for RQ1 (the dashboard part).

Run alone:   .venv\\Scripts\\python -m streamlit run dashboard/rq1_page.py
Or call show_rq1() from the team's main app.

Look for "✏️ EDIT" comments for the parts you are most likely to change.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # lets Python find the "dashboard" folder

import streamlit as st
from dashboard.rq1 import load_rq1_data, filter_hydro, rq1_scatter, rq1_correlations, HYDRO_COUNTRIES


def show_rq1(exclude_hydro=None):
    # ✏️ EDIT: section title
    st.header("RQ1 · Are wealthier countries more dependent on renewable energy?")
    df = load_rq1_data()
    years = sorted(df["year"].unique())

    # ---- CONTROLS -----------------------------------------------------------
    # HYDRO ON/OFF CHECKBOX (sidebar). When this page runs on its own it creates the checkbox;
    # in the combined dashboard the main app creates ONE checkbox and passes its value in,
    # so the same checkbox controls RQ1 and RQ2.
    if exclude_hydro is None:
        exclude_hydro = st.sidebar.checkbox(f"Exclude hydropower-rich countries ({', '.join(HYDRO_COUNTRIES)})",
                                            key="exclude_hydro")
    show_hydro = not exclude_hydro

    col1, col2 = st.columns([3, 1])
    # ✏️ EDIT: default year (value=2024)
    year = col1.slider("Year", min_value=int(years[0]), max_value=int(years[-1]), value=2024, key="rq1_year")
    log_x = col2.checkbox("Log scale for GDP", key="rq1_log")

    # ---- ACTIVE STATE: tell the user what is shown --------------------------
    n = len(filter_hydro(df[df["year"] == year], show_hydro))
    st.info(f"Showing **{year}** · {n} countries · hydro countries **{'included' if show_hydro else 'excluded'}**"
            f"{' · log scale' if log_x else ''}")

    # ---- MAIN CHART ---------------------------------------------------------
    st.plotly_chart(rq1_scatter(df, year, log_x, show_hydro), width="stretch")

    # ---- NUMBERS UNDER THE CHART --------------------------------------------
    c = rq1_correlations(df, year)
    m1, m2, m3 = st.columns(3)
    if show_hydro:
        m1.metric("Countries", c["n_countries"])
        m2.metric("Correlation, all countries", f"{c['pearson_all']:.2f}")
        m3.metric("Correlation, without hydro", f"{c['pearson_no_hydro']:.2f}")
    else:
        m1.metric("Countries", n)
        m2.metric("Correlation, without hydro", f"{c['pearson_no_hydro']:.2f}")
        m3.metric("Rank correlation (Spearman)", f"{c['spearman_no_hydro']:.2f}")

    # ✏️ EDIT: the explanation text under the chart
    st.caption("r close to 0 = no relationship; negative = richer countries have a LOWER renewable share. "
               "Source: Eurostat nama_10_pc, nrg_ind_ren.")


if __name__ == "__main__":
    st.set_page_config(page_title="RQ1", layout="wide")
    show_rq1()
