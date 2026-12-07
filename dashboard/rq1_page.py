"""Streamlit section for RQ1. Run alone with:  streamlit run dashboard/rq1_page.py
or call show_rq1() from the team's main app."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import streamlit as st
from dashboard.rq1 import load_rq1_data, rq1_scatter, rq1_correlations


def show_rq1():
    st.header("RQ1 · Are wealthier countries more dependent on renewable energy?")
    df = load_rq1_data()
    years = sorted(df["year"].unique())

    col1, col2 = st.columns([3, 1])
    year = col1.slider("Year", min_value=int(years[0]), max_value=int(years[-1]), value=2024)
    log_x = col2.checkbox("Log scale for GDP")

    st.plotly_chart(rq1_scatter(df, year, log_x), use_container_width=True)

    c = rq1_correlations(df, year)
    m1, m2, m3 = st.columns(3)
    m1.metric("Countries", c["n_countries"])
    m2.metric("Correlation, all countries", f"{c['pearson_all']:.2f}")
    m3.metric("Correlation, without hydro countries", f"{c['pearson_no_hydro']:.2f}")


if __name__ == "__main__":
    st.set_page_config(page_title="RQ1", layout="wide")
    show_rq1()
