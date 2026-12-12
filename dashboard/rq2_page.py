"""
Streamlit page for RQ2.

Run alone:   .venv\\Scripts\\python -m streamlit run dashboard/rq2_page.py
Or call show_rq2() from the team's main app.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # lets Python find the "dashboard" folder

import streamlit as st
from dashboard.rq1 import HYDRO_COUNTRIES
from dashboard.rq2 import START_YEAR, END_YEAR, load_rq2_data, change_per_country, group_averages, gap_chart, speed_scatter


def show_rq2(exclude_hydro=None):
    st.header("RQ2 · Have wealthier countries transitioned faster, and are less wealthy countries catching up?")

    # ---- FILTERS -------------------------------------------------------------
    # Year slicer: pick the start and end year. ✏️ EDIT: range (2016, 2025) or default period
    start, end = st.slider("Years", 2016, 2025, (START_YEAR, END_YEAR), key="rq2_years")
    if start == end:
        st.warning("Pick at least two different years.")
        return

    # Hydro checkbox in the sidebar (same key as RQ1, so one checkbox controls both in the combined app)
    if exclude_hydro is None:
        exclude_hydro = st.sidebar.checkbox(f"Exclude hydropower-rich countries ({', '.join(HYDRO_COUNTRIES)})",
                                            key="exclude_hydro")

    df = load_rq2_data(start, end, exclude_hydro)

    # ---- ACTIVE STATE: show what is selected ---------------------------------
    st.info(f"Showing **{start} → {end}** · {df['country'].nunique()} countries · "
            f"hydro countries **{'excluded' if exclude_hydro else 'included'}**")

    # ---- KEY NUMBERS ---------------------------------------------------------
    t = change_per_country(df, start, end)
    g = group_averages(df)
    avg = t.groupby("wealth_group")["change_pp"].mean()
    c1, c2, c3 = st.columns(3)
    c1.metric("Avg change, higher GDP", f"{avg['Higher GDP']:+.1f} pp")
    c2.metric("Avg change, lower GDP", f"{avg['Lower GDP']:+.1f} pp")
    c3.metric(f"Gap in {end}", f"{g.loc[end, 'gap']:.1f} pp",
              delta=f"{g.loc[end, 'gap'] - g.loc[start, 'gap']:+.1f} pp since {start}",
              delta_color="inverse")     # gap growing = red, shrinking = green

    # ---- CHARTS --------------------------------------------------------------
    st.plotly_chart(gap_chart(df), width="stretch")
    st.plotly_chart(speed_scatter(df, start, end), width="stretch")

    st.caption("Wealth groups = GDP per capita (PPS) in the start year, split into 3 equal-sized groups. "
               "pp = percentage points. Source: Eurostat nrg_ind_ren, nama_10_pc.")


if __name__ == "__main__":
    st.set_page_config(page_title="RQ2", layout="wide")
    show_rq2()
