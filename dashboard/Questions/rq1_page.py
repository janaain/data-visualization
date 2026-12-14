"""
Streamlit page for RQ1 (the dashboard part).

Run alone:   .venv\\Scripts\\python -m streamlit run dashboard/Questions/rq1_page.py
Or call show_rq1() from the team's main app.

Look for "✏️ EDIT" comments for the parts you are most likely to change.
"""

if not __package__:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import streamlit as st
from dashboard.config.country_highlight import country_chart
from dashboard.Questions.rq1 import load_rq1_data, rq1_scatter


def show_rq1(*, year_range=None, countries=None, log_x=None, comparison_range=None):
    """Render the GDP versus renewable share snapshot.

    Combined mode uses the latest eligible year in the supplied interval.
    Standalone mode supplies a local year slider and GDP scale control.
    """
    df = load_rq1_data()
    years = sorted(df["year"].unique())

    if year_range is None:
        year = st.sidebar.slider("Year", int(years[0]), int(years[-1]), 2024, key="rq1_year")
    if countries is not None:
        df = df[df["country"].isin(countries)]
    if year_range is not None:
        year = df.loc[df["year"].between(*year_range), "year"].max()
    if log_x is None:
        log_x = st.sidebar.checkbox("Log scale for GDP", key="rq1_log")
    if df[df["year"] == year].empty:
        st.info("No GDP and renewable-share data for the selected filters.")
        return

    country_chart(st, rq1_scatter(df, year, log_x), "rq1")

    start, end = comparison_range or (years[0], years[-1])
    history = df[df["year"].between(start, end)]
    correlations = {}
    for period, group in history.groupby("year"):
        paired = group[["gdp_pps", "renewable_share"]].dropna()
        if paired.nunique().gt(1).all():
            correlations[period] = paired["gdp_pps"].corr(paired["renewable_share"])
    snapshot, history_card = st.columns(2)
    sample_size = len(df.loc[df["year"].eq(year), ["gdp_pps", "renewable_share"]].dropna())
    snapshot.metric(f"GDP vs. renewable share · {year}", f"{correlations[year]:.2f}" if year in correlations else "Unavailable",
                    help=f"Pearson’s r across {sample_size} countries.", border=True)
    history_card.metric(
        f"Annual correlation range · {start}–{end}",
        f"{min(correlations.values()):.2f} to {max(correlations.values()):.2f}" if correlations else "Unavailable",
        help="Lowest and highest annual Pearson correlations for the selected countries.", border=True,
    )


if __name__ == "__main__":
    st.set_page_config(page_title="RQ1", layout="wide")
    show_rq1()
