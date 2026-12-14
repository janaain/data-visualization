"""Render RQ7, the comparison of renewable share and semester price changes.

The semester marks the end of a comparison with the immediately preceding
semester. Group colors use the same fixed renewable baseline as the first
electricity-price chart.
"""
if not __package__:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import plotly.express as px
import streamlit as st

from dashboard.config.country_highlight import country_chart
from dashboard.config.dashboard_theme import MUTED
from dashboard.config.data_utils import RENEWABLE_GROUP_COLORS, RENEWABLE_GROUPS, load_price_changes

DEFAULT_YEAR = 2022


cached_price_changes = st.cache_data(load_price_changes)


def semester_label(period: int) -> str:
    """Convert a sortable semester number into a label such as 2022 H1."""
    year, half = divmod(period, 2)
    return f"{year} H{half + 1}"


def show_page(*, year_range=None, countries=None, semester=None) -> None:
    """Plot the latest matching price-change comparison against renewable energy share.

    With a fixed year or semester, use only observations matching that
    selection. Keep the 2021 adoption group consistent across comparisons.
    """
    changes = cached_price_changes()
    if countries is not None:
        changes = changes[changes["country"].isin(countries)]
    if changes.empty:
        st.info("No semesters have both price comparisons and renewable share data.")
        return

    # Standalone mode supplies its own year and semester widgets.
    if year_range is None:
        years = sorted((changes["period"] // 2).unique(), reverse=True)
        year = st.sidebar.selectbox(
            "Price comparison year", years,
            index=years.index(DEFAULT_YEAR) if DEFAULT_YEAR in years else 0,
        )
        year_range = (year, year)
        semester = st.sidebar.selectbox(
            "Semester", [None, 1, 2],
            format_func=lambda half: "Latest available" if half is None else f"H{half}",
        )

    changes = changes[(changes["period"] // 2).between(*year_range)]
    if semester is not None:
        changes = changes[changes["period"] % 2 == semester - 1]
    if changes.empty:
        st.info("No price changes match the selected years and semester.")
        return

    # Select a single comparison after applying the year and semester filters.
    period = changes["period"].max()
    selected = changes.loc[changes["period"].eq(period)].copy()
    unclassified = "No baseline renewable data"
    selected["group"] = selected["group"].fillna(unclassified)
    fig = px.scatter(
        selected,
        title="Household electricity price change vs. renewable energy share",
        x="renewable_share",
        y="price_change_pct",
        hover_name="country",
        color="group",
        color_discrete_map={**RENEWABLE_GROUP_COLORS, unclassified: MUTED},
        category_orders={"group": [*RENEWABLE_GROUPS, unclassified]},
        hover_data={"renewable_share": ":.1f", "price_change_pct": ":+.1f"},
        labels={
            "group": "Renewable adoption",
            "renewable_share": f"Overall renewable energy share in {period // 2} (%)",
            "price_change_pct": "Household electricity price change (%)",
        },
    )
    # Expose the exact semester pair when readers hover over a point.
    comparison = f"{semester_label(period - 1)} → {semester_label(period)}"
    fig.update_traces(
        marker={"size": 10},
        hovertemplate=(
            f"<b>%{{hovertext}}</b><br>{comparison}"
            "<br>Renewable energy share: %{x:.1f}%"
            "<br>Household price change: %{y:+.1f}%<extra>%{fullData.name}</extra>"
        ),
    )
    for trace in fig.data:
        trace.ids = trace.hovertext
    fig.add_hline(y=0, line_dash="dash", line_color=MUTED)
    country_chart(st, fig, "rq7")

if __name__ == "__main__":
    st.set_page_config(page_title="Renewable share and electricity price changes")
    show_page()
