"""
RQ6 (Streamlit page)
Did prices change differently between 2021 and 2025 in high- and
low-renewable countries?

Line chart: x = semester, y = household electricity price in euros,
dot size = annual renewable share.

Run from the repository root:
    streamlit run dashboard/Questions/RQ_6.py
"""

if not __package__:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard.config.country_highlight import COUNTRY_COLOR, country_chart, selected_country
from dashboard.config.dashboard_theme import INK, PALETTE, PAPER
from dashboard.config.data_utils import (
    RENEWABLE_BASELINE_YEAR,
    RENEWABLE_GROUP_COLORS,
    RENEWABLE_GROUPS,
    RENEWABLE_MEASURES,
    build_rq6_dataset,
)


START_YEAR = 2021
END_YEAR = 2025
UNIT = "€/kWh"
NO_GROUP = "No group"


@st.cache_data(show_spinner=False)
def get_data(start, end, measure, complete_only):
    """Cache euro-denominated prices at semester resolution and group them using the fixed baseline."""
    return build_rq6_dataset(
        start, end, "Euro", None, measure, RENEWABLE_BASELINE_YEAR, "median",
        complete_only=complete_only, keep_semesters=True,
    )


# ----------------------------------------------------------------------------
# Chart helpers
# ----------------------------------------------------------------------------
def dot_px(share):
    """Convert renewable share in percent to a marker diameter in pixels."""
    return 8 + share * 0.6


def build_figure(df, start, end, show_countries, highlight=None):
    """Plot household prices by semester as country lines or unweighted group means.

    Marker sizes encode annual renewable shares. In group mode the selected
    country can be overlaid for comparison with the group averages.
    """
    fig = go.Figure()
    colors = RENEWABLE_GROUP_COLORS
    df = df.assign(period=df["year"] * 2 + df["semester"] - 1)
    # Reserve one position per semester so the axis shows periods even when observations are missing.
    periods = list(range(2 * start, 2 * end + 2))
    counts = df.groupby("period")["country"].nunique()
    labels = {p: f"{p // 2} H{p % 2 + 1}" for p in periods}
    ticktext = [f"{labels[p]}<br>(n={counts.get(p, 0)})" for p in periods]

    # Compute the group means and renewable-share marker sizes independently.
    if not show_countries:
        annual_share = (
            df.drop_duplicates(["country", "year"])
            .groupby(["group", "year"])["renewable_share"].mean()
            .rename("share")
        )
        agg = (
            df.groupby(["group", "year", "period"], as_index=False)
            .agg(price=("price", "mean"), n=("country", "nunique"))
            .join(annual_share, on=["group", "year"])
        )
        for g in RENEWABLE_GROUPS:
            d = agg[agg["group"] == g]
            if d.empty:
                continue
            fig.add_trace(go.Scatter(
                x=d["period"], y=d["price"], mode="lines+markers", name=g,
                line=dict(color=colors[g], width=3),
                marker=dict(size=dot_px(d["share"]), color=colors[g],
                            line=dict(color=INK, width=1)),
                text=[labels[p] for p in d["period"]],
                customdata=d[["share", "n"]].values,
                hovertemplate=(f"<b>{g}</b><br>%{{text}}<br>"
                               f"Avg price %{{y:.3f}} {UNIT}<br>"
                               "Avg renewable share %{customdata[0]:.1f}%<br>"
                               "Countries: %{customdata[1]}<extra></extra>"),
            ))
    # Show every country in No group mode, or overlay the highlighted country on the group chart.
    country_lines = df if show_countries else df[df["country"] == highlight]
    dashes = ("solid", "dot", "dash", "longdash", "dashdot", "longdashdot")
    for index, (country, d) in enumerate(country_lines.groupby("country")):
        color = COUNTRY_COLOR if country == highlight else PALETTE[index % len(PALETTE)]
        fig.add_trace(go.Scatter(
            x=d["period"], y=d["price"], mode="lines+markers", name=country,
            # Give each semester mark a unique Plotly identity while linking the full trace to its country.
            ids=[f"{country}:{period}" for period in d["period"]],
            meta={"country": country},
            line=dict(
                color=color, width=3 if country == highlight else 1.5,
                dash=dashes[(index // len(PALETTE)) % len(dashes)],
            ),
            opacity=0.75,
            marker=dict(size=dot_px(d["renewable_share"]), color=color,
                        line=dict(color=PAPER, width=0.5)),
            text=[labels[p] for p in d["period"]],
            customdata=d[["renewable_share"]].values,
            hovertemplate=(f"<b>{country}</b><br>%{{text}}<br>"
                           f"Price %{{y:.3f}} {UNIT}<br>"
                           "Renewable share %{customdata[0]:.1f}%<extra></extra>"),
        ))

    fig.update_layout(
        title="Household electricity prices by renewable adoption",
        template="plotly_white",
        height=620,
        margin=dict(l=10, r=10, t=55, b=10),
        xaxis=dict(
            title="Semester", tickmode="array", tickvals=periods, ticktext=ticktext,
            range=[periods[0] - 0.4, periods[-1] + 0.4],
        ),
        yaxis=dict(title=f"Household electricity price ({UNIT})"),
        legend=dict(groupclick="toggleitem"),
        hovermode="closest",
    )
    return fig


def price_change(df, y0, y1):
    """Compare endpoint prices using matching semesters within each country."""
    if y0 == y1:
        return None
    wide = df.pivot(index=["country", "group", "semester"], columns="year", values="price")
    if y0 not in wide.columns or y1 not in wide.columns:
        return None
    wide = wide[[y0, y1]].dropna().groupby(level=["country", "group"]).mean().reset_index()
    if wide.empty:
        return None
    out = wide.groupby("group").agg(start=(y0, "mean"), end=(y1, "mean"),
                                    n=("country", "nunique"))
    out["abs"] = out["end"] - out["start"]
    out["pct"] = out["abs"] / out["start"].where(out["start"].ne(0)) * 100
    return y0, y1, out


def show_price_summary(df, start, end, groups):
    """Summarize matched endpoint changes and correlation of the plotted means."""
    st.subheader(f"Electricity price summary, {start}–{end}" if start != end
                 else f"Electricity price summary, {start}")
    columns = st.columns(len(groups) + 1)
    change = price_change(df, start, end)
    changes = change[2] if change is not None else pd.DataFrame()
    for column, group in zip(columns, groups):
        if group in changes.index and pd.notna(changes.loc[group, "pct"]):
            row = changes.loc[group]
            column.metric(group, f"{row['pct']:+.1f}%", help=f"{int(row['n'])} matched countries")
        else:
            column.metric(group, "Unavailable")

    paired_prices = (
        df.pivot_table(index=["year", "semester"], columns="group", values="price", aggfunc="mean")
        .reindex(columns=list(RENEWABLE_GROUPS))
        .dropna()
    )
    if len(paired_prices) >= 2 and paired_prices.nunique().gt(1).all():
        high, low = RENEWABLE_GROUPS
        correlation = paired_prices[high].corr(paired_prices[low])
        columns[-1].metric(
            "Pearson’s r", f"{correlation:.3f}",
            help=f"Correlation between group average prices across {len(paired_prices)} shared semesters.",
        )
    else:
        columns[-1].metric(
            "Pearson’s r", "Unavailable",
            help="Requires at least two shared semesters and varying prices in both groups.",
        )

    if change is not None:
        st.caption("Price changes use matching semesters within each country in the first and last selected years.")
    elif start == end:
        st.caption("Select two different years to compare price changes.")
    else:
        st.caption("No matching country and semester observations in the first and last selected years.")


# ----------------------------------------------------------------------------
# Page
# ----------------------------------------------------------------------------


def show_page(*, year_range=None, countries=None):
    # ---- Sidebar filters ---------------------------------------------------------
    """Read the price-chart filters, select the supported years, and render the trend."""
    st.sidebar.subheader("Electricity price chart")

    if year_range is None:
        year_range = st.sidebar.slider(
            "Years", min_value=START_YEAR, max_value=END_YEAR, value=(START_YEAR, END_YEAR),
        )
        measure = st.sidebar.selectbox(
            "Renewable measure", RENEWABLE_MEASURES, index=0,
            format_func=lambda m: m.replace("Renewable energy - ", "").capitalize(),
        )

    else:
        measure = RENEWABLE_MEASURES[0]

    groups_shown = st.sidebar.multiselect(
        "Groups to show", [*RENEWABLE_GROUPS, NO_GROUP], default=RENEWABLE_GROUPS,
        help="Select No group to show individual country lines across all groups.",
    )
    show_countries = NO_GROUP in groups_shown
    complete_only = st.sidebar.checkbox(
        "Only countries with a price in every selected year",
        help="Requires at least one plotted semester per country in each selected year.",
    )

    # ---- Data ----------------------------------------------------------------------
    start, end = max(year_range[0], START_YEAR), min(year_range[1], END_YEAR)
    if start > end:
        st.info("This price chart covers 2021–2025.")
        return
    df = get_data(start, end, measure, complete_only)
    if not show_countries:
        df = df[df["group"].isin(groups_shown)]

    if df.empty:
        st.warning("No data for these filters. Try widening the year range or groups.")
        return

    if countries is None:
        country_options = sorted(df["country"].unique())
        countries = st.sidebar.multiselect("Countries", country_options, default=country_options)

    df = df[df["country"].isin(countries)]
    if df.empty:
        st.info("No electricity prices match the selected countries and years.")
        return

    fig = build_figure(df, start, end, show_countries, highlight=selected_country())
    country_chart(st, fig, "rq6")
    if not show_countries:
        show_price_summary(df, start, end, [group for group in RENEWABLE_GROUPS if group in groups_shown])

if __name__ == "__main__":
    st.set_page_config(page_title="RQ6 - Electricity prices", layout="wide")
    show_page()
