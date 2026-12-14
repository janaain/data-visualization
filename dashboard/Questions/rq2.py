"""
RQ2: Have wealthier countries transitioned to renewable energy faster,
     and are less wealthy countries catching up?

Two charts:
  1. gap_chart     → average renewable share per wealth group over the years (is the gap closing?)
  2. speed_scatter → GDP at the start vs change per country (did richer countries move faster?)

Look for "✏️ EDIT" comments: those are the lines you are most likely to change.
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from dashboard.config.dashboard_theme import GDP_COLORS, MUTED
from dashboard.Questions.rq1 import load_rq1_data   # reuse RQ1's GDP + renewable table

# =============================================================================
# SETTINGS
# =============================================================================

# ✏️ EDIT: default period (the year slicer starts here). Our renewable data starts in 2016.
START_YEAR = 2016
END_YEAR = 2024          # last year with all 34 countries

# ✏️ EDIT: wealth groups, from lowest to highest GDP, and their colours
GROUPS = ["Lower GDP", "Middle GDP", "Higher GDP"]
COLOURS = GDP_COLORS


# =============================================================================
# 1. DATA
# =============================================================================

def load_rq2_data(start: int = START_YEAR, end: int = END_YEAR) -> pd.DataFrame:
    """Select the period and assign countries to start-year GDP terciles.

    The group assigned at the start applies throughout the period. Countries
    without start-year GDP cannot be assigned to a tercile.
    """
    df = load_rq1_data()

    # Year slicer: keep only the chosen period
    df = df[df["year"].between(start, end)]

    # Wealth groups: split countries into 3 equal-sized groups by GDP in the START year.
    # pd.qcut = "quantile cut". Groups stay fixed for the whole period.
    gdp_start = df[df["year"] == start].set_index("country")["gdp_pps"]
    groups = pd.qcut(gdp_start, 3, labels=GROUPS)
    df["wealth_group"] = df["country"].map(groups).astype("object")
    return df.dropna(subset=["wealth_group"])


def change_per_country(df: pd.DataFrame, start: int, end: int) -> pd.DataFrame:
    """Compute each country's end minus start renewable share in percentage points.

    The comparison requires observed renewable shares at both endpoints.
    """
    first = df[df["year"] == start].set_index("country")
    last = df[df["year"] == end].set_index("country")
    t = pd.DataFrame({
        "gdp_start": first["gdp_pps"],
        "share_start": first["renewable_share"],
        "share_end": last["renewable_share"],
        "wealth_group": first["wealth_group"],
    }).dropna()
    t["change_pp"] = t["share_end"] - t["share_start"]       # e.g. 15% → 20% = +5 pp
    return t


def group_averages(df: pd.DataFrame) -> pd.DataFrame:
    """Average available renewable shares by year and start-year GDP tercile.

    The gap is the higher-GDP average minus the lower-GDP average.
    """
    g = df.groupby(["year", "wealth_group"])["renewable_share"].mean().unstack().reindex(columns=GROUPS)
    g["gap"] = g["Higher GDP"] - g["Lower GDP"]               # bigger gap = poorer countries falling behind
    return g.round(1)


# =============================================================================
# 2. CHARTS
# =============================================================================

def gap_chart(df: pd.DataFrame) -> go.Figure:
    """Show each GDP group's average over time and shade the high–low gap."""
    g = group_averages(df)
    fig = go.Figure()

    # Shaded gap: invisible "Lower GDP" line, then "Higher GDP" filled down to it ("tonexty")
    fig.add_trace(go.Scatter(x=g.index, y=g["Lower GDP"], mode="lines", line=dict(width=0),
                             showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=g.index, y=g["Higher GDP"], mode="lines", line=dict(width=0),
                             fill="tonexty", fillcolor="rgba(44,115,210,0.12)",   # ✏️ EDIT: shading colour
                             name="Gap (higher − lower)", hoverinfo="skip"))

    # One line per wealth group
    for grp in GROUPS:
        fig.add_trace(go.Scatter(x=g.index, y=g[grp], mode="lines+markers", name=grp,
                                 line=dict(color=COLOURS[grp], width=3),          # ✏️ EDIT: line width
                                 hovertemplate=grp + "<br>%{x}: %{y:.1f}%<extra></extra>"))

    # Label the gap at the first and last year
    for year in g["gap"].dropna().index.intersection([g.index.min(), g.index.max()]):
        fig.add_annotation(x=year, y=g.loc[year, "Higher GDP"], text=f"gap {g.loc[year, 'gap']} pp",
                           showarrow=False, yshift=18)

    fig.update_layout(
        title="Renewable energy share over time by GDP group",   # ✏️ EDIT: title
        xaxis_title="Year", yaxis_title="Average renewable share (%)",
        template="plotly_white", height=450, legend=dict(orientation="h", y=-0.2))
    return fig


def speed_scatter(df: pd.DataFrame, start: int, end: int, *, log_x: bool = False) -> go.Figure:
    """Plot start-year GDP against the endpoint change in renewable share.

    The linear fit and Pearson correlation use raw GDP. Log mode changes
    the horizontal display scale.
    """
    t = change_per_country(df, start, end)
    fig = go.Figure()

    # One colour per wealth group
    for grp in GROUPS:
        s = t[t["wealth_group"] == grp]
        fig.add_trace(go.Scatter(x=s["gdp_start"], y=s["change_pp"], mode="markers", name=grp,
                                 ids=s.index, text=s.index,                                      # country names for hover
                                 marker=dict(size=11, color=COLOURS[grp]),           # ✏️ EDIT: dot size
                                 hovertemplate="<b>%{text}</b><br>GDP: %{x:,.0f} PPS"
                                               "<br>Change: %{y:+.1f} pp<extra></extra>"))

    title = {"text": "GDP per capita vs. change in renewable energy share"}
    if t[["gdp_start", "change_pp"]].nunique().gt(1).all():
        r = t["gdp_start"].corr(t["change_pp"])
        title["subtitle"] = {"text": f"{start}–{end} · Pearson’s r = {r:.2f} ({len(t)} countries)"}
    if t["gdp_start"].nunique() >= 2:
        slope, intercept = np.polyfit(t["gdp_start"], t["change_pp"], 1)
        xs = np.linspace(t["gdp_start"].min(), t["gdp_start"].max(), 50)
        fig.add_trace(go.Scatter(x=xs, y=slope * xs + intercept, mode="lines", hoverinfo="skip",
                                 line=dict(color=MUTED, dash="dash"), name="Trend"))

    fig.update_layout(
        title=title,
        xaxis_title=f"GDP per capita in {start} (PPS)" + (" — log scale" if log_x else ""),
        yaxis_title="Change in renewable share (pp)",
        template="plotly_white", height=450, legend=dict(orientation="h", y=-0.2))
    if log_x:
        fig.update_xaxes(type="log")
    return fig
