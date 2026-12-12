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

from dashboard.rq1 import load_rq1_data, HYDRO_COUNTRIES   # reuse RQ1's GDP + renewable table

# =============================================================================
# SETTINGS
# =============================================================================

# ✏️ EDIT: default period (the year slicer starts here). Our renewable data starts in 2016.
START_YEAR = 2016
END_YEAR = 2024          # last year with all 34 countries

# ✏️ EDIT: wealth groups, from lowest to highest GDP, and their colours
GROUPS = ["Lower GDP", "Middle GDP", "Higher GDP"]
COLOURS = {"Lower GDP": "#f47230", "Middle GDP": "#00b894", "Higher GDP": "#257de0"}


# =============================================================================
# 1. DATA
# =============================================================================

def load_rq2_data(start: int = START_YEAR, end: int = END_YEAR, exclude_hydro: bool = False) -> pd.DataFrame:
    """RQ1 table, limited to the chosen years, with a wealth group for each country."""
    df = load_rq1_data()

    # Year slicer: keep only the chosen period
    df = df[df["year"].between(start, end)]

    # Hydro checkbox: drop Norway, Austria, Sweden
    if exclude_hydro:
        df = df[~df["country"].isin(HYDRO_COUNTRIES)]

    # Wealth groups: split countries into 3 equal-sized groups by GDP in the START year.
    # pd.qcut = "quantile cut". Groups stay fixed for the whole period.
    gdp_start = df[df["year"] == start].set_index("country")["gdp_pps"]
    groups = pd.qcut(gdp_start, 3, labels=GROUPS)
    df["wealth_group"] = df["country"].map(groups).astype("object")
    return df.dropna(subset=["wealth_group"])


def change_per_country(df: pd.DataFrame, start: int, end: int) -> pd.DataFrame:
    """One row per country: renewable share at start and end, and the change in percentage points (pp)."""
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
    """Average renewable share per wealth group per year + the gap (higher − lower)."""
    g = df.groupby(["year", "wealth_group"])["renewable_share"].mean().unstack()[GROUPS]
    g["gap"] = g["Higher GDP"] - g["Lower GDP"]               # bigger gap = poorer countries falling behind
    return g.round(1)


# =============================================================================
# 2. CHARTS
# =============================================================================

def gap_chart(df: pd.DataFrame) -> go.Figure:
    """CHART 1 — Is the gap closing? One line per wealth group, gap between higher and lower shaded."""
    g = group_averages(df)
    fig = go.Figure()

    # Shaded gap: invisible "Lower GDP" line, then "Higher GDP" filled down to it ("tonexty")
    fig.add_trace(go.Scatter(x=g.index, y=g["Lower GDP"], mode="lines", line=dict(width=0),
                             showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=g.index, y=g["Higher GDP"], mode="lines", line=dict(width=0),
                             fill="tonexty", fillcolor="rgba(37,125,224,0.12)",   # ✏️ EDIT: shading colour
                             name="Gap (higher − lower)", hoverinfo="skip"))

    # One line per wealth group
    for grp in GROUPS:
        fig.add_trace(go.Scatter(x=g.index, y=g[grp], mode="lines+markers", name=grp,
                                 line=dict(color=COLOURS[grp], width=3),          # ✏️ EDIT: line width
                                 hovertemplate=grp + "<br>%{x}: %{y:.1f}%<extra></extra>"))

    # Label the gap at the first and last year
    for year in [g.index.min(), g.index.max()]:
        fig.add_annotation(x=year, y=g.loc[year, "Higher GDP"], text=f"gap {g.loc[year, 'gap']} pp",
                           showarrow=False, yshift=18)

    fig.update_layout(
        title="RQ2 · Is the gap closing? Average renewable share by wealth group",   # ✏️ EDIT: title
        xaxis_title="Year", yaxis_title="Average renewable share (%)",
        template="plotly_white", height=450, legend=dict(orientation="h", y=-0.2))
    return fig


def speed_scatter(df: pd.DataFrame, start: int, end: int) -> go.Figure:
    """CHART 2 — Did richer countries move faster? x = GDP at start, y = change, one dot per country."""
    t = change_per_country(df, start, end)
    fig = go.Figure()

    # One colour per wealth group
    for grp in GROUPS:
        s = t[t["wealth_group"] == grp]
        fig.add_trace(go.Scatter(x=s["gdp_start"], y=s["change_pp"], mode="markers", name=grp,
                                 text=s.index,                                      # country names for hover
                                 marker=dict(size=11, color=COLOURS[grp]),           # ✏️ EDIT: dot size
                                 hovertemplate="<b>%{text}</b><br>GDP: %{x:,.0f} PPS"
                                               "<br>Change: %{y:+.1f} pp<extra></extra>"))

    # Trend line + correlation (r > 0 means richer countries moved faster)
    r = t["gdp_start"].corr(t["change_pp"])
    slope, intercept = np.polyfit(t["gdp_start"], t["change_pp"], 1)
    xs = np.linspace(t["gdp_start"].min(), t["gdp_start"].max(), 50)
    fig.add_trace(go.Scatter(x=xs, y=slope * xs + intercept, mode="lines", hoverinfo="skip",
                             line=dict(color="grey", dash="dash"), name=f"Trend (r = {r:.2f})"))

    fig.update_layout(
        title=f"RQ2 · Did richer countries move faster? Change {start} → {end}",       # ✏️ EDIT: title
        xaxis_title=f"GDP per capita in {start} (PPS)", yaxis_title="Change in renewable share (pp)",
        template="plotly_white", height=450, legend=dict(orientation="h", y=-0.2))
    return fig
