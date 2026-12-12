"""
RQ3: Which renewable sources drive each country's energy transition, and does this differ by wealth?

Two charts:
  1. sector_bars → renewable share in electricity, heating & cooling, transport per wealth group (our sketch)
  2. source_mix  → % of installed renewable capacity by source (hydro, wind, solar...) per wealth group or country

Look for "✏️ EDIT" comments: those are the lines you are most likely to change.
"""

import pandas as pd
import plotly.graph_objects as go

from dashboard.rq1 import DATA_DIR, load_rq1_data, HYDRO_COUNTRIES   # reuse RQ1's GDP table

# =============================================================================
# SETTINGS
# =============================================================================

# ✏️ EDIT: default year (capacity data ends in 2024)
YEAR = 2024

# Wealth groups (highest first, as in our sketch) and their order on the x-axis
GROUPS = ["Higher GDP", "Middle GDP", "Lower GDP"]

# ✏️ EDIT: sectors (names as in the data file → short label on the chart) and their colours
SECTORS = {"Renewable energy - heating and cooling": "Heating & cooling",
           "Renewable energy - electricity": "Electricity",
           "Renewable energy - transport": "Transport"}
SECTOR_COLOURS = {"Heating & cooling": "#257de0", "Electricity": "#ec4647", "Transport": "#00b894"}

# ✏️ EDIT: colours of the renewable sources (Geothermal + Ocean energy are tiny → merged into "Other")
SOURCE_COLOURS = {"Hydropower": "#257de0", "Wind": "#00b894", "Solar": "#f2a600",
                  "Bioenergy": "#008a17", "Other": "#9c9c9c"}


# =============================================================================
# 1. DATA
# =============================================================================

def wealth_groups(year: int, exclude_hydro: bool = False) -> pd.Series:
    """country → wealth group, using GDP per capita in that year, split into 3 equal-sized groups."""
    gdp = load_rq1_data()                                   # same 34 countries as RQ1/RQ2
    gdp = gdp[gdp["year"] == year].set_index("country")["gdp_pps"]
    if exclude_hydro:
        gdp = gdp.drop(HYDRO_COUNTRIES, errors="ignore")
    labels = GROUPS[::-1]                                   # qcut needs lowest → highest
    return pd.qcut(gdp, 3, labels=labels).astype("object")


def load_sectors(year: int, exclude_hydro: bool = False) -> pd.DataFrame:
    """Renewable share (%) per country per sector, for one year, with wealth group."""
    df = pd.read_csv(DATA_DIR / "renewable_energy_share.csv")
    df = df[(df["year"] == year) & (df["nrg_bal"].isin(SECTORS))].copy()
    df["sector"] = df["nrg_bal"].map(SECTORS)              # long name → short label
    df["wealth_group"] = df["country"].map(wealth_groups(year, exclude_hydro))
    return df.dropna(subset=["wealth_group"])               # keep only countries with a wealth group


def load_sources(year: int, exclude_hydro: bool = False) -> pd.DataFrame:
    """% of installed renewable capacity by source, one row per country, with wealth group and GDP."""
    df = pd.read_csv(DATA_DIR / "renewable_capacity_mw.csv")
    df = df[df["year"] == year].copy()
    df["source"] = df["source"].replace({"Geothermal": "Other", "Ocean energy": "Other"})

    # rows = countries, columns = sources, values = MW
    mw = df.pivot_table(index="country", columns="source", values="mw", aggfunc="sum")
    share = mw.div(mw.sum(axis=1), axis=0) * 100           # MW → % of the country's total capacity

    groups = wealth_groups(year, exclude_hydro)
    share = share.loc[share.index.intersection(groups.index)]
    share["wealth_group"] = groups
    gdp = load_rq1_data()
    share["gdp_pps"] = gdp[gdp["year"] == year].set_index("country")["gdp_pps"]
    return share


# =============================================================================
# 2. CHARTS
# =============================================================================

def sector_bars(df: pd.DataFrame, year: int) -> go.Figure:
    """CHART 1 (our sketch) — grouped bars: average renewable share per sector, per wealth group."""
    avg = df.groupby(["wealth_group", "sector"])["value"].mean().unstack().reindex(GROUPS)
    fig = go.Figure()
    for sector, colour in SECTOR_COLOURS.items():           # one set of bars per sector
        fig.add_trace(go.Bar(x=avg.index, y=avg[sector], name=sector, marker_color=colour,
                             text=avg[sector].round(1), textposition="outside",      # value on top of each bar
                             hovertemplate=sector + "<br>%{x}: %{y:.1f}%<extra></extra>"))
    fig.update_layout(
        title=f"RQ3 · Renewable share by sector and wealth group, {year}",           # ✏️ EDIT: title
        xaxis_title="Wealth group (GDP per capita)", yaxis_title="Average renewable share (%)",
        barmode="group",                                     # ✏️ EDIT: "group" = side by side, "stack" = on top
        template="plotly_white", height=450, legend=dict(orientation="h", y=-0.2))
    return fig


def source_mix(df: pd.DataFrame, year: int, by: str = "group") -> go.Figure:
    """CHART 2 — 100% stacked bars: which sources make up the renewable capacity?
    by="group"   → one bar per wealth group (average of its countries)
    by="country" → one bar per country, sorted by GDP (richest at the top)"""
    if by == "group":
        data = df.groupby("wealth_group")[list(SOURCE_COLOURS)].mean().reindex(GROUPS[::-1])  # Higher GDP on top
        height = 380
    else:
        data = df.sort_values("gdp_pps")[list(SOURCE_COLOURS)]
        height = 25 * len(data) + 150

    fig = go.Figure()
    for source, colour in SOURCE_COLOURS.items():            # one layer per source
        fig.add_trace(go.Bar(y=data.index, x=data[source], name=source, orientation="h",
                             marker=dict(color=colour, line=dict(color="white", width=1)),  # thin white gaps
                             hovertemplate="%{y}<br>" + source + ": %{x:.1f}%<extra></extra>"))
    fig.update_layout(
        title=f"RQ3 · Installed renewable capacity by source, {year} (% of total)",  # ✏️ EDIT: title
        xaxis_title="Share of renewable capacity (%)", xaxis_range=[0, 100],
        barmode="stack", template="plotly_white", height=height,
        legend=dict(orientation="h", y=1.02, yanchor="bottom", traceorder="normal"))
    return fig
