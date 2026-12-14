"""
RQ3: Which renewable sources drive each country's energy transition, and does this differ by wealth?

Two charts:
  1. sector_bars → renewable share in electricity, heating & cooling, transport per wealth group (our sketch)
  2. source_mix  → % of installed renewable capacity by source (hydro, wind, solar...) per wealth group or country

Look for "✏️ EDIT" comments: those are the lines you are most likely to change.
"""

import pandas as pd
import plotly.graph_objects as go

from dashboard.config.dashboard_theme import BLUE, CYAN, GREEN, MUTED, PAPER, PURPLE
from dashboard.config.data_utils import DATA_DIR
from dashboard.Questions.rq1 import load_rq1_data   # reuse RQ1's GDP table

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
SECTOR_COLOURS = {"Heating & cooling": BLUE, "Electricity": PURPLE, "Transport": GREEN}

# ✏️ EDIT: colours of the renewable sources (Geothermal + Ocean energy are tiny → merged into "Other")
SOURCE_COLOURS = {"Hydropower": BLUE, "Wind": GREEN, "Solar": PURPLE, "Bioenergy": CYAN, "Other": MUTED}


# =============================================================================
# 1. DATA
# =============================================================================

def wealth_groups(year: int) -> pd.Series:
    """Return GDP terciles by country for the selected year."""
    gdp = load_rq1_data()                                   # same 34 countries as RQ1/RQ2
    gdp = gdp[gdp["year"] == year].set_index("country")["gdp_pps"]
    labels = GROUPS[::-1]                                   # qcut needs lowest → highest
    return pd.qcut(gdp, 3, labels=labels).astype("object")


def load_sectors(year: int) -> pd.DataFrame:
    """Load each country's renewable share by sector and attach same-year GDP terciles."""
    df = pd.read_csv(DATA_DIR / "renewable_energy_share.csv")
    df = df[(df["year"] == year) & (df["nrg_bal"].isin(SECTORS))].copy()
    df["sector"] = df["nrg_bal"].map(SECTORS)              # long name → short label
    df["wealth_group"] = df["country"].map(wealth_groups(year))
    return df.dropna(subset=["wealth_group"])               # keep only countries with a wealth group


def load_sources(year: int) -> pd.DataFrame:
    """Compute the share of installed renewable capacity by source for each country.

    Each country's denominator is its total installed renewable capacity in
    MW. The output also includes same-year GDP tercile and GDP per capita.
    """
    df = pd.read_csv(DATA_DIR / "renewable_capacity_mw.csv")
    df = df[df["year"] == year].copy()
    df["source"] = df["source"].replace({"Geothermal": "Other", "Ocean energy": "Other"})

    # rows = countries, columns = sources, values = MW
    mw = df.pivot_table(index="country", columns="source", values="mw", aggfunc="sum")
    share = mw.div(mw.sum(axis=1), axis=0) * 100           # MW → % of the country's total capacity

    groups = wealth_groups(year)
    share = share.loc[share.index.intersection(groups.index)]
    share["wealth_group"] = groups
    gdp = load_rq1_data()
    share["gdp_pps"] = gdp[gdp["year"] == year].set_index("country")["gdp_pps"]
    return share


# =============================================================================
# 2. CHARTS
# =============================================================================

def sector_bars(df: pd.DataFrame, year: int, country: str | None = None) -> go.Figure:
    """Compare country-average renewable shares by sector and wealth group.

    Append the highlighted country's own sector values when they exist.
    """
    avg = df.groupby(["wealth_group", "sector"])["value"].mean().unstack().reindex(index=GROUPS, columns=SECTOR_COLOURS)
    if country in df["country"].values:
        avg.loc[country] = df[df["country"] == country].groupby("sector")["value"].mean()
    fig = go.Figure()
    for sector, colour in SECTOR_COLOURS.items():           # one set of bars per sector
        fig.add_trace(go.Bar(x=avg.index, y=avg[sector], name=sector, marker_color=colour,
                             ids=[country if name == country else "" for name in avg.index] if country in avg.index else None,
                             text=avg[sector].round(1), textposition="outside",      # value on top of each bar
                             hovertemplate=sector + "<br>%{x}: %{y:.1f}%<extra></extra>"))
    fig.update_layout(
        title="Renewable energy use by sector and GDP group",           # ✏️ EDIT: title
        xaxis_title="Wealth group (GDP per capita)", yaxis_title="Average renewable share (%)",
        barmode="group",                                     # ✏️ EDIT: "group" = side by side, "stack" = on top
        template="plotly_white", height=450, legend=dict(orientation="h", y=-0.2))
    return fig


def wind_solar_correlation(df: pd.DataFrame) -> tuple[float | None, int]:
    """Compare GDP with the combined wind and solar share across countries."""
    paired = df[["gdp_pps"]].assign(wind_solar=df["Wind"] + df["Solar"]).dropna()
    correlation = paired["gdp_pps"].corr(paired["wind_solar"]) if paired.nunique().gt(1).all() else None
    return correlation, len(paired)


def source_mix(df: pd.DataFrame, year: int, by: str = "group", country: str | None = None) -> go.Figure:
    """Draw stacked renewable capacity shares by wealth group or country.

    Group bars average country-level shares. Country bars are sorted by GDP.
    In group mode, a highlighted country can appear as a separate bar.
    """
    if by == "group":
        data = df.groupby("wealth_group")[list(SOURCE_COLOURS)].mean().reindex(GROUPS[::-1])  # Higher GDP on top
        if country in df.index:
            data.loc[country] = df.loc[country, list(SOURCE_COLOURS)]
        height = 380
    else:
        data = df.sort_values("gdp_pps")[list(SOURCE_COLOURS)]
        height = 25 * len(data) + 150

    ids = list(data.index) if by == "country" else (
        [country if name == country else "" for name in data.index] if country in data.index else None
    )
    fig = go.Figure()
    for source, colour in SOURCE_COLOURS.items():            # one layer per source
        fig.add_trace(go.Bar(y=data.index, x=data[source], ids=ids, name=source, orientation="h",
                             marker=dict(color=colour, line=dict(color=PAPER, width=1)),  # thin white gaps
                             hovertemplate="%{y}<br>" + source + ": %{x:.1f}%<extra></extra>"))
    title = {"text": "Installed renewable power capacity by technology"}
    r, n = wind_solar_correlation(df)
    if r is not None:
        title["subtitle"] = {
            "text": f"{year} · GDP vs. wind + solar share · Pearson’s r = {r:.2f} ({n} countries)"
        }
    fig.update_layout(
        title=title,
        margin=dict(t=115 if "subtitle" in title else 100),
        xaxis_title="Share of renewable capacity (%)", xaxis_range=[0, 100],
        barmode="stack", template="plotly_white", height=height,
        legend=dict(orientation="h", y=1.02, yanchor="bottom", traceorder="normal"))
    return fig
