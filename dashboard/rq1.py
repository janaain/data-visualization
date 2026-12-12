"""
RQ1: Are wealthier countries more dependent on renewable energy?

"""

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go

# =============================================================================
# SETTINGS
# =============================================================================

# Folder with the cleaned CSV files (two levels up from this file → data/cleaned)
DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "cleaned"

# ✏️ EDIT: countries treated as "hydropower-rich" (named in our project plan).
#          Example: add "Iceland" →  ["Norway", "Austria", "Sweden", "Iceland"]
HYDRO_COUNTRIES = ["Norway", "Austria", "Sweden"]

# ✏️ EDIT: colours (hex codes). BLUE = other countries, ORANGE = hydro countries, GREY = trend line
BLUE, ORANGE, GREY = "#257de0", "#f47230", "#9c9c9c"


# =============================================================================
# 1. DATA
# =============================================================================

def load_rq1_data() -> pd.DataFrame:
    """Return one row per country-year with: country, year, gdp_pps, renewable_share, group."""

    # Read the two cleaned files
    gdp = pd.read_csv(DATA_DIR / "gdp_per_capita_pps.csv")
    ren = pd.read_csv(DATA_DIR / "renewable_energy_share.csv")

    # Keep only the OVERALL renewable share.
    # (Other options in this column: "Renewable energy - electricity",
    #  "Renewable energy - heating and cooling", "Renewable energy - transport" → used in RQ3)
    ren = ren[ren["nrg_bal"] == "Renewable energy - overall"]

    # Rename the "value" columns so we know which is which after joining
    gdp = gdp.rename(columns={"value": "gdp_pps"})[["country", "year", "gdp_pps"]]
    ren = ren.rename(columns={"value": "renewable_share"})[["country", "year", "renewable_share"]]

    # Inner join: keep only country-years that exist in BOTH tables
    df = gdp.merge(ren, on=["country", "year"], how="inner")

    # Label each country as hydropower-rich or not
    df["group"] = np.where(df["country"].isin(HYDRO_COUNTRIES), "Hydropower-rich", "Other countries")
    return df.sort_values(["year", "country"]).reset_index(drop=True)


def filter_hydro(df: pd.DataFrame, show_hydro: bool = True) -> pd.DataFrame:
    """Remove the hydropower-rich countries when show_hydro is False (used by the checkbox)."""
    return df if show_hydro else df[df["group"] == "Other countries"]


# =============================================================================
# 2. STATISTICS
# =============================================================================

def rq1_correlations(df: pd.DataFrame, year: int) -> dict:
    """Pearson and Spearman correlation between GDP and renewable share, for one year,
    with all countries and without the hydropower-rich ones.
      Pearson  = how well the dots follow a straight line
      Spearman = whether the RANKING matches (less affected by outliers like Luxembourg)"""
    d = df[df["year"] == year]
    no_hydro = d[d["group"] == "Other countries"]
    return {
        "n_countries": len(d),
        "pearson_all": d["gdp_pps"].corr(d["renewable_share"]),
        "spearman_all": d["gdp_pps"].corr(d["renewable_share"], method="spearman"),
        "pearson_no_hydro": no_hydro["gdp_pps"].corr(no_hydro["renewable_share"]),
        "spearman_no_hydro": no_hydro["gdp_pps"].corr(no_hydro["renewable_share"], method="spearman"),
    }


def _trend(x: pd.Series, y: pd.Series):
    """Straight trend line (least squares) → 50 x/y points to draw."""
    slope, intercept = np.polyfit(x, y, 1)
    xs = np.linspace(x.min(), x.max(), 50)
    return xs, slope * xs + intercept


# =============================================================================
# 3. MAIN CHART: SCATTER PLOT
# =============================================================================

def rq1_scatter(df: pd.DataFrame, year: int, log_x: bool = False, show_hydro: bool = True) -> go.Figure:
    """x = GDP per capita, y = renewable share, one dot per country.
    show_hydro=False removes Norway/Austria/Sweden and recalculates the trend line."""

    d = filter_hydro(df[df["year"] == year], show_hydro)
    fig = go.Figure()

    # --- 3a. Dots: one layer per group (so each group has its own colour/shape/legend entry)
    # ✏️ EDIT: colour, symbol ("circle", "diamond", "square", "triangle-up"...) or dot size
    for group, colour, symbol in [("Other countries", BLUE, "circle"),
                                  ("Hydropower-rich", ORANGE, "diamond")]:
        g = d[d["group"] == group]
        if g.empty:          # hydro group is empty when the checkbox is off
            continue
        fig.add_trace(go.Scatter(
            x=g["gdp_pps"], y=g["renewable_share"],
            # hydro countries get a text label, the others only show their name on hover
            mode="markers+text" if group == "Hydropower-rich" else "markers",
            name=group, text=g["country"], textposition="top center",
            marker=dict(size=11, color=colour, symbol=symbol, line=dict(width=1.5, color="white")),
            # ✏️ EDIT: what the hover box shows
            hovertemplate="<b>%{text}</b><br>GDP per capita: %{x:,.0f} PPS"
                          "<br>Renewable share: %{y:.1f}%<extra></extra>",
        ))

    # --- 3b. Trend lines + correlation in the legend
    if show_hydro:
        # Two lines: all countries (grey dashed) and without hydro (blue dotted)
        r_all = d["gdp_pps"].corr(d["renewable_share"])
        xs, ys = _trend(d["gdp_pps"], d["renewable_share"])
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", hoverinfo="skip",
                                 line=dict(color=GREY, dash="dash", width=2),
                                 name=f"Trend, all countries (r = {r_all:.2f})"))
        nh = d[d["group"] == "Other countries"]
        r_nh = nh["gdp_pps"].corr(nh["renewable_share"])
        xs, ys = _trend(nh["gdp_pps"], nh["renewable_share"])
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", hoverinfo="skip",
                                 line=dict(color=BLUE, dash="dot", width=2),
                                 name=f"Trend, without hydro (r = {r_nh:.2f})"))
    else:
        # Hydro removed → only one trend line
        r = d["gdp_pps"].corr(d["renewable_share"])
        xs, ys = _trend(d["gdp_pps"], d["renewable_share"])
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", hoverinfo="skip",
                                 line=dict(color=BLUE, dash="dot", width=2),
                                 name=f"Trend, without hydro (r = {r:.2f})"))

    # --- 3c. Titles, axes, legend
    hydro_note = "" if show_hydro else ", hydro countries excluded"
    fig.update_layout(
        # ✏️ EDIT: chart title and axis labels
        title=f"RQ1 · Wealth vs renewable energy share, {year} ({len(d)} countries{hydro_note})",
        xaxis_title="GDP per capita (PPS)" + (" — log scale" if log_x else ""),
        yaxis_title="Renewable share of gross final energy consumption (%)",
        # ✏️ EDIT: look of the chart ("plotly_white", "simple_white", "plotly_dark"), height in pixels
        template="plotly_white", height=560,
        legend=dict(orientation="h", y=-0.18),      # legend under the chart
    )
    if log_x:
        fig.update_xaxes(type="log")               # log scale spreads out the crowded middle
    return fig