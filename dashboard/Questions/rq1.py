"""Join cleaned GDP and renewable energy data for RQ1.

The scatter compares GDP per capita in purchasing power standards with the
overall renewable share. Its optional log axis changes the display scale.
The fitted trend and correlations use the original GDP values.
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from dashboard.config.dashboard_theme import BLUE, MUTED, PAPER
from dashboard.config.data_utils import DATA_DIR


# =============================================================================
# 1. DATA
# =============================================================================

def load_rq1_data() -> pd.DataFrame:
    """Return one row per country and year with both GDP in PPS and overall renewable share."""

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

    return df.sort_values(["year", "country"]).reset_index(drop=True)


# =============================================================================
# 2. STATISTICS
# =============================================================================

def rq1_correlations(df: pd.DataFrame, year: int) -> dict:
    """Pearson and Spearman correlation between GDP and renewable share for one year."""
    d = df[df["year"] == year]

    def correlation(method):
        """Compute one correlation or return NaN when fewer than two observations exist."""
        if len(d) < 2:
            return float("nan")
        return d["gdp_pps"].corr(d["renewable_share"], method=method)

    return {
        "n_countries": len(d),
        "pearson_all": correlation("pearson"),
        "spearman_all": correlation("spearman"),
    }


def _trend(x: pd.Series, y: pd.Series):
    """Return 50 points on the least-squares line across the observed GDP range."""
    slope, intercept = np.polyfit(x, y, 1)
    xs = np.linspace(x.min(), x.max(), 50)
    return xs, slope * xs + intercept


# =============================================================================
# 3. MAIN CHART: SCATTER PLOT
# =============================================================================

def rq1_scatter(df: pd.DataFrame, year: int, log_x: bool = False) -> go.Figure:
    """Compare GDP per capita with renewable share, one dot per country."""
    d = df[df["year"] == year]
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=d["gdp_pps"], y=d["renewable_share"],
        mode="markers", name="Countries", ids=d["country"], text=d["country"],
        marker=dict(size=11, color=BLUE, line=dict(width=1.5, color=PAPER)),
        hovertemplate="<b>%{text}</b><br>GDP per capita: %{x:,.0f} PPS"
                      "<br>Renewable share: %{y:.1f}%<extra></extra>",
    ))

    title = {"text": "GDP per capita vs. renewable energy share"}
    paired = d[["gdp_pps", "renewable_share"]].dropna()
    if len(paired) >= 2 and paired.nunique().gt(1).all():
        r = paired["gdp_pps"].corr(paired["renewable_share"])
        title["subtitle"] = {"text": f"{year} · Pearson’s r = {r:.2f} ({len(paired)} countries)"}
    if d["gdp_pps"].nunique() >= 2:
        xs, ys = _trend(d["gdp_pps"], d["renewable_share"])
        fig.add_trace(go.Scatter(
            x=xs, y=ys, mode="lines", hoverinfo="skip",
            line=dict(color=MUTED, dash="dash", width=2),
            name="Trend",
        ))

    fig.update_layout(
        # ✏️ EDIT: chart title and axis labels
        title=title,
        xaxis_title="GDP per capita (PPS)" + (" — log scale" if log_x else ""),
        yaxis_title="Renewable share of gross final energy consumption (%)",
        # ✏️ EDIT: look of the chart ("plotly_white", "simple_white", "plotly_dark"), height in pixels
        template="plotly_white", height=560,
        legend=dict(orientation="h", y=-0.18),      # legend under the chart
    )
    if log_x:
        fig.update_xaxes(type="log")               # log scale spreads out the crowded middle
    return fig
