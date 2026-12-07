"""RQ1: Are wealthier countries more dependent on renewable energy?

Used by both the notebook (analysis) and the Streamlit app (dashboard):

    from dashboard.rq1 import load_rq1_data, rq1_scatter, rq1_correlations
"""

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "cleaned"

# Countries with large natural hydropower resources (named in our project plan).
HYDRO_COUNTRIES = ["Norway", "Austria", "Sweden"]

BLUE, ORANGE, GREY = "#257de0", "#f47230", "#9c9c9c"


def load_rq1_data() -> pd.DataFrame:
    """One row per country-year: GDP per capita (PPS) + overall renewable share (%)."""
    gdp = pd.read_csv(DATA_DIR / "gdp_per_capita_pps.csv")
    ren = pd.read_csv(DATA_DIR / "renewable_energy_share.csv")

    # Keep only the overall renewable share (the other rows are sectors, used in RQ3)
    ren = ren[ren["nrg_bal"] == "Renewable energy - overall"]

    gdp = gdp.rename(columns={"value": "gdp_pps"})[["country", "year", "gdp_pps"]]
    ren = ren.rename(columns={"value": "renewable_share"})[["country", "year", "renewable_share"]]

    # Inner join: keep only country-years present in BOTH tables
    df = gdp.merge(ren, on=["country", "year"], how="inner")
    df["group"] = np.where(df["country"].isin(HYDRO_COUNTRIES), "Hydropower-rich", "Other countries")
    return df.sort_values(["year", "country"]).reset_index(drop=True)


def rq1_correlations(df: pd.DataFrame, year: int) -> dict:
    """Pearson and Spearman correlation, with and without the hydropower-rich countries."""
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
    slope, intercept = np.polyfit(x, y, 1)
    xs = np.linspace(x.min(), x.max(), 50)
    return xs, slope * xs + intercept


def rq1_scatter(df: pd.DataFrame, year: int, log_x: bool = False) -> go.Figure:
    """Scatter: GDP per capita (x) vs renewable share (y), hover for country name."""
    d = df[df["year"] == year]
    corr = rq1_correlations(df, year)
    fig = go.Figure()

    for group, colour, symbol in [("Other countries", BLUE, "circle"),
                                  ("Hydropower-rich", ORANGE, "diamond")]:
        g = d[d["group"] == group]
        fig.add_trace(go.Scatter(
            x=g["gdp_pps"], y=g["renewable_share"], mode="markers+text" if group == "Hydropower-rich" else "markers",
            name=group, text=g["country"], textposition="top center",
            marker=dict(size=11, color=colour, symbol=symbol, line=dict(width=1.5, color="white")),
            hovertemplate="<b>%{text}</b><br>GDP per capita: %{x:,.0f} PPS"
                          "<br>Renewable share: %{y:.1f}%<extra></extra>",
        ))

    xs, ys = _trend(d["gdp_pps"], d["renewable_share"])
    fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", line=dict(color=GREY, dash="dash", width=2),
                             name=f"Trend, all countries (r = {corr['pearson_all']:.2f})", hoverinfo="skip"))
    nh = d[d["group"] == "Other countries"]
    xs, ys = _trend(nh["gdp_pps"], nh["renewable_share"])
    fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", line=dict(color=BLUE, dash="dot", width=2),
                             name=f"Trend, without hydro (r = {corr['pearson_no_hydro']:.2f})", hoverinfo="skip"))

    fig.update_layout(
        title=f"RQ1 · Wealth vs renewable energy share, {year} ({corr['n_countries']} countries)",
        xaxis_title="GDP per capita (PPS)" + (" — log scale" if log_x else ""),
        yaxis_title="Renewable share of gross final energy consumption (%)",
        template="plotly_white", height=560, legend=dict(orientation="h", y=-0.18),
    )
    if log_x:
        fig.update_xaxes(type="log")
    return fig
