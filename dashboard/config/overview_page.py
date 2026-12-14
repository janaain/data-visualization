"""Draw three European maps for a shared reference year.

Each map keeps its own units and data coverage. The quality-of-life map
uses the same combined score as the RQ4–RQ5 page, with its default inputs.
"""

import pandas as pd
import plotly.express as px
import streamlit as st

from dashboard.config.country_highlight import country_chart
from dashboard.config.dashboard_theme import BLUE, GREEN, PAPER, PURPLE
from dashboard.config.data_utils import DATA_DIR, ISO_CODES, load_renewable_shares
from dashboard.config.europe_map import load_boundaries, set_europe_view
from dashboard.Questions.RQ_4_5 import load as load_quality_of_life
from dashboard.Questions.rq5_data_utils import COMBINED, HLY_MEASURES, RENEWABLE_MEASURES

TITLE = "Wealth, Green Energy & Quality of Life in Europe"
MAP_SCALE = ["#EDF1FC", PURPLE, BLUE, GREEN]


@st.cache_data
def load_gdp():
    """Cache cleaned GDP per capita in PPS and give the value column a descriptive name."""
    return pd.read_csv(DATA_DIR / "gdp_per_capita_pps.csv").rename(columns={"value": "gdp_pps"})


def show_page(*, year_range, countries):
    """Render GDP, renewable share, and combined-score maps for a shared year.

    Use the latest year available within the supplied interval and filter
    each map independently to include only countries with that observation.
    """
    st.title(TITLE)
    quality = load_quality_of_life(RENEWABLE_MEASURES[0], HLY_MEASURES["At birth"], "Both")
    
    metrics = [
        (load_gdp(), "gdp_pps", "GDP per capita", "PPS", ",.0f", None),
        (load_renewable_shares(), "renewable_share", "Renewable energy share", "%", ".1f", (0, 85)),
        (quality, COMBINED, "Quality of life · combined score", "Score (0-100)", ".1f", (30, 80)),
    ]

    # Choose one year across all three maps, even when some indicators lack observations.
    years = set().union(*(set(data["year"]) for data, *_ in metrics))
    start, end = year_range
    year = max((y for y in years if start <= y <= end), default=end)

    boundaries = load_boundaries()

    for panel, (data, metric, title, unit, number_format, color_range) in zip(st.columns(3), metrics):
        values = data.loc[
            data["year"].eq(year) & data["country"].isin(countries),
            ["country", metric],
        ].copy()

        # Match each data row to its country polygon using ISO identifiers.
        values["iso3"] = values["country"].map(ISO_CODES)
        values = values.dropna(subset=[metric, "iso3"])
        figure = px.choropleth(
            values, locations="iso3", geojson=boundaries, scope="europe",
            color=metric, hover_name="country", custom_data=[metric],
            color_continuous_scale=MAP_SCALE, range_color=color_range,
            title=title,
        )

        for trace in figure.data:
            trace.ids = trace.hovertext
            trace.hovertemplate = f"<b>%{{hovertext}}</b><br>%{{customdata[0]:{number_format}}} {unit}<extra></extra>"
        set_europe_view(figure)

        figure.update_layout(
            height=415, margin=dict(l=0, r=0, t=55, b=55),
            coloraxis_colorbar=dict(title=dict(text=unit, side="bottom"), orientation="h",
                                    thickness=10, len=0.8, x=0.5, xanchor="center", y=-0.08),
        )

        if values.empty:
            figure.add_annotation(
                text="No data for this selection", x=0.5, y=0.5, xref="paper", yref="paper",
                showarrow=False, bgcolor=PAPER,
            )

        country_chart(panel, figure, f"overview-{metric}" if metric != COMBINED else "overview-quality")
