"""Shared map boundaries and viewport for the European dashboard maps."""

import json
from pathlib import Path

import streamlit as st

from dashboard.config.dashboard_theme import GRID, PAPER


@st.cache_data
def load_boundaries():
    """Cache the bundled country polygons used by the geographic charts."""
    path = Path(__file__).with_name("europe_boundaries.geojson")
    with path.open(encoding="utf-8") as file:
        return json.load(file)


def set_europe_view(figure):
    """Apply the common European map extent and pan mode while preserving the view on reruns."""
    figure.update_geos(
        fitbounds=False,
        projection=dict(type="natural earth", scale=1.0),
        center=dict(lon=11, lat=50),
        lonaxis_range=[-26, 48], lataxis_range=[27, 75],
        showland=True, landcolor=GRID, showcountries=True, countrycolor=PAPER,
        uirevision="europe-view",
    )
    figure.update_layout(dragmode="pan")
