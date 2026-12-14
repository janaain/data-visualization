"""Linked country selection for the dashboard's native Plotly charts."""

from pathlib import Path

import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

from dashboard.config.dashboard_theme import GRID, HIGHLIGHT, INK, PALETTE, PAPER

# Use one highlight color and the same Plotly template across tabs.
COUNTRY_COLOR = HIGHLIGHT
CHART_TEMPLATE = go.layout.Template(pio.templates["plotly_white"])
CHART_TEMPLATE.layout.update(
    colorway=PALETTE,
    font_color=INK,
    paper_bgcolor=PAPER,
    plot_bgcolor=PAPER,
    xaxis=dict(gridcolor=GRID, zerolinecolor=GRID),
    yaxis=dict(gridcolor=GRID, zerolinecolor=GRID),
)
STATE_KEY = "highlighted_country"


def selected_country():
    """Return the highlighted country stored for the current Streamlit session."""
    return st.session_state.get(STATE_KEY)


def enable_country_highlight(countries):
    """Mount the browser event bridge and accept picks for known countries or a clear event."""
    bridge = st.components.v2.component(
        "country_highlight",
        js=Path(__file__).with_suffix(".js").read_text(encoding="utf-8"),
    )
    st.session_state.setdefault(STATE_KEY, None)
    result = bridge(key="country_highlight_bridge", height=0, on_pick_change=lambda: None)
    event = result.get("pick")

    if event is not None:
        country = event.get("country")

        if country is None or country in countries:
            st.session_state[STATE_KEY] = country


def country_chart(container, figure, key):
    """Apply the shared theme and render a Plotly figure with linked selection.

    Trace IDs identify countries on maps and scatters. Country lines use
    unique point IDs and a trace-level country name to link all observations.
    Dimming affects figures where the highlighted country has a mark.
    """
    figure.update_layout(template=CHART_TEMPLATE)
    config = {}

    # Point Plotly to local TopoJSON boundaries when Streamlit static serving is enabled.
    if figure.layout.geo.scope == "europe" and st.get_option("server.enableStaticServing"):
        base = st.get_option("server.baseUrlPath").strip("/")
        prefix = f"/{base}" if base else ""
        figure.update_geos(resolution=50)
        config["topojsonURL"] = f"{prefix}/app/static/"

    # Standalone question pages render without mounting the linked selection component.
    if STATE_KEY not in st.session_state:
        container.plotly_chart(figure, theme=None, width="stretch", config=config)
        return

    country = selected_country()

    if country:
        marks = []

        for trace in figure.data:

            if trace.ids is None:
                continue

            trace_country = trace.meta.get("country") if isinstance(trace.meta, dict) else None

            matches = [
                index for index, name in enumerate(trace.ids)
                if (trace_country or name) == country
            ]

            marks.append((trace, matches))

        if any(matches for _, matches in marks):

            for trace, matches in marks:
                trace.selectedpoints = matches
                trace.unselected.marker.opacity = 0.25

                if trace.type == "scatter" and "lines" in (trace.mode or ""):
                    trace.opacity = 1 if trace.selectedpoints else 0.25
                    
                if trace.type == "scatter":
                    trace.selected.marker.color = COUNTRY_COLOR

    # The stable wrapper key lets the JavaScript identify dashboard charts.
    with container.container(key=f"country-chart-{key}"):
        st.plotly_chart(figure, theme=None, width="stretch", key=f"plot-{key}", config=config)
