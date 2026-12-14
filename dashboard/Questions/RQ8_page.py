"""Render the European country cluster map, profiles, and PCA scatter.

The three views use the same fitted country assignments. Their map colors,
heatmap columns, and PCA point colors all refer to those assignments.
"""
if not __package__:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from dashboard.config.country_highlight import COUNTRY_COLOR, country_chart, selected_country
from dashboard.config.dashboard_theme import BLUE, GREEN, INK, PAPER, PURPLE
from dashboard.config.data_utils import (
    ISO_CODES,
    RQ8_ENERGY_FEATURES,
    InsufficientClusterData,
    build_rq8_clusters,
    load_rq8_annual,
)
from dashboard.config.europe_map import load_boundaries, set_europe_view

BASELINE_YEAR = 2016
DEFAULT_YEAR = 2024
SOCIAL_FEATURES = ("poverty", "satisfaction", "warmth")
CLUSTER_COLORS = {"Cluster 1": BLUE, "Cluster 2": PURPLE, "Cluster 3": GREEN}
FEATURE_LABELS = {
    "gdp": "GDP per capita (PPS)",
    "renewable": "Renewable share (%)",
    "speed": "Renewable growth (pp/year)",
    "poverty": "At risk of poverty or social exclusion (%)",
    "satisfaction": "Life satisfaction (0–10)",
    "warmth": "Unable to keep home warm (%)",
    "electricity_price": "Household electricity price (€/kWh)",
    "renewable_capacity": "Installed renewable capacity (MW)",
}



cached_annual = st.cache_data(load_rq8_annual)


def show_page(*, year_range=None, countries=None) -> None:
    """Fit and render clusters for the chosen country set and reference year.

    The map displays geographic membership. The heatmap compares cluster
    means in standardized units and exposes raw means on hover. The scatter
    shows the two principal components used to assign countries to groups.
    """
    annual = cached_annual()
    if countries is not None:
        annual = annual[annual["country"].isin(countries)]
    # Limit reference years to those with the required economic and energy observations.
    available_years = annual.loc[
        annual["year"].gt(BASELINE_YEAR)
        & annual[["gdp", "renewable", *RQ8_ENERGY_FEATURES]].notna().all(axis=1),
        "year",
    ]
    years = sorted(available_years.unique(), reverse=True)
    if not years or BASELINE_YEAR not in annual.loc[annual["renewable"].notna(), "year"].values:
        st.info("The data does not include the baseline and reference years needed for clustering.")
        return

    if year_range is None:
        year = st.sidebar.selectbox("Reference year", years, index=years.index(DEFAULT_YEAR) if DEFAULT_YEAR in years else 0)
    else:
        year = next((y for y in years if year_range[0] <= y <= year_range[1]), None)
        if year is None:
            st.info("No clustering reference year has both electricity price and renewable capacity data within the selected years.")
            return
    try:
        plot_data, profiles, raw_means, variance = build_rq8_clusters(
            annual, year, BASELINE_YEAR, SOCIAL_FEATURES, len(CLUSTER_COLORS)
        )
    except InsufficientClusterData as error:
        st.info(str(error))
        return
    plot_data["iso3"] = plot_data["country"].map(ISO_CODES)

    shared = {
        "color": "cluster",
        "color_discrete_map": CLUSTER_COLORS,
        "category_orders": {"cluster": list(CLUSTER_COLORS)},
        "hover_name": "country",
    }

    # Geographic polygons and PCA points share the same country IDs and cluster colors.
    map_data = plot_data.dropna(subset=["iso3"])
    map_fig = px.choropleth(
        map_data,
        locations="iso3",
        geojson=load_boundaries(),
        scope="europe",
        hover_data={"iso3": False, "Imputed indicators": True},
        **shared,
    )
    set_europe_view(map_fig)
    map_fig.update_layout(title="European country clusters", legend_title_text="Cluster",
                          height=510, margin=dict(l=0, r=0, t=50, b=0))
    for trace in map_fig.data:
        trace.ids = trace.hovertext
    country_chart(st, map_fig, "rq8-map")
    # Build the cluster profile matrix from z-scores and attach raw means for hover labels.
    profiles = profiles.rename(index=FEATURE_LABELS)
    counts = plot_data["cluster"].value_counts()
    cluster_labels = [f"{cluster}<br>({counts[cluster]} countries)" for cluster in profiles.columns]
    color_limit = max(1.0, float(profiles.abs().max().max()))
    heatmap = go.Figure(go.Heatmap(
        x=cluster_labels,
        y=profiles.index,
        z=profiles.to_numpy(),
        customdata=raw_means.to_numpy(),
        zmin=-color_limit,
        zmax=color_limit,
        colorscale=[[0, PURPLE], [0.5, PAPER], [1, GREEN]],
        xgap=2,
        ygap=2,
        colorbar=dict(title="Z-score", thickness=12),
        hovertemplate="%{y}<br>Z-score: %{z:+.2f}<br>Cluster average: %{customdata:,.2f}<extra></extra>",
    ))
    for label, scores_by_feature in zip(cluster_labels, profiles.to_numpy().T):
        for feature, score in zip(profiles.index, scores_by_feature):
            heatmap.add_annotation(
                x=label,
                y=feature,
                text=f"<b>{0.0 if abs(score) < 0.05 else score:+.1f}</b>",
                showarrow=False,
                font=dict(size=15, color=PAPER if abs(score) >= 0.72 * color_limit else INK),
            )
    heatmap.update_xaxes(side="bottom", tickangle=0)
    heatmap.update_yaxes(
        autorange="reversed",
        tickvals=profiles.index,
        ticktext=[label.replace(" or social", "<br>or social") for label in profiles.index],
    )
    heatmap.update_layout(title="Cluster profiles by z-score", height=440, margin=dict(l=0, r=0, t=50, b=0))
    country = selected_country()
    # Outline the profile column associated with the highlighted country.
    selected_cluster = plot_data.loc[plot_data["country"] == country, "cluster"]
    if not selected_cluster.empty:
        column = list(profiles.columns).index(selected_cluster.iloc[0])
        heatmap.add_shape(
            type="rect", x0=column - 0.5, x1=column + 0.5,
            y0=0, y1=1, yref="paper", line=dict(color=COUNTRY_COLOR, width=3),
        )
    country_chart(st, heatmap, "rq8-heatmap")

    # Display the same two principal components used to assign countries to clusters.
    scatter = px.scatter(
        plot_data,
        title="Country clusters on the first two principal components",
        x="PC1",
        y="PC2",
        labels={"PC1": f"PC1 ({variance[0]:.1%})", "PC2": f"PC2 ({variance[1]:.1%})", "cluster": "Cluster"},
        hover_data={"Imputed indicators": True},
        **shared,
    )
    scatter.update_traces(marker=dict(size=10))
    for trace in scatter.data:
        trace.ids = trace.hovertext
    country_chart(st, scatter, "rq8-pca")

if __name__ == "__main__":
    st.set_page_config(page_title="European country clusters", layout="wide")
    show_page()
