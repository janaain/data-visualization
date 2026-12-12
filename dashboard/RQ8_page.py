import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from data_utils import InsufficientClusterData, build_rq8_clusters, load_rq8_annual

BASELINE_YEAR = 2016
DEFAULT_YEAR = 2024
SOCIAL_FEATURES = ("poverty", "satisfaction", "warmth")
CLUSTER_COLORS = {"Cluster 1": "#2675b8", "Cluster 2": "#bf405b", "Cluster 3": "#258459"}
FEATURE_LABELS = {
    "gdp": "GDP per capita (PPS)",
    "renewable": "Renewable share (%)",
    "speed": "Renewable growth (pp/year)",
    "poverty": "At risk of poverty or social exclusion (%)",
    "satisfaction": "Life satisfaction (0–10)",
    "warmth": "Unable to keep home warm (%)",
}
ISO_CODES = {
    "Albania": "ALB", "Austria": "AUT", "Belgium": "BEL", "Bosnia and Herzegovina": "BIH",
    "Bulgaria": "BGR", "Croatia": "HRV", "Cyprus": "CYP", "Czechia": "CZE",
    "Denmark": "DNK", "Estonia": "EST", "Finland": "FIN", "France": "FRA",
    "Germany": "DEU", "Greece": "GRC", "Hungary": "HUN", "Iceland": "ISL",
    "Ireland": "IRL", "Italy": "ITA", "Latvia": "LVA", "Lithuania": "LTU",
    "Luxembourg": "LUX", "Malta": "MLT", "Montenegro": "MNE", "Netherlands": "NLD",
    "North Macedonia": "MKD", "Norway": "NOR", "Poland": "POL", "Portugal": "PRT",
    "Romania": "ROU", "Serbia": "SRB", "Slovakia": "SVK", "Slovenia": "SVN",
    "Spain": "ESP", "Sweden": "SWE", "Türkiye": "TUR",
}


cached_annual = st.cache_data(load_rq8_annual)


def main() -> None:
    st.set_page_config(page_title="European country clusters", layout="wide")
    st.title("Can European countries be grouped by wealth, energy transition and quality of life?")

    annual = cached_annual()
    available_years = annual.loc[
        annual["year"].gt(BASELINE_YEAR) & annual[["gdp", "renewable"]].notna().all(axis=1),
        "year",
    ]
    years = sorted(available_years.unique(), reverse=True)
    if not years or BASELINE_YEAR not in annual.loc[annual["renewable"].notna(), "year"].values:
        st.info("The data does not include the baseline and reference years needed for clustering.")
        return

    year = st.selectbox("Reference year", years, index=years.index(DEFAULT_YEAR) if DEFAULT_YEAR in years else 0)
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

    st.subheader("Cluster map")
    map_data = plot_data.dropna(subset=["iso3"])
    map_fig = px.choropleth(
        map_data,
        locations="iso3",
        locationmode="ISO-3",
        scope="europe",
        hover_data={"iso3": False, "Imputed indicators": True},
        **shared,
    )
    map_fig.update_geos(fitbounds="locations", showcountries=True, showcoastlines=True)
    map_fig.update_layout(legend_title_text="Cluster", height=510, margin=dict(l=0, r=0, t=0, b=0))
    st.plotly_chart(map_fig)
    if len(map_data) != len(plot_data):
        missing = plot_data.loc[plot_data["iso3"].isna(), "country"]
        st.caption("Countries without a map code appear in the scatter plot and profiles: " + ", ".join(missing))

    st.subheader("Countries in PCA space")
    scatter = px.scatter(
        plot_data,
        x="PC1",
        y="PC2",
        labels={"PC1": f"PC1 ({variance[0]:.1%})", "PC2": f"PC2 ({variance[1]:.1%})", "cluster": "Cluster"},
        hover_data={"Imputed indicators": True},
        **shared,
    )
    scatter.update_traces(marker=dict(size=10))
    st.plotly_chart(scatter)
    st.caption(
        f"The first two components explain {variance.sum():.1%} of the standardized variation. "
        "Three k-means clusters are fitted in this two-dimensional space for each selected year."
    )

    st.subheader("Cluster profiles by z-score")
    st.caption("Red = above average, blue = below average for countries included in the selected year.")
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
        colorscale=[[0, "#2166ac"], [0.5, "#f7f7f7"], [1, "#b2182b"]],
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
                font=dict(size=15, color="white" if abs(score) >= 0.72 * color_limit else "#202124"),
            )
    heatmap.update_xaxes(side="bottom", tickangle=0)
    heatmap.update_yaxes(
        autorange="reversed",
        tickvals=profiles.index,
        ticktext=[label.replace(" or social", "<br>or social") for label in profiles.index],
    )
    heatmap.update_layout(height=440, margin=dict(l=0, r=0, t=8, b=0))
    st.plotly_chart(heatmap)
    imputed_count = int(plot_data["Imputed indicators"].sum())
    st.caption(
        f"{len(plot_data)} countries included. {imputed_count} social indicator values "
        f"were filled from the nearest observed year for the same country. "
        f"Renewable growth is measured from {BASELINE_YEAR}. Cluster labels are specific to the selected year."
    )


if __name__ == "__main__":
    main()
