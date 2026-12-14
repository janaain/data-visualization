"""Load cleaned data and build the datasets and models used by the dashboard."""

from pathlib import Path

import numpy as np
import pandas as pd

from dashboard.config.dashboard_theme import GREEN, PURPLE


DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "cleaned"

# Keep shared source values, group labels, and colors consistent across both electricity charts.
PRICE_CURRENCIES = ("Euro", "National currency", "Purchasing Power Standard")
RENEWABLE_MEASURES = (
    "Renewable energy - overall",
    "Renewable energy - electricity",
    "Renewable energy - heating and cooling",
    "Renewable energy - transport",
)

RENEWABLE_BASELINE_YEAR = 2021
RENEWABLE_GROUPS = ("High renewable adoption", "Low renewable adoption")
RENEWABLE_GROUP_COLORS = {
    RENEWABLE_GROUPS[0]: GREEN,
    RENEWABLE_GROUPS[1]: PURPLE,
}


ISO_CODES = {
    "Georgia": "GEO", "Kosovo*": "XKX", "Moldova": "MDA",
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

def load_price_data() -> pd.DataFrame:
    """Load household electricity prices by country, currency, and semester."""
    return pd.read_csv(DATA_DIR / "household_electricity_prices.csv")


def load_renewable_data() -> pd.DataFrame:
    """Load annual renewable shares by country and measure."""
    return pd.read_csv(DATA_DIR / "renewable_energy_share.csv")


def load_renewable_shares(measure: str = RENEWABLE_MEASURES[0]) -> pd.DataFrame:
    """Select annual country shares for one renewable energy measure."""
    renewable = load_renewable_data()

    return renewable.loc[
        renewable["nrg_bal"].eq(measure), ["country", "year", "value"]
    ].rename(columns={"value": "renewable_share"})


def renewable_adoption_groups(
    shares: pd.DataFrame, group_year: int, split: str = "median",
) -> pd.Series:
    """Assign renewable adoption groups using country shares in a baseline year.

    The median split assigns values at or above the median to the high group.
    The quartile split keeps the outer groups together without splitting ties.
    """
    if split not in ("median", "quartile"):
        raise ValueError(f"Unknown renewable group split: {split}")

    baseline = shares.loc[shares["year"].eq(group_year)].set_index("country")["renewable_share"]
    high_group, low_group = RENEWABLE_GROUPS

    if split == "median":
        groups = baseline.ge(baseline.median()).map({True: high_group, False: low_group})
    else:
        lower = baseline.quantile(0.25)
        upper = baseline.quantile(0.75)
        # Keep identical baseline values together and avoid overlapping groups.
        groups = pd.concat([
            baseline[baseline.le(lower) & baseline.lt(upper)].map(lambda _: low_group),
            baseline[baseline.ge(upper) & baseline.gt(lower)].map(lambda _: high_group),
        ])

    return groups.rename("group")


def build_rq6_dataset(
    start: int,
    end: int,
    currency: str,
    semester: int | None,
    measure: str,
    group_year: int,
    split: str,
    countries: list[str] | None = None,
    complete_only: bool = False,
    *,
    keep_semesters: bool = False,
) -> pd.DataFrame:
    """Join household prices, renewable shares, and fixed baseline adoption groups.

    Average available prices by country and year unless keep_semesters is true.
    An explicit semester limits the included price observations. The optional
    completeness check requires an observation in every selected year.
    """
    shares = load_renewable_shares(measure)
    groups = renewable_adoption_groups(shares, group_year, split)

    prices = load_price_data()
    price_mask = prices["currency"].eq(currency) & prices["year"].between(start, end)

    if semester is not None:
        price_mask &= prices["semester"].eq(semester)
    price_keys = ["country", "year"]

    if keep_semesters:
        price_keys.append("semester")

    prices = (
        prices.loc[price_mask]
        .groupby(price_keys, as_index=False)
        .agg(price=("value", "mean"))
    )

    data = prices.merge(
        shares, on=["country", "year"],
        validate="many_to_one" if keep_semesters else "one_to_one",
    )
    data = data.join(groups, on="country").dropna(
        subset=["price", "renewable_share", "group"]
    )

    if countries is not None:
        data = data.loc[data["country"].isin(countries)]

    if complete_only:
        years_per_country = data.groupby("country")["year"].transform("nunique")
        data = data.loc[years_per_country.eq(end - start + 1)]

    return data.sort_values(price_keys).reset_index(drop=True)


def load_price_changes() -> pd.DataFrame:
    """Join adjacent semester prices in euros and compute their percentage change.

    The change uses the earlier semester as its denominator. Attach the
    overall renewable share from the year of the later observation and assign
    the country's fixed baseline adoption group.
    """
    prices = load_price_data()

    prices = prices.loc[
        prices["currency"].eq("Euro"), ["country", "year", 
        "semester", "value"]
    ].copy()

    prices["period"] = 2 * prices["year"] + prices["semester"] - 1

    # Shift each observed price forward one period to align it with the next semester.
    previous = prices[["country", "period", "value"]].rename(
        columns={"value": "previous_price"}
    )

    previous["period"] += 1
    changes = prices.merge(previous, on=["country", "period"], validate="one_to_one")
    changes = changes.loc[changes["previous_price"].gt(0) & changes["value"].notna()].copy()

    changes["price_change_pct"] = (
        100 * (changes["value"] - changes["previous_price"]) / changes["previous_price"]
    )

    shares = load_renewable_shares()
    groups = renewable_adoption_groups(shares, RENEWABLE_BASELINE_YEAR)

    return changes.merge(
        shares.dropna(subset=["renewable_share"]),
        on=["country", "year"],
        validate="many_to_one",
    ).join(groups, on="country")


def _read_annual_indicator(filename: str, feature: str) -> pd.Series:
    """Read an indicator and return one mean value per country and year."""

    data = pd.read_csv(DATA_DIR / f"{filename}.csv")

    # For sex-disaggregated indicators, use the unweighted mean of the reported values.
    return data.groupby(["country", "year"])["value"].mean().rename(feature)


RQ8_ENERGY_FEATURES = ("electricity_price", "renewable_capacity")


def load_rq8_annual() -> pd.DataFrame:
    """Assemble annual country indicators for RQ8 with an outer join.

    Average available euro price semesters within each year and sum installed
    capacity across renewable technologies in MW. Preserve missing indicators
    for the downstream completeness and imputation checks.
    """
    renewable = load_renewable_shares().groupby(["country", "year"])["renewable_share"]
    # Reduce source observations to one value per country and year for the clustering panel.
    prices = load_price_data()

    semesters = prices.loc[prices["currency"].eq("Euro")].groupby(
        ["country", "year", "semester"]
    )["value"].mean()

    annual_price = semesters.groupby(["country", "year"]).mean().rename("electricity_price")
    capacity = pd.read_csv(DATA_DIR / "renewable_capacity_mw.csv")

    annual_capacity = capacity.groupby(["country", "year"])["mw"].sum(
        min_count=1
    ).rename("renewable_capacity")

    indicators = [
        _read_annual_indicator("gdp_per_capita_pps", "gdp"),
        renewable.mean().rename("renewable"),
        _read_annual_indicator("risk_of_poverty_or_social_exclusion", "poverty"),
        _read_annual_indicator("life_satisfaction", "satisfaction"),
        _read_annual_indicator("inability_to_keep_home_warm", "warmth"),
        annual_price,
        annual_capacity,
    ]

    return pd.concat(indicators, axis=1).reset_index()


class InsufficientClusterData(ValueError):
    """The selected year has too few distinct observations to fit the model."""


def build_rq8_clusters(
    annual: pd.DataFrame,
    year: int,
    baseline_year: int,
    social_features: tuple[str, ...],
    n_clusters: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, np.ndarray]:
    """Fit k-means on two principal components of standardized country indicators.

    Return country coordinates and assignments, standardized cluster profiles,
    raw cluster means, and the explained variance of the components.
    Countries missing a required observation after feature preparation are excluded.
    """
    from sklearn.cluster import KMeans
    from sklearn.decomposition import PCA

    from dashboard.config.preprocessing import prepare_features

    features, scaled, imputed = prepare_features(
        annual, year, baseline_year,
        social_features=social_features, observed_features=RQ8_ENERGY_FEATURES,
    )
    if len(scaled.drop_duplicates()) < n_clusters:
        raise InsufficientClusterData(
            f"This year has too few distinct country profiles for {n_clusters} clusters."
        )

    # Project standardized indicators before fitting the model in the displayed two-dimensional space.
    pca = PCA(n_components=2)
    scores = pca.fit_transform(scaled)
    countries = pd.DataFrame(scores, index=features.index, columns=["PC1", "PC2"])

    if len(countries.round(10).drop_duplicates()) < n_clusters:
        raise InsufficientClusterData(
            f"The two principal components contain too few distinct points for {n_clusters} clusters."
        )

    model = KMeans(n_clusters=n_clusters, n_init=10, random_state=42)
    countries["cluster"] = [f"Cluster {label + 1}" for label in model.fit_predict(scores)]
    countries["Imputed indicators"] = imputed.sum(axis=1)
    # Keep standardized means for colors and raw means for the heatmap tooltips.
    profiles = scaled.groupby(countries["cluster"]).mean().T
    raw_means = features.groupby(countries["cluster"]).mean().T
    
    return countries.reset_index(), profiles, raw_means, pca.explained_variance_ratio_
