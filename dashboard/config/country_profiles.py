"""Precompute country profiles from the cleaned datasets for deployment.

Run from the project root with `python -m dashboard.config.country_profiles`.
"""

import json

import pandas as pd

from dashboard.config.data_utils import DATA_DIR

BASELINE_YEAR = 2016
DEFAULT_YEAR = 2024
SOCIAL_FEATURES = ("poverty", "satisfaction", "warmth")
N_CLUSTERS = 3
PROFILES_PATH = DATA_DIR.parent / "country_profiles.json"


def precompute_profiles():
    from dashboard.config.data_utils import (
        RQ8_ENERGY_FEATURES,
        InsufficientClusterData,
        build_rq8_clusters,
        load_rq8_annual,
    )
    from dashboard.config.preprocessing import prepare_features

    annual = load_rq8_annual()
    results = {}

    for year in sorted(annual.loc[annual["year"] > BASELINE_YEAR, "year"].unique()):

        try:
            countries, _, _, variance = build_rq8_clusters(
                annual, year, BASELINE_YEAR, SOCIAL_FEATURES, N_CLUSTERS
            )
        except InsufficientClusterData:
            continue

        raw, standardized, _ = prepare_features(
            annual, year, BASELINE_YEAR,
            social_features=SOCIAL_FEATURES, observed_features=RQ8_ENERGY_FEATURES,
        )

        results[str(year)] = {
            "countries": countries.to_dict(orient="records"),
            "raw": raw.reset_index().to_dict(orient="records"),
            "standardized": standardized.reset_index().to_dict(orient="records"),
            "variance": variance.tolist(),
        }

    if not results:
        raise ValueError("No year has enough observations to build country profiles.")
    
    PROFILES_PATH.write_text(json.dumps(results, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")

    print(f"Saved country profiles for {', '.join(results)} in {PROFILES_PATH.name}.")


def load_country_profiles():
    with PROFILES_PATH.open(encoding="utf-8") as source:
        return json.load(source)


def select_country_profiles(result, countries):
    """Filter the displayed countries while keeping their fitted assignments."""
    points = pd.DataFrame(result["countries"])

    if countries is not None:
        points = points[points["country"].isin(countries)]

    assignments = points.set_index("country")["cluster"]
    raw = pd.DataFrame(result["raw"]).set_index("country").loc[assignments.index]
    standardized = pd.DataFrame(result["standardized"]).set_index("country").loc[assignments.index]
    
    return (
        points.copy(),
        standardized.groupby(assignments).mean().T,
        raw.groupby(assignments).mean().T,
        result["variance"],
    )


if __name__ == "__main__":
    precompute_profiles()
