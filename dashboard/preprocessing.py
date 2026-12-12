"""Prepare and standardize the country features used for dashboard clustering.

From the Project directory, use the existing cleaned-data loader:

    from dashboard.data import load_data
    from group.preprocessing import prepare_features

    data = load_data()
    features, scaled, imputed = prepare_features(
        data.annual, data.reference_year, data.gdp_baseline
    )

Pass impute=True to match the dashboard's missing-value treatment.
"""

import pandas as pd
from sklearn.preprocessing import StandardScaler

IMPUTABLE_FEATURES = ("poverty", "health", "satisfaction", "warmth")
FEATURE_COLUMNS = ("gdp", "renewable", "speed", *IMPUTABLE_FEATURES)


def build_features(
    annual: pd.DataFrame,
    reference_year: int,
    baseline_year: int,
    *,
    social_features: tuple[str, ...] = IMPUTABLE_FEATURES,
) -> pd.DataFrame:
    """Select reference-year indicators and calculate renewable change in pp/year."""
    if baseline_year >= reference_year:
        raise ValueError("The baseline year must precede the reference year.")

    panel = annual.set_index(["country", "year"], verify_integrity=True)

    reference = panel.xs(reference_year, level="year")[
        ["gdp", "renewable", *social_features]
    ].copy()

    baseline_renewable = panel.xs(baseline_year, level="year")["renewable"]

    reference["speed"] = (
        reference["renewable"] - baseline_renewable.reindex(reference.index)
    ) / (reference_year - baseline_year)

    return reference.loc[:, ["gdp", "renewable", "speed", *social_features]].sort_index()


def impute_missing_values(
    features: pd.DataFrame,
    annual: pd.DataFrame,
    reference_year: int,
    *,
    columns: tuple[str, ...] = IMPUTABLE_FEATURES,
) -> pd.DataFrame:
    """Fill missing values from the closest observed period, preferring earlier ties.

    The year column can also hold consecutive period numbers for nonannual data.
    """
    columns = list(columns)
    history = annual.loc[annual.year.ne(reference_year), ["country", "year", *columns]].copy()
    history["distance"] = (history.year - reference_year).abs()
    nearest = history.sort_values(["distance", "year"]).groupby("country")[columns].first()
    result = features.copy()
    result[columns] = result[columns].fillna(nearest)

    return result


def scale_features(features: pd.DataFrame) -> pd.DataFrame:
    """Fit z-score scaling to complete rows and preserve their labels."""

    if features.empty:
        return features.astype(float)
    
    scaled = StandardScaler().fit_transform(features)

    return pd.DataFrame(scaled, index=features.index, columns=features.columns)


def prepare_features(
    annual: pd.DataFrame,
    reference_year: int,
    baseline_year: int,
    *,
    impute: bool = True,
    social_features: tuple[str, ...] = IMPUTABLE_FEATURES,
    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return complete features, scaled features, and a boolean imputation mask.

    Rows with any remaining missing feature are excluded from all three outputs.
    """

    original = build_features(annual, reference_year, baseline_year, social_features=social_features)
    features = original
    if impute:
        features = impute_missing_values(original, annual, reference_year, columns=social_features)
    complete = features.dropna()
    imputed = original.loc[complete.index].isna() & complete.notna()

    return complete, scale_features(complete), imputed
