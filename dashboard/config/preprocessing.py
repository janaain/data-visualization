"""Prepare and standardize the country features used for dashboard clustering.

The dashboard passes cleaned annual observations from
`dashboard.config.data_utils.load_rq8_annual` into `prepare_features`.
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
    observed_features: tuple[str, ...] = (),
) -> pd.DataFrame:
    """Select reference-year features and derive annual renewable growth.

    Growth is the change in overall renewable share in percentage points
    divided by elapsed years. Countries need both endpoint shares.
    """
    if baseline_year >= reference_year:
        raise ValueError("The baseline year must precede the reference year.")

    panel = annual.set_index(["country", "year"], verify_integrity=True)

    reference = panel.xs(reference_year, level="year")[
        ["gdp", "renewable", *social_features, *observed_features]
    ].copy()

    baseline_renewable = panel.xs(baseline_year, level="year")["renewable"]

    reference["speed"] = (
        reference["renewable"] - baseline_renewable.reindex(reference.index)
    ) / (reference_year - baseline_year)

    return reference.loc[:, ["gdp", "renewable", "speed", *social_features, *observed_features]].sort_index()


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

    # After sorting, each indicator takes its nearest nonmissing observation independently.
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
    observed_features: tuple[str, ...] = (),
    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return complete raw features, standardized features, and an imputation mask.

    Fill missing social indicators from the nearest observed period when
    imputation is enabled. Features listed as observed must have data in
    the reference year. Drop countries with remaining missing values.
    """

    original = build_features(
        annual, reference_year, baseline_year,
        social_features=social_features, observed_features=observed_features,
    )

    features = original

    if impute:
        features = impute_missing_values(original, annual, reference_year, columns=social_features)
        
    # Keep the feature values, scaling inputs, and imputation flags aligned on the same countries.
    complete = features.dropna()
    imputed = original.loc[complete.index].isna() & complete.notna()

    return complete, scale_features(complete), imputed
