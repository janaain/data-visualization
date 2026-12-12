"""Load and join the cleaned electricity price and renewable share data for RQ6."""

from pathlib import Path

import pandas as pd


DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "cleaned"

PRICE_CURRENCIES = ("Euro", "National currency", "Purchasing Power Standard")
RENEWABLE_MEASURES = (
    "Renewable energy - overall",
    "Renewable energy - electricity",
    "Renewable energy - heating and cooling",
    "Renewable energy - transport",
)
RENEWABLE_GROUPS = ("High renewable adoption", "Low renewable adoption")
RENEWABLE_GROUP_COLORS = {
    RENEWABLE_GROUPS[0]: "#1f77b4",
    RENEWABLE_GROUPS[1]: "#ff7f0e",
}


def load_price_data() -> pd.DataFrame:
    """Load household electricity prices by country, currency, and semester."""
    return pd.read_csv(DATA_DIR / "household_electricity_prices.csv")


def load_renewable_data() -> pd.DataFrame:
    """Load annual renewable shares by country and measure."""
    return pd.read_csv(DATA_DIR / "renewable_energy_share.csv")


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
    """Return prices joined to annual renewable shares and fixed baseline groups.

    Groups use the selected baseline measure across all countries. Annual
    prices average the available semesters unless keep_semesters is enabled.
    """
    if split not in ("median", "quartile"):
        raise ValueError(f"Unknown renewable group split: {split}")

    renewable = load_renewable_data()
    shares = renewable.loc[
        renewable["nrg_bal"].eq(measure), ["country", "year", "value"]
    ].rename(columns={"value": "renewable_share"})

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
    data = data.join(groups.rename("group"), on="country").dropna(
        subset=["price", "renewable_share", "group"]
    )
    if countries is not None:
        data = data.loc[data["country"].isin(countries)]
    if complete_only:
        years_per_country = data.groupby("country")["year"].transform("nunique")
        data = data.loc[years_per_country.eq(end - start + 1)]

    return data.sort_values(price_keys).reset_index(drop=True)
