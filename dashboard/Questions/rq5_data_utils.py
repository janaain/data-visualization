"""Build the datasets and statistics used by the quality-of-life analysis.

The main quality-of-life dataset normalizes social indicators and assigns
stable GDP groups before chart filters run. The annual electricity price
helpers also support notebook analysis; the dashboard's semester charts use
the shared loader in `dashboard.config.data_utils`.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from dashboard.config.dashboard_theme import GDP_COLORS, GREEN, PURPLE

from dashboard.config.data_utils import DATA_DIR

RENEWABLE_MEASURES = [
    "Renewable energy - overall",
    "Renewable energy - electricity",
    "Renewable energy - heating and cooling",
    "Renewable energy - transport",
]
HLY_MEASURES = {
    "At birth": "Healthy life years in absolute value at birth",
    "At age 50": "Healthy life years in absolute value at 50",
    "At age 65": "Healthy life years in absolute value at 65",
}

# Column names used everywhere else
POVERTY = "Poverty or social exclusion (reversed)"
HLY = "Healthy life years"
LIFE_SAT = "Life satisfaction"
COMBINED = "Combined score"
INDICATORS = [POVERTY, HLY, LIFE_SAT, COMBINED]

# GDP groups (terciles of countries by GDP per capita in PPS) and their colours
GDP_GROUPS = ["Lower GDP", "Middle GDP", "Higher GDP"]


# ---------------------------------------------------------------------------
# RQ6 constants
# ---------------------------------------------------------------------------
PRICE_FILE = "household_electricity_prices.csv"
PRICE_CURRENCIES = ["Euro", "National currency", "Purchasing Power Standard"]
RENEWABLE_GROUPS = ["Low renewable", "High renewable"]
RENEWABLE_GROUP_COLORS = {
    "Low renewable": PURPLE,
    "High renewable": GREEN,
}


# ===========================================================================
# RQ5
# ===========================================================================
def _by_sex(df: pd.DataFrame, sex: str) -> pd.DataFrame:
    """Average by country and year, filtering by sex when a single category is requested."""
    if sex != "Both":
        df = df[df["sex"] == sex]
    return df.groupby(["country", "year"], as_index=False)["value"].mean()


def _minmax_0_100(s: pd.Series) -> pd.Series:
    """Scale a series to 0–100 using its observed minimum and maximum."""
    return (s - s.min()) / (s.max() - s.min()) * 100


def build_dataset(
    renewable_measure: str = RENEWABLE_MEASURES[0],
    hly_measure: str = HLY_MEASURES["At birth"],
    sex: str = "Both",
    data_dir: Path = DATA_DIR,
) -> pd.DataFrame:
    """Join renewable share, social indicators, and optional GDP by country and year.

    Scale poverty risk, healthy life years, and life satisfaction across the
    joined observations. Reverse the poverty scale so higher scores mean
    lower poverty risk. The combined score equally weights all three.
    GDP terciles use each country's mean GDP across the joined years.
    """
    ren = pd.read_csv(data_dir / "renewable_energy_share.csv")
    ren = ren[ren["nrg_bal"] == renewable_measure]
    ren = ren[["country", "year", "value"]].rename(columns={"value": "renewable_share"})

    pov = _by_sex(pd.read_csv(data_dir / "risk_of_poverty_or_social_exclusion.csv"), sex)
    pov = pov.rename(columns={"value": "poverty_raw"})

    hly = pd.read_csv(data_dir / "healthy_life_years.csv")
    hly = hly[hly["hlth_hle"] == hly_measure]
    hly = _by_sex(hly, sex).rename(columns={"value": "hly_raw"})

    ls = _by_sex(pd.read_csv(data_dir / "life_satisfaction.csv"), sex)
    ls = ls.rename(columns={"value": "life_sat_raw"})

    gdp = pd.read_csv(data_dir / "gdp_per_capita_pps.csv")
    gdp = gdp[["country", "year", "value"]].rename(columns={"value": "gdp_pps"})

    df = (
        ren.merge(pov, on=["country", "year"])
        .merge(hly, on=["country", "year"])
        .merge(ls, on=["country", "year"])
        .merge(gdp, on=["country", "year"], how="left")  # GDP never drops rows
    )

    # Scale each indicator to 0-100 over the whole overlapping dataset, so
    # scores do not change when the user changes the filters.
    df[POVERTY] = 100 - _minmax_0_100(df["poverty_raw"])  # reversed: higher = better
    df[HLY] = _minmax_0_100(df["hly_raw"])
    df[LIFE_SAT] = _minmax_0_100(df["life_sat_raw"])
    df[COMBINED] = df[[POVERTY, HLY, LIFE_SAT]].mean(axis=1)

    # GDP group: split countries into three equal-sized groups by their average
    # GDP per capita, so a country keeps the same group whatever the filters.
    mean_gdp = df.groupby("country")["gdp_pps"].mean()
    groups = pd.qcut(mean_gdp, 3, labels=GDP_GROUPS).astype(str)
    df["gdp_group"] = df["country"].map(groups)
    return df.sort_values(["country", "year"]).reset_index(drop=True)


def correlation(x: pd.Series, y: pd.Series):
    """Return sample size, Pearson r, and a Fisher z confidence interval when computable."""
    d = pd.concat([x, y], axis=1).dropna()
    n = len(d)
    if n < 4 or d.iloc[:, 0].std() == 0 or d.iloc[:, 1].std() == 0:
        return None
    r = float(np.corrcoef(d.iloc[:, 0], d.iloc[:, 1])[0, 1])
    r = max(min(r, 0.999999), -0.999999)
    z, se = np.arctanh(r), 1 / np.sqrt(n - 3)
    lo, hi = np.tanh(z - 1.96 * se), np.tanh(z + 1.96 * se)
    return {"r": r, "n": n, "lo": float(lo), "hi": float(hi), "sig": bool(lo > 0 or hi < 0)}


def correlations_by_year(df: pd.DataFrame) -> pd.DataFrame:
    """Summarize renewable-share correlations for each indicator and year."""
    rows = []
    for year, g in df.groupby("year"):
        for ind in INDICATORS:
            res = correlation(g["renewable_share"], g[ind])
            if res:
                rows.append({"year": year, "indicator": ind, **res})
    return pd.DataFrame(rows)


# ===========================================================================
# RQ6: household electricity prices vs renewable share
# ===========================================================================
def load_price_data(
    currency: str = "Euro",
    semester=None,
    data_dir: Path = DATA_DIR,
) -> pd.DataFrame:
    """Yearly household electricity price per country (column: price).

    currency : 'Euro', 'National currency' or 'Purchasing Power Standard'
    semester : None = average of the semesters available, or 1 / 2
    """
    df = pd.read_csv(data_dir / PRICE_FILE)
    df = df[df["currency"] == currency]
    if semester is not None:
        df = df[df["semester"] == semester]
    return (
        df.groupby(["country", "year"], as_index=False)["value"].mean()
        .rename(columns={"value": "price"})
    )


def load_renewable_data(
    measure: str = RENEWABLE_MEASURES[0],
    data_dir: Path = DATA_DIR,
) -> pd.DataFrame:
    """Renewable share (%) per country and year (column: renewable_share)."""
    df = pd.read_csv(data_dir / "renewable_energy_share.csv")
    df = df[df["nrg_bal"] == measure]
    return df[["country", "year", "value"]].rename(columns={"value": "renewable_share"})


def build_rq6_dataset(
    start_year: int = 2021,
    end_year: int = 2025,
    currency: str = "Euro",
    semester=None,
    measure: str = RENEWABLE_MEASURES[0],
    group_year: int = 2021,
    split: str = "median",
    countries=None,
    complete_only: bool = False,
    data_dir: Path = DATA_DIR,
) -> pd.DataFrame:
    """One row per country-year with price, renewable share and a High/Low group.

    group_year    : year whose renewable share decides High vs Low, so a
                    country keeps the same group whatever the year filter
    split         : 'median'   -> above / below the median
                    'quartile' -> top 25 % vs bottom 25 % (middle dropped)
    countries     : optional list of countries to keep
    complete_only : keep only countries with a price for EVERY year in range

    Columns: country, year, price, renewable_share, group.
    """
    prices = load_price_data(currency, semester, data_dir)
    ren = load_renewable_data(measure, data_dir)

    # High / Low label from the baseline year
    base = ren[ren["year"] == group_year].dropna(subset=["renewable_share"]).copy()
    if split == "quartile":
        lo, hi = base["renewable_share"].quantile([0.25, 0.75])
        base = base[(base["renewable_share"] <= lo) | (base["renewable_share"] >= hi)]
        base["group"] = np.where(base["renewable_share"] >= hi,
                                 "High renewable", "Low renewable")
    else:
        med = base["renewable_share"].median()
        base["group"] = np.where(base["renewable_share"] > med,
                                 "High renewable", "Low renewable")
    groups = base[["country", "group"]]

    df = prices.merge(ren, on=["country", "year"]).merge(groups, on="country")
    df = df[(df["year"] >= start_year) & (df["year"] <= end_year)]

    if countries:
        df = df[df["country"].isin(countries)]
    if complete_only:
        n_years = end_year - start_year + 1
        keep = df.groupby("country")["year"].nunique()
        df = df[df["country"].isin(keep[keep == n_years].index)]
    return df.sort_values(["country", "year"]).reset_index(drop=True)