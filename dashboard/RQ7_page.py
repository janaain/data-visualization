from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "cleaned"
DEFAULT_PERIOD = 2 * 2022 + 1


@st.cache_data
def load_price_changes() -> pd.DataFrame:
    prices = pd.read_csv(DATA_DIR / "household_electricity_prices.csv")
    prices = prices.loc[
        prices["currency"].eq("Euro"), ["country", "year", "semester", "value"]
    ].copy()
    prices["period"] = 2 * prices["year"] + prices["semester"] - 1

    previous = prices[["country", "period", "value"]].rename(
        columns={"value": "previous_price"}
    )
    previous["period"] += 1
    changes = prices.merge(previous, on=["country", "period"], validate="one_to_one")
    changes = changes.loc[changes["previous_price"].gt(0) & changes["value"].notna()].copy()
    changes["price_change_pct"] = (
        100 * (changes["value"] - changes["previous_price"]) / changes["previous_price"]
    )

    renewables = pd.read_csv(DATA_DIR / "renewable_energy_share.csv")
    shares = renewables.loc[
        renewables["nrg_bal"].eq("Renewable energy - overall"), ["country", "year", "value"]
    ].rename(columns={"value": "renewable_share"})
    return changes.merge(
        shares.dropna(subset=["renewable_share"]), on=["country", "year"], validate="many_to_one"
    )


def semester_label(period: int) -> str:
    year, half = divmod(period, 2)
    return f"{year} H{half + 1}"


def main() -> None:
    st.set_page_config(page_title="Renewable share and electricity price changes")
    st.title("Renewable share and household electricity price changes")

    changes = load_price_changes()
    if changes.empty:
        st.info("No semesters have both price comparisons and renewable share data.")
        return

    periods = sorted(changes["period"].unique(), reverse=True)
    period = st.selectbox(
        "Price comparison ending in",
        periods,
        index=periods.index(DEFAULT_PERIOD) if DEFAULT_PERIOD in periods else 0,
        format_func=semester_label,
    )
    selected = changes.loc[changes["period"].eq(period)]
    fig = px.scatter(
        selected,
        x="renewable_share",
        y="price_change_pct",
        hover_name="country",
        hover_data={"renewable_share": ":.1f", "price_change_pct": ":+.1f"},
        labels={
            "renewable_share": f"Overall renewable energy share in {period // 2} (%)",
            "price_change_pct": "Household electricity price change (%)",
        },
    )
    fig.update_traces(marker={"size": 10})
    fig.add_hline(y=0, line_dash="dash", line_color="gray")
    st.plotly_chart(fig)
    st.caption(
        f"{len(selected)} countries with observed prices in euros for "
        f"{semester_label(period - 1)} and {semester_label(period)} "
        f"and an overall renewable energy share for {period // 2}."
    )


if __name__ == "__main__":
    main()
