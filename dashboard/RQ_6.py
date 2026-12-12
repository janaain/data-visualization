"""
RQ6 (Streamlit page)
Did prices change differently between 2021 and 2025 in high- and
low-renewable countries?

Line chart: x = semester, y = household electricity price in euros,
dot size = annual renewable share.

Run (from the folder that holds this file):
    streamlit run RQ_6.py
"""
import plotly.graph_objects as go
from plotly.colors import qualitative
import streamlit as st

from data_utils import (
    RENEWABLE_GROUP_COLORS,
    RENEWABLE_GROUPS,
    RENEWABLE_MEASURES,
    build_rq6_dataset,
)

st.set_page_config(page_title="RQ6 - Electricity prices", layout="wide")

START_YEAR = 2021
END_YEAR = 2025
UNIT = "€/kWh"
NO_GROUP = "No group"


@st.cache_data(show_spinner=False)
def get_data(start, end, measure, complete_only):
    return build_rq6_dataset(
        start, end, "Euro", None, measure, START_YEAR, "median",
        complete_only=complete_only, keep_semesters=True,
    )


# ----------------------------------------------------------------------------
# Chart helpers
# ----------------------------------------------------------------------------
def dot_px(share):
    """Renewable share (%) -> marker diameter in pixels."""
    return 8 + share * 0.6


def build_figure(df, start, end, show_countries):
    fig = go.Figure()
    colors = RENEWABLE_GROUP_COLORS
    df = df.assign(period=df["year"] * 2 + df["semester"] - 1)
    periods = list(range(2 * start, 2 * end + 2))
    counts = df.groupby("period")["country"].nunique()
    labels = [f"{p // 2} S{p % 2 + 1}" for p in periods]
    ticktext = [f"{label}<br>(n={counts.get(p, 0)})" for p, label in zip(periods, labels)]

    if not show_countries:
        annual_share = (
            df.drop_duplicates(["country", "year"])
            .groupby(["group", "year"])["renewable_share"].mean()
            .rename("share")
        )
        agg = (
            df.groupby(["group", "year", "period"], as_index=False)
            .agg(price=("price", "mean"), n=("country", "nunique"))
            .join(annual_share, on=["group", "year"])
        )
        for g in RENEWABLE_GROUPS:
            d = agg[agg["group"] == g]
            if d.empty:
                continue
            fig.add_trace(go.Scatter(
                x=d["period"], y=d["price"], mode="lines+markers", name=g,
                line=dict(color=colors[g], width=3),
                marker=dict(size=dot_px(d["share"]), color=colors[g],
                            line=dict(color="black", width=1)),
                text=[labels[p - periods[0]] for p in d["period"]],
                customdata=d[["share", "n"]].values,
                hovertemplate=(f"<b>{g}</b><br>%{{text}}<br>"
                               f"Avg price %{{y:.3f}} {UNIT}<br>"
                               "Avg renewable share %{customdata[0]:.1f}%<br>"
                               "Countries: %{customdata[1]}<extra></extra>"),
            ))
    else:
        palette = qualitative.Alphabet + qualitative.Dark24
        for index, (country, d) in enumerate(df.groupby("country")):
            color = palette[index % len(palette)]
            fig.add_trace(go.Scatter(
                x=d["period"], y=d["price"], mode="lines+markers", name=country,
                line=dict(color=color, width=1.5),
                opacity=0.75,
                marker=dict(size=dot_px(d["renewable_share"]), color=color,
                            line=dict(color="black", width=0.5)),
                text=[labels[p - periods[0]] for p in d["period"]],
                customdata=d[["renewable_share"]].values,
                hovertemplate=(f"<b>{country}</b><br>%{{text}}<br>"
                               f"Price %{{y:.3f}} {UNIT}<br>"
                               "Renewable share %{customdata[0]:.1f}%<extra></extra>"),
            ))

    fig.update_layout(
        template="plotly_white",
        height=620,
        margin=dict(l=10, r=10, t=30, b=10),
        xaxis=dict(
            title="Semester", tickmode="array", tickvals=periods, ticktext=ticktext,
            range=[periods[0] - 0.4, periods[-1] + 0.4],
        ),
        yaxis=dict(title=f"Household electricity price ({UNIT})"),
        legend=dict(groupclick="toggleitem"),
        hovermode="closest",
    )
    return fig


def price_change(df, y0, y1):
    """Compare endpoint prices using matching semesters within each country."""
    if y0 == y1:
        return None
    wide = df.pivot(index=["country", "group", "semester"], columns="year", values="price")
    if y0 not in wide.columns or y1 not in wide.columns:
        return None
    wide = wide[[y0, y1]].dropna().groupby(level=["country", "group"]).mean().reset_index()
    if wide.empty:
        return None
    out = wide.groupby("group").agg(start=(y0, "mean"), end=(y1, "mean"),
                                    n=("country", "nunique"))
    out["abs"] = out["end"] - out["start"]
    out["pct"] = out["abs"] / out["start"] * 100
    return y0, y1, out


# ----------------------------------------------------------------------------
# Page
# ----------------------------------------------------------------------------
st.title("RQ6 – Electricity prices in high- vs low-renewable countries")
st.markdown("**Did prices change differently between 2021 and 2025 in high- and "
            "low-renewable countries?**")

# ---- Sidebar filters ---------------------------------------------------------
st.sidebar.header("Filters")

year_range = st.sidebar.slider(
    "Years", min_value=START_YEAR, max_value=END_YEAR, value=(START_YEAR, END_YEAR),
)
measure = st.sidebar.selectbox(
    "Renewable measure", RENEWABLE_MEASURES, index=0,
    format_func=lambda m: m.replace("Renewable energy - ", "").capitalize(),
)

groups_shown = st.sidebar.multiselect(
    "Groups to show", [*RENEWABLE_GROUPS, NO_GROUP], default=RENEWABLE_GROUPS,
    help="Select No group to show individual country lines across all groups.",
)
show_countries = NO_GROUP in groups_shown
complete_only = st.sidebar.checkbox(
    "Only countries with a price in every selected year",
    help="Requires at least one plotted semester per country in each selected year.",
)

# ---- Data ----------------------------------------------------------------------
start, end = year_range
df = get_data(start, end, measure, complete_only)
if not show_countries:
    df = df[df["group"].isin(groups_shown)]

if df.empty:
    st.warning("No data for these filters. Try widening the year range or groups.")
    st.stop()

country_options = sorted(df["country"].unique())
countries = st.sidebar.multiselect("Countries", country_options, default=country_options)
if not countries:
    st.info("Select at least one country to show electricity prices.")
    st.stop()

df = df[df["country"].isin(countries)]

if df.groupby(["year", "semester"])["country"].nunique().min() < 10:
    st.warning("Some semesters have few countries with data. Check the counts below the chart.")

fig = build_figure(df, start, end, show_countries)
try:
    st.plotly_chart(fig, width="stretch")
except TypeError:                       # older Streamlit versions
    st.plotly_chart(fig, use_container_width=True)
if show_countries:
    st.caption("Dot size shows the country's annual renewable share. "
               "n counts countries with data in each semester.")
else:
    st.caption("Dot size shows the group's average annual renewable share. "
               "Groups use 2021 renewable shares. n counts countries with data in each semester.")

# ---- Key numbers ---------------------------------------------------------------------
res = None if show_countries else price_change(df, start, end)
if res:
    y0, y1, out = res
    st.subheader(f"Price change {y0} → {y1}")
    st.caption("Each country is compared using the semesters it has in both years.")
    cols = st.columns(len(out))
    for col, (g, row) in zip(cols, out.iterrows()):
        col.metric(
            label=f"{g} ({int(row['n'])} countries)",
            value=f"{row['end']:.3f} {UNIT}",
            delta=f"{row['pct']:+.1f}%  ({row['abs']:+.3f})",
            delta_color="off",
        )

# ---- Data ------------------------------------------------------------------------------
with st.expander("Show data"):
    show = df.rename(columns={"price": f"price ({UNIT})",
                              "renewable_share": "renewable share (%)"})
    if show_countries:
        show = show.drop(columns="group")
    st.dataframe(show)
    st.download_button("Download CSV", show.to_csv(index=False).encode("utf-8"),
                       file_name="rq6_data.csv", mime="text/csv")