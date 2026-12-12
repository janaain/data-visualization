import numpy as np
import plotly.graph_objects as go
import streamlit as st

from rq5_data_utils import (
    COMBINED,
    GDP_COLORS,
    GDP_GROUPS,
    HLY_MEASURES,
    INDICATORS,
    RENEWABLE_MEASURES,
    build_dataset,
)

st.set_page_config(page_title="Renewables vs quality of life", layout="wide")

# Compact page: tighter spacing, smaller title, no visible page scrollbar
st.markdown(
    """
    <style>
    .block-container { padding-top: 3rem; padding-bottom: 0.5rem; }
    [data-testid="stMain"] h1 { font-size: 1.6rem; padding: 0 0 0.2rem 0; }
    [data-testid="stVerticalBlock"] { gap: 0.5rem; }
    [data-testid="stSidebarHeader"] { height: 2.5rem; padding-bottom: 0; }
    [data-testid="stSidebarUserContent"] { padding-top: 0.5rem; }
    /* keep long country lists from stretching the sidebar */
    [data-testid="stSidebar"] [data-baseweb="select"] > div { max-height: 130px; overflow-y: auto; }
    /* hide the page scrollbar (mouse wheel still scrolls if needed) */
    [data-testid="stMain"], [data-testid="stAppViewContainer"], section.main { scrollbar-width: none; }
    [data-testid="stMain"]::-webkit-scrollbar,
    [data-testid="stAppViewContainer"]::-webkit-scrollbar,
    section.main::-webkit-scrollbar { display: none; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def load(renewable_measure, hly_measure, sex):
    return build_dataset(renewable_measure, hly_measure, sex)


# ----------------------------------------------------------------- sidebar
renewable_measure = st.sidebar.selectbox(
    "Renewable share measure", RENEWABLE_MEASURES, index=0,
    format_func=lambda s: s.replace("Renewable energy - ", "").capitalize(),
)
sex = st.sidebar.radio("Sex", ["Both", "Females", "Males"], horizontal=True)

# Healthy life years is always measured "at birth"
data = load(renewable_measure, HLY_MEASURES["At birth"], sex)

st.sidebar.markdown("**Filters**")
all_years = sorted(data["year"].unique())
years = st.sidebar.multiselect("Years", all_years, default=all_years)

all_countries = sorted(data["country"].unique())
if "countries" not in st.session_state:
    st.session_state["countries"] = all_countries
c1, c2 = st.sidebar.columns(2)
if c1.button("Select all", use_container_width=True):
    st.session_state["countries"] = all_countries
if c2.button("Clear", use_container_width=True):
    st.session_state["countries"] = []
countries = st.sidebar.multiselect("Countries", all_countries, key="countries")

filtered = data[data["year"].isin(years) & data["country"].isin(countries)]

# -------------------------------------------------------------------- main
st.title("Does a higher renewable share go with a better quality of life?")

if filtered.empty:
    st.warning("No data for this selection. Choose at least one country and one year.")
    st.stop()

st.caption(
    f"{filtered['country'].nunique()} countries · {len(years)} years  |  "
    "Y: renewable share (%)  ·  X: quality of life, scaled 0–100 (higher = better)"
)

# ---- Scatter ---------------------------------------------------------------
ctrl_a, ctrl_b = st.columns([3, 1])
x_choice = ctrl_a.selectbox("X axis", INDICATORS, index=INDICATORS.index(COMBINED),
                            label_visibility="collapsed")
show_labels = ctrl_b.checkbox("Show country labels", value=len(filtered) <= 80)

years_shown = sorted(filtered["year"].unique())
multi_year = len(years_shown) > 1
symbols = ["circle", "square", "diamond", "triangle-up", "star", "hexagon"]
symbol_of = {y: symbols[i % len(symbols)] for i, y in enumerate(years_shown)}

fig = go.Figure()
# One trace per GDP group -> legend shows three colours, like the reference graph
for grp in GDP_GROUPS:
    g = filtered[filtered["gdp_group"] == grp]
    if g.empty:
        continue
    fig.add_trace(go.Scatter(
        x=g[x_choice], y=g["renewable_share"],
        mode="markers+text" if show_labels else "markers",
        text=g["country"], textposition="top center",
        name=f"{grp} (n={g['country'].nunique()})",
        marker=dict(size=12, color=GDP_COLORS[grp],
                    symbol=[symbol_of[y] for y in g["year"]],
                    line=dict(width=1, color="white")),
        customdata=np.stack([g["country"], g["year"], g["gdp_pps"].round(0)], axis=-1),
        hovertemplate=("<b>%{customdata[0]}</b> (%{customdata[1]})<br>"
                       + x_choice + ": %{x:.1f}<br>"
                       "Renewable share: %{y:.1f}%<br>"
                       "GDP per capita (PPS): %{customdata[2]:,.0f}"
                       "<extra>" + grp + "</extra>"),
    ))
# Marker shape = year (only needed when more than one year is selected)
if multi_year:
    for y in years_shown:
        fig.add_trace(go.Scatter(
            x=[None], y=[None], mode="markers", name=f"Year {y}",
            marker=dict(size=10, color="#9CA3AF", symbol=symbol_of[y]),
        ))

# Layout is applied once, after all traces (works for one year or many)
fig.update_layout(
    height=480,
    margin=dict(l=10, r=160, t=30, b=10),
    xaxis_title=x_choice,
    yaxis_title="Renewable share (%)",
    # legend on the right side (vertical) so it never collides with the plot or toolbar
    legend=dict(font=dict(size=11), orientation="v", x=1.01, xanchor="left",
                y=1, yanchor="top"),
)
st.plotly_chart(fig, use_container_width=True)