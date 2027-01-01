"""Clean, visual-first Streamlit dashboard for 30-day NO2 forecasting."""

from __future__ import annotations

import datetime as dt
import os
from typing import Any

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import requests
import streamlit as st

API_URL = os.environ.get("FLASK_API_URL", "http://127.0.0.1:5000").rstrip("/")

st.set_page_config(
    page_title="Climate Pollution · NO₂ Forecast",
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
      .stApp {
        background: #0b1120;
        color: #e2e8f0;
      }
      section[data-testid="stSidebar"] {
        background: #0f172a;
        border-right: 1px solid rgba(148, 163, 184, 0.12);
      }
      .block-container {
        padding-top: 4rem;
        padding-bottom: 2rem;
      }
      .header-title {
        font-size: 1.75rem;
        font-weight: 700;
        color: #f8fafc;
        margin: 0;
        letter-spacing: -0.02em;
      }
      .header-sub {
        font-size: 0.9rem;
        color: #94a3b8;
        margin: 0.2rem 0 1.1rem 0;
      }
      .kpi-card {
        background: rgba(30, 41, 59, 0.55);
        border: 1px solid rgba(148, 163, 184, 0.16);
        border-radius: 12px;
        padding: 0.95rem 1.1rem;
      }
      .kpi-label {
        font-size: 0.74rem;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #94a3b8;
      }
      .kpi-value {
        font-size: 1.6rem;
        font-weight: 700;
        color: #f8fafc;
        margin: 0.15rem 0;
      }
      .kpi-sub {
        font-size: 0.78rem;
        color: #7dd3fc;
      }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(ttl=60, show_spinner=False)
def fetch_api_get(path: str) -> dict[str, Any]:
    resp = requests.get(f"{API_URL}{path}", timeout=8)
    resp.raise_for_status()
    return resp.json()


def call_predict_api(payload: dict[str, Any]) -> dict[str, Any]:
    resp = requests.post(f"{API_URL}/api/predict", json=payload, timeout=30)
    resp.raise_for_status()
    return resp.json()


def kpi_card(col, label: str, value: str, sub: str = "", color: str = "#7dd3fc") -> None:
    col.markdown(
        f"""
        <div class="kpi-card">
          <div class="kpi-label">{label}</div>
          <div class="kpi-value">{value}</div>
          <div class="kpi-sub" style="color:{color};">{sub}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


try:
    cities_list = fetch_api_get("/api/cities")["cities"]
except Exception as exc:
    st.error(f"Flask API offline at `{API_URL}`. Run `python run_app.py`.\n\n`{exc}`")
    st.stop()

city_map = {c["city"]: c for c in cities_list}

# -----------------------------------------------------------------------------
# Sidebar
# -----------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## 🌍 Climate Pollution")
    st.markdown("### Controls")

    selected_city = st.selectbox(
        "City",
        options=[c["city"] for c in cities_list],
        index=3 if "Berlin" in city_map else 0,
    )

    station_options = ["ALL"] + [s["station_id"] for s in city_map[selected_city]["stations"]]
    station_labels = {"ALL": f"All {city_map[selected_city]['n_stations']} stations"}
    for s in city_map[selected_city]["stations"]:
        station_labels[s["station_id"]] = s["short_name"]

    selected_station = st.selectbox(
        "Station",
        options=station_options,
        format_func=lambda k: station_labels[k],
    )

    forecast_days = st.slider("Days", min_value=7, max_value=45, value=30, step=1)
    start_date = st.date_input("Start Date", value=dt.date.today())
    use_live_weather = st.toggle("Live Weather", value=True)

    with st.expander("Weather Scenario"):
        wind_mult = st.slider("Wind (×)", 0.3, 2.0, 1.0, 0.05)
        temp_delta = st.slider("Temp (°C)", -10.0, 10.0, 0.0, 0.5)
        rh_delta = st.slider("Humidity (%)", -25.0, 25.0, 0.0, 1.0)
        pressure_delta = st.slider("Pressure (hPa)", -20.0, 20.0, 0.0, 1.0)
        precip_mult = st.slider("Rain (×)", 0.0, 3.0, 1.0, 0.1)
        cloud_delta = st.slider("Clouds (%)", -40.0, 40.0, 0.0, 2.0)

payload = {
    "model_name": "transformer_station_D.pt",
    "city": selected_city,
    "station_id": selected_station,
    "start_date": start_date.strftime("%Y-%m-%d"),
    "forecast_days": forecast_days,
    "use_live_weather": use_live_weather,
    "weather_adjustments": {
        "wind_mult": wind_mult,
        "temp_delta": temp_delta,
        "rh_delta": rh_delta,
        "pressure_delta": pressure_delta,
        "precip_mult": precip_mult,
        "cloud_delta": cloud_delta,
    },
}

payload_key = str(sorted(payload.items()))
if "last_result" not in st.session_state or st.session_state.get("last_key") != payload_key:
    with st.spinner("Predicting..."):
        st.session_state["last_result"] = call_predict_api(payload)
        st.session_state["last_key"] = payload_key

res = st.session_state["last_result"]
summary = res["summary"]
fc_df = pd.DataFrame(res["forecast"])
fc_df["date"] = pd.to_datetime(fc_df["date"])
hist_df = pd.DataFrame(res["history"])
hist_df["date"] = pd.to_datetime(hist_df["date"])
st_df = pd.DataFrame(res["stations"])

# -----------------------------------------------------------------------------
# Header + KPIs
# -----------------------------------------------------------------------------
st.markdown(
    f"<div class='header-title'>🌍 {res['city']} · {res['forecast_days']}-Day NO₂ Forecast</div>"
    f"<div class='header-sub'>{res['n_stations_used']} stations · {res['weather_source']}</div>",
    unsafe_allow_html=True,
)

k1, k2, k3, k4 = st.columns(4)
trend_sign = "+" if summary["trend_pct"] >= 0 else ""
trend_color = "#fb7185" if summary["trend_pct"] > 5 else ("#6ee7b7" if summary["trend_pct"] < -5 else "#7dd3fc")
kpi_card(k1, "Average NO₂", f"{summary['mean_q50']:.1f} µg/m³", f"28d baseline: {summary['history_mean']:.1f} µg/m³")
kpi_card(k2, "Peak NO₂", f"{summary['max_q50']:.1f} µg/m³", f"{summary['peak_date']}", "#fcd34d")
kpi_card(k3, "Days > WHO (25 µg/m³)", f"{summary['days_above_who']} / {res['forecast_days']}", f"High-risk days: {summary['high_risk_days']}", "#fbbf24")
kpi_card(k4, "30-Day Trend", f"{trend_sign}{summary['trend_pct']:.1f}%", "Last 7d vs First 7d", trend_color)

st.write("")

# -----------------------------------------------------------------------------
# Tabs
# -----------------------------------------------------------------------------
tab_fc, tab_wx, tab_data = st.tabs(["Forecast", "Weather Drivers", "Stations & Data"])

with tab_fc:
    fig = go.Figure()

    if {"q05", "q95"}.issubset(fc_df.columns):
        fig.add_trace(
            go.Scatter(
                x=pd.concat([fc_df["date"], fc_df["date"][::-1]]),
                y=pd.concat([fc_df["q95"], fc_df["q05"][::-1]]),
                fill="toself",
                fillcolor="rgba(56, 189, 248, 0.12)",
                line=dict(color="rgba(0,0,0,0)"),
                name="90% Band",
                hoverinfo="skip",
            )
        )
    if {"q25", "q75"}.issubset(fc_df.columns):
        fig.add_trace(
            go.Scatter(
                x=pd.concat([fc_df["date"], fc_df["date"][::-1]]),
                y=pd.concat([fc_df["q75"], fc_df["q25"][::-1]]),
                fill="toself",
                fillcolor="rgba(56, 189, 248, 0.28)",
                line=dict(color="rgba(0,0,0,0)"),
                name="50% Band",
                hoverinfo="skip",
            )
        )

    fig.add_trace(
        go.Scatter(
            x=hist_df["date"],
            y=hist_df["no2"],
            mode="lines",
            name="28d History",
            line=dict(color="#64748b", width=2, dash="dot"),
        )
    )

    fig.add_trace(
        go.Scatter(
            x=fc_df["date"],
            y=fc_df["q50"],
            mode="lines+markers",
            name="Forecast (q50)",
            line=dict(color="#38bdf8", width=3),
            marker=dict(size=5, color="#f8fafc", line=dict(color="#38bdf8", width=1.5)),
        )
    )

    fig.add_hline(y=25, line_dash="dash", line_color="#fbbf24", annotation_text="WHO 25 µg/m³")
    fig.add_vline(x=pd.Timestamp(res["origin_date"]), line_width=1, line_color="rgba(248,250,252,0.3)")

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15, 23, 42, 0.5)",
        height=410,
        margin=dict(l=40, r=20, t=25, b=35),
        yaxis_title="NO₂ (µg/m³)",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        hovermode="x unified",
    )
    st.plotly_chart(fig, use_container_width=True)

    c1, c2 = st.columns(2)
    with c1:
        colors = ["#fb7185" if p >= 0.55 else ("#fbbf24" if p >= 0.30 else "#34d399") for p in fc_df["p_peak"]]
        fig_p = go.Figure(
            go.Bar(x=fc_df["date"], y=fc_df["p_peak"] * 100.0, marker_color=colors)
        )
        fig_p.update_layout(
            title="Peak Risk Probability (%)",
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(15, 23, 42, 0.5)",
            height=260,
            margin=dict(l=40, r=15, t=40, b=30),
            yaxis_range=[0, 100],
        )
        st.plotly_chart(fig_p, use_container_width=True)

    with c2:
        fig_wt = make_subplots(specs=[[{"secondary_y": True}]])
        fig_wt.add_trace(
            go.Scatter(x=fc_df["date"], y=fc_df["wind_speed_mean"], name="Wind (m/s)", line=dict(color="#38bdf8", width=2.5)),
            secondary_y=False,
        )
        fig_wt.add_trace(
            go.Scatter(x=fc_df["date"], y=fc_df["temp_mean"], name="Temp (°C)", line=dict(color="#fb923c", width=2)),
            secondary_y=True,
        )
        fig_wt.update_layout(
            title="Wind Speed & Temperature",
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(15, 23, 42, 0.5)",
            height=260,
            margin=dict(l=40, r=15, t=40, b=30),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        st.plotly_chart(fig_wt, use_container_width=True)

with tab_wx:
    fig_wx = make_subplots(
        rows=2,
        cols=3,
        subplot_titles=("Wind (m/s)", "Temperature (°C)", "Humidity (%)", "Pressure (hPa)", "Rain (mm)", "Clouds (%)"),
        vertical_spacing=0.16,
        horizontal_spacing=0.07,
    )
    specs = [
        ("wind_speed_mean", "#38bdf8", 1, 1, "line"),
        ("temp_mean", "#fb923c", 1, 2, "line"),
        ("rh_mean", "#818cf8", 1, 3, "line"),
        ("pressure_mean", "#a78bfa", 2, 1, "line"),
        ("precip_sum", "#2dd4bf", 2, 2, "bar"),
        ("cloud_mean", "#94a3b8", 2, 3, "line"),
    ]
    for col_name, color, r, c, kind in specs:
        if kind == "bar":
            fig_wx.add_trace(go.Bar(x=fc_df["date"], y=fc_df[col_name], marker_color=color, showlegend=False), row=r, col=c)
        else:
            fig_wx.add_trace(go.Scatter(x=fc_df["date"], y=fc_df[col_name], line=dict(color=color, width=2), showlegend=False), row=r, col=c)

    fig_wx.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15, 23, 42, 0.5)",
        height=460,
        margin=dict(l=35, r=20, t=40, b=30),
    )
    st.plotly_chart(fig_wx, use_container_width=True)

with tab_data:
    if len(st_df) > 1:
        st_plot = st_df.sort_values("forecast_mean", ascending=True).tail(18)
        fig_st = go.Figure(
            go.Bar(
                y=st_plot["short_name"],
                x=st_plot["forecast_mean"],
                orientation="h",
                marker=dict(color=st_plot["forecast_mean"], colorscale="Turbo"),
                text=[f"{v:.1f}" for v in st_plot["forecast_mean"]],
                textposition="auto",
            )
        )
        fig_st.update_layout(
            title=f"Station Comparison ({res['city']})",
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(15, 23, 42, 0.5)",
            height=max(300, len(st_plot) * 24),
            margin=dict(l=40, r=20, t=40, b=30),
            xaxis_title="Mean NO₂ (µg/m³)",
        )
        st.plotly_chart(fig_st, use_container_width=True)

    show_df = fc_df.copy()
    show_df["date"] = show_df["date"].dt.strftime("%Y-%m-%d")
    cols = ["date", "day_of_week", "q05", "q25", "q50", "q75", "q95", "p_peak", "wind_speed_mean", "temp_mean", "precip_sum"]
    cols = [c for c in cols if c in show_df.columns]
    st.dataframe(show_df[cols], use_container_width=True, hide_index=True)

    st.download_button(
        "Download CSV",
        data=show_df[cols].to_csv(index=False).encode("utf-8"),
        file_name=f"no2_{res['city'].lower()}_{res['origin_date']}.csv",
        mime="text/csv",
    )
