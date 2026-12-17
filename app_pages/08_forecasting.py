"""Page 8: Forecasting Dashboard — chronological validation, MAE/RMSE, baseline, uncertainty."""

from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

from src.forecasting import run_chronological_forecast
from src.trend_analytics import get_trending_color_palettes
from src.ui_helpers import get_catalog_cached, render_color_swatches, style_plotly_fig

df = get_catalog_cached()
st.caption("Trending colour palettes from recent periods + chronological seasonal-trend Ridge forecasting.")

if df.empty:
    st.error("Catalog is empty.")
    st.stop()

trending_palettes = get_trending_color_palettes(df, top_n=6)
with st.container(border=True):
    st.subheader("Trending colour palettes")
    render_color_swatches(
        [{"hex": p["hex"], "name": f"{p['name']} ({p['share_pct']}%)", "share": None} for p in trending_palettes]
    )

c1, c2, c3, c4 = st.columns(4)
with c1:
    dim = st.selectbox(
        "Forecast dimension",
        ["masterCategory", "subCategory", "articleType", "baseColour", "ALL"],
        key="fc_dim",
    )
with c2:
    if dim == "ALL":
        target_val = "All Catalog"
        st.selectbox("Target value", ["All Catalog"], disabled=True, key="fc_target_all")
    else:
        options = df[dim].value_counts().index.tolist()
        target_val = st.selectbox("Target value", options, index=0, key="fc_target_val")
with c3:
    metric_mode = st.selectbox(
        "Metric",
        ["share_pct", "target_count"],
        format_func=lambda m: "Period share (%)" if m == "share_pct" else "Raw product count",
        key="fc_metric",
    )
with c4:
    horizon = st.slider("Forecast horizon (periods)", min_value=2, max_value=6, value=3, key="fc_horizon")

res = run_chronological_forecast(
    df,
    dimension=dim,
    target_value=target_val,
    metric_mode=metric_mode,
    horizon=int(horizon),
)

if not res.sufficient_data:
    st.warning(res.reason, title="Insufficient data for forecasting")
    if not res.history_df.empty:
        st.dataframe(res.history_df, width="stretch", hide_index=True, alt="Sparse historical series")
    st.stop()

for note in res.data_notes:
    st.info(note, icon=":material/info:")

m1, m2, m3, m4 = st.columns(4)
m1.metric("Model MAE", f"{res.model_mae:.3f}", border=True)
m2.metric("Baseline MAE", f"{res.baseline_mae:.3f}", border=True)
m3.metric("Model RMSE", f"{res.model_rmse:.3f}", border=True)
m4.metric(
    "Baseline RMSE",
    f"{res.baseline_rmse:.3f}",
    "Beats baseline" if res.beats_baseline else "Baseline lower MAE",
    border=True,
)

st.caption(res.reason)

hist = res.history_df
val = res.validation_df
fut = res.forecast_df

fig = go.Figure()
fig.add_trace(
    go.Scatter(
        x=hist["period"],
        y=hist[metric_mode],
        mode="lines+markers",
        name="Actual historical",
        line=dict(color="#4F46E5", width=2.5),
    )
)
fig.add_trace(
    go.Scatter(
        x=val["period"],
        y=val["model_pred"],
        mode="lines+markers",
        name="Validation prediction (Ridge)",
        line=dict(color="#10B981", width=2, dash="dot"),
    )
)
fig.add_trace(
    go.Scatter(
        x=val["period"],
        y=val["baseline_pred"],
        mode="lines+markers",
        name="Validation baseline (Seasonal Naive)",
        line=dict(color="#F59E0B", width=2, dash="dash"),
    )
)

# Uncertainty band (95% & 80%) + future forecast
fig.add_trace(
    go.Scatter(
        x=fut["period"].tolist() + fut["period"].tolist()[::-1],
        y=fut["upper_95"].tolist() + fut["lower_95"].tolist()[::-1],
        fill="toself",
        fillcolor="rgba(14, 165, 233, 0.14)",
        line=dict(color="rgba(255,255,255,0)"),
        name="95% prediction interval",
    )
)
fig.add_trace(
    go.Scatter(
        x=fut["period"].tolist() + fut["period"].tolist()[::-1],
        y=fut["upper_80"].tolist() + fut["lower_80"].tolist()[::-1],
        fill="toself",
        fillcolor="rgba(14, 165, 233, 0.25)",
        line=dict(color="rgba(255,255,255,0)"),
        name="80% prediction interval",
    )
)
fig.add_trace(
    go.Scatter(
        x=fut["period"],
        y=fut["forecast"],
        mode="lines+markers",
        name="Future forecast",
        line=dict(color="#0EA5E9", width=3),
    )
)
fig.update_layout(xaxis_title="Period (Chronological)", yaxis_title=res.metric_unit)
st.plotly_chart(
    style_plotly_fig(fig, height=430),
    width="stretch",
    alt=f"Chronological forecast and validation uncertainty bands for {res.target_label}",
)

c_val, c_fut = st.columns(2)
with c_val:
    with st.container(border=True):
        st.subheader("Chronological holdout validation")
        st.dataframe(val, width="stretch", hide_index=True, alt="Validation actual vs model and baseline predictions")
with c_fut:
    with st.container(border=True):
        st.subheader("Projected future periods & uncertainty")
        st.dataframe(
            fut[["period", "forecast", "lower_80", "upper_80", "lower_95", "upper_95"]],
            width="stretch",
            hide_index=True,
            alt="Future forecast intervals",
        )
