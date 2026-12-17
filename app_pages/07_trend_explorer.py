"""Page 7: Fashion Trend Explorer — historical distributions, colour, seasonal & period comparisons."""

from __future__ import annotations

import plotly.express as px
import streamlit as st

from src.trend_analytics import (
    compute_category_distribution,
    compute_colour_trends,
    compute_period_comparison,
    compute_seasonal_trends,
    summarize_dataset_timeline,
)
from src.ui_helpers import get_catalog_cached, style_plotly_fig

df = get_catalog_cached()
st.caption("Explore actual historical records across categories, colours, seasons, and discrete periods. Zero fabricated trends.")

if df.empty:
    st.error("Catalog is empty.")
    st.stop()

timeline = summarize_dataset_timeline(df)
periods = timeline["periods"]

with st.container(border=True):
    st.markdown("**Historical coverage notes**")
    for note in timeline["notes"]:
        st.caption(f"• {note}")

tab_cat, tab_col, tab_seas, tab_comp = st.tabs(
    ["Category distribution", "Colour trends", "Seasonal trends", "Period comparison"],
    on_change="rerun",
)

if tab_cat.open:
    with tab_cat:
        dim = st.segmented_control(
            "Metadata dimension",
            ["masterCategory", "subCategory", "articleType", "gender", "usage"],
            default="subCategory",
            required=True,
            key="trend_cat_dim",
        )
        top_n = st.slider("Top N categories", min_value=5, max_value=25, value=12, key="trend_cat_topn")
        cat_df = compute_category_distribution(df, column=str(dim), top_n=int(top_n))
        fig = px.bar(
            cat_df,
            x=str(dim),
            y="count",
            text="share_pct",
            color="share_pct",
            labels={str(dim): str(dim), "count": "Product count", "share_pct": "Share (%)"},
        )
        fig.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
        st.plotly_chart(
            style_plotly_fig(fig, height=400),
            width="stretch",
            alt=f"Historical product distribution by {dim}",
        )
        st.dataframe(cat_df, width="stretch", hide_index=True, alt=f"Counts and shares for {dim}")

if tab_col.open:
    with tab_col:
        top_c = st.slider("Top N colours", min_value=4, max_value=14, value=8, key="trend_col_topn")
        ct_df = compute_colour_trends(df, top_n=int(top_c))
        fig_c = px.line(
            ct_df,
            x="period",
            y="share_pct",
            color="baseColour",
            markers=True,
            hover_data=["count", "period_total"],
            labels={"period": "Period", "share_pct": "Period share (%)", "baseColour": "Colour"},
        )
        st.plotly_chart(
            style_plotly_fig(fig_c, height=430),
            width="stretch",
            alt="Historical share (%) of top fashion colours across periods",
        )
        st.dataframe(ct_df, width="stretch", hide_index=True, alt="Colour counts and period shares")

if tab_seas.open:
    with tab_seas:
        s_col = st.segmented_control(
            "Group by",
            ["masterCategory", "usage", "gender"],
            default="masterCategory",
            required=True,
            key="trend_seas_col",
        )
        st_df = compute_seasonal_trends(df, group_col=str(s_col))
        fig_s = px.bar(
            st_df,
            x="season",
            y="share_pct",
            color=str(s_col),
            barmode="group",
            hover_data=["count", "season_total"],
            labels={"season": "Season", "share_pct": "Seasonal share (%)", str(s_col): str(s_col)},
        )
        st.plotly_chart(
            style_plotly_fig(fig_s, height=400),
            width="stretch",
            alt=f"Seasonal share (%) breakdown by {s_col}",
        )
        st.dataframe(st_df, width="stretch", hide_index=True, alt="Seasonal breakdown with sample sizes")

if tab_comp.open:
    with tab_comp:
        if len(periods) < 2:
            st.warning("Need at least two periods for comparison.")
        else:
            p1, p2, p3 = st.columns(3)
            with p1:
                period_a = st.selectbox("Baseline period (A)", periods, index=0, key="trend_comp_a")
            with p2:
                period_b = st.selectbox("Comparison period (B)", periods, index=len(periods) - 1, key="trend_comp_b")
            with p3:
                comp_dim = st.selectbox(
                    "Compare dimension",
                    ["articleType", "subCategory", "masterCategory", "baseColour", "usage"],
                    key="trend_comp_dim",
                )
            comp_df = compute_period_comparison(df, period_a=period_a, period_b=period_b, dimension=comp_dim)
            n_a = int((df["period"] == period_a).sum())
            n_b = int((df["period"] == period_b).sum())
            st.caption(f"Sample sizes: **{period_a}** (`n={n_a}`) vs **{period_b}** (`n={n_b}`).")
            fig_cmp = px.bar(
                comp_df.head(15),
                x=comp_dim,
                y="share_diff_pp",
                color="abs_change",
                hover_data=["count_a", "count_b", "pct_change", "sample_note"],
                labels={comp_dim: comp_dim, "share_diff_pp": "Share shift (pp)", "abs_change": "Count delta"},
            )
            st.plotly_chart(
                style_plotly_fig(fig_cmp, height=390),
                width="stretch",
                alt=f"Share shift in percentage points between {period_a} and {period_b}",
            )
            st.dataframe(comp_df, width="stretch", hide_index=True, alt="Period comparison table with percentage changes")
