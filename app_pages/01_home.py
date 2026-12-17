"""Page 1: Home Dashboard — real catalog health, AI coverage, and category overview."""

from __future__ import annotations

import plotly.express as px
import streamlit as st

from src.trend_analytics import compute_category_distribution, summarize_dataset_timeline
from src.ui_helpers import get_catalog_cached, get_vector_store_cached, render_product_card, style_plotly_fig

st.html(
    """
    <div class="sw-hero">
        <h2>STYLE WEAVER · Local AI Fashion Intelligence</h2>
        <p>100% free &amp; local FashionCLIP vector search, BLIP captioning, colour theory, K-Means clustering, and chronological trend analytics.</p>
    </div>
    """
)

df = get_catalog_cached()
emb, pids, faiss_idx = get_vector_store_cached()

if df.empty:
    st.error("Catalog is empty. Go to Model monitoring to run the DataPrepAgent.")
    st.stop()

valid_images = int((df["image_status"] == "valid").sum())
embedded_count = len(pids)
captioned_count = int((df["caption_status"] == "success").sum())
colored_count = int(df["primary_hex"].notna().sum())

with st.grid(4, gap="medium"):
    st.metric("Catalog products", f"{len(df):,}", border=True, height="stretch")
    st.metric(
        "Validated local images",
        f"{valid_images:,}",
        f"{(valid_images / max(1, len(df)) * 100):.1f}% ready",
        border=True,
        height="stretch",
    )
    st.metric(
        "FashionCLIP embeddings",
        f"{embedded_count:,}",
        "FAISS active" if faiss_idx is not None else "Numpy fallback",
        border=True,
        height="stretch",
    )
    st.metric(
        "BLIP captions / Palettes",
        f"{captioned_count:,} / {colored_count:,}",
        border=True,
        height="stretch",
    )

timeline = summarize_dataset_timeline(df)
with st.expander("Dataset audit & timeline coverage", expanded=False):
    for note in timeline["notes"]:
        st.markdown(f"- {note}")
    st.dataframe(
        timeline["period_table"][["period", "year", "season", "sample_size"]],
        width="stretch",
        hide_index=True,
        alt="Historical product counts per period",
    )

col1, col2 = st.columns(2)
with col1:
    with st.container(border=True):
        st.subheader("Master category distribution")
        master_df = compute_category_distribution(df, "masterCategory", top_n=10)
        fig_m = px.bar(
            master_df,
            x="masterCategory",
            y="count",
            text="share_pct",
            color="masterCategory",
            labels={"masterCategory": "Master category", "count": "Products", "share_pct": "Share (%)"},
        )
        fig_m.update_traces(texttemplate="%{text:.1f}%", textposition="outside", showlegend=False)
        st.plotly_chart(
            style_plotly_fig(fig_m, height=340),
            width="stretch",
            alt="Product distribution across Apparel, Accessories, and Footwear",
        )

with col2:
    with st.container(border=True):
        st.subheader("Top 12 article types")
        art_df = compute_category_distribution(df, "articleType", top_n=12)
        fig_a = px.bar(
            art_df.sort_values("count"),
            x="count",
            y="articleType",
            orientation="h",
            text="count",
            labels={"articleType": "Article type", "count": "Products"},
        )
        fig_a.update_traces(textposition="outside")
        st.plotly_chart(
            style_plotly_fig(fig_a, height=340),
            width="stretch",
            alt="Top 12 article types by product count",
        )

st.subheader("Catalog browser")
f1, f2, f3, f4 = st.columns(4)
with f1:
    sel_master = st.selectbox("Master category", ["All"] + sorted(df["masterCategory"].unique().tolist()), key="home_master")
with f2:
    sel_gender = st.selectbox("Gender", ["All"] + sorted(df["gender"].unique().tolist()), key="home_gender")
with f3:
    sel_season = st.selectbox("Season", ["All"] + sorted(df["season"].unique().tolist()), key="home_season")
with f4:
    only_valid = st.toggle("Only validated images", value=True, key="home_only_valid")

filtered = df.copy()
if sel_master != "All":
    filtered = filtered[filtered["masterCategory"] == sel_master]
if sel_gender != "All":
    filtered = filtered[filtered["gender"] == sel_gender]
if sel_season != "All":
    filtered = filtered[filtered["season"] == sel_season]
if only_valid:
    filtered = filtered[filtered["image_status"] == "valid"]

st.caption(f"Showing up to 8 of {len(filtered):,} matching products.")
if filtered.empty:
    st.info("No products match the selected filters.")
else:
    sample_rows = filtered.head(8)
    with st.grid(4, gap="medium"):
        for _, row in sample_rows.iterrows():
            render_product_card(row, key_prefix="home")
