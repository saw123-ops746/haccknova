"""Page 9: Recommendation Engine — Trend Prediction, Trending Colour Palette Customization & Marketplace Links."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.embeddings_search import text_to_image_search
from src.forecasting import run_chronological_forecast
from src.recommender import generate_recommendations
from src.trend_analytics import get_trending_color_palettes
from src.ui_helpers import (
    get_catalog_cached,
    get_square_thumbnail,
    get_vector_store_cached,
    render_color_swatches,
    render_product_card,
)

df = get_catalog_cached()
emb, pids, faiss_idx = get_vector_store_cached()

st.caption(
    "Predict trends for any input product, customize items with trending colour palettes when not present, "
    "and shop directly on Amazon & Flipkart."
)

if df.empty:
    st.error("Catalog is empty.")
    st.stop()

trending_palettes = get_trending_color_palettes(df, top_n=6)
with st.container(border=True):
    st.markdown("**Current trending colour palettes (recent historical periods)**")
    render_color_swatches(
        [{"hex": p["hex"], "name": f"{p['name']} ({p['share_pct']}%)", "share": None} for p in trending_palettes]
    )

valid = df[df["image_status"] == "valid"]
pool = valid if not valid.empty else df

mode = st.segmented_control(
    "Input mode",
    ["Select catalog product", "Custom product input"],
    default="Select catalog product",
    required=True,
    key="rec_input_mode",
)

anchor: pd.Series | None = None
is_custom_missing = False
custom_query_text = ""

if mode == "Select catalog product":
    c1, c2 = st.columns([3, 1], vertical_alignment="bottom")
    with c1:
        sel_id = st.selectbox(
            "Anchor product for prediction & recommendations",
            options=pool["id"].tolist(),
            format_func=lambda x: f"#{x} — {pool.loc[pool['id'] == x, 'productDisplayName'].iloc[0]}",
            key="rec_anchor_id",
        )
    with c2:
        top_k = st.number_input("Items per track", min_value=3, max_value=8, value=4, step=1, key="rec_topk")
    anchor = df[df["id"] == sel_id].iloc[0]
else:
    c1, c2, c3 = st.columns([2.4, 1.2, 0.8], vertical_alignment="bottom")
    with c1:
        custom_query_text = st.text_input(
            "Enter product name or style (e.g., Emerald Velvet Blazer, Navy Blue Shirts)",
            value="Emerald Velvet Blazer",
            key="rec_custom_query",
        )
    with c2:
        chosen_palette_name = st.selectbox(
            "Trending colour palette to apply",
            options=[p["name"] for p in trending_palettes] if trending_palettes else ["Black"],
            key="rec_custom_palette",
        )
    with c3:
        top_k = st.number_input("Items per track", min_value=3, max_value=8, value=4, step=1, key="rec_custom_topk")

    # Check if exact product name exists in catalog
    exact_match = df[df["productDisplayName"].str.lower() == custom_query_text.strip().lower()]
    if not exact_match.empty:
        anchor = exact_match.iloc[0]
    else:
        is_custom_missing = True
        # Find closest visual/metadata anchor using FashionCLIP if available
        if emb.shape[0] > 0 and custom_query_text.strip():
            matches, _ = text_to_image_search(
                custom_query_text.strip(),
                embeddings=emb,
                product_ids=pids,
                top_k=1,
                faiss_index=faiss_idx,
            )
            if matches:
                anchor = df[df["id"] == matches[0][0]].iloc[0]
        if anchor is None:
            anchor = pool.iloc[0]

assert anchor is not None

# Product header + Trend Prediction
col_a, col_b = st.columns([1, 2.6])
with col_a:
    thumb = get_square_thumbnail(anchor.get("local_path"), size=(220, 220), fallback_url=anchor.get("link"))
    if thumb is not None:
        st.image(thumb, width="stretch", alt=str(anchor["productDisplayName"]))
with col_b:
    if is_custom_missing:
        st.subheader(f"Custom Input: {custom_query_text}")
        st.info(
            f"'{custom_query_text}' is not in the catalog. Customized with trending colour **{chosen_palette_name}** "
            f"and matched to closest silhouette (`{anchor['articleType']}`).",
            icon=":material/palette:",
        )
    else:
        st.subheader(str(anchor["productDisplayName"]))

    st.markdown(
        f"**Gender:** `{anchor['gender']}` · **Category:** `{anchor['masterCategory']} / {anchor['subCategory']} / {anchor['articleType']}` · "
        f"**Colour:** `{anchor['baseColour']}` · **Season:** `{anchor['season']}` · **Usage:** `{anchor['usage']}`"
    )

    fc = run_chronological_forecast(
        df,
        dimension="articleType",
        target_value=str(anchor["articleType"]),
        metric_mode="share_pct",
        horizon=3,
    )
    if fc.sufficient_data and not fc.forecast_df.empty:
        next_p = fc.forecast_df.iloc[0]
        st.success(
            f"**Trend Prediction ({anchor['articleType']}):** Next period `{next_p['period']}` projected share "
            f"**{next_p['forecast']:.2f}%** (80% CI: {next_p['lower_80']:.2f}%–{next_p['upper_80']:.2f}% | "
            f"Validation MAE: {fc.model_mae:.2f})",
            icon=":material/query_stats:",
        )
    else:
        st.caption(f"Trend prediction note: {fc.reason}")

with st.spinner("Computing multi-signal & trending-palette recommendations..."):
    recs = generate_recommendations(
        anchor,
        df,
        embeddings=emb,
        product_ids=pids,
        faiss_index=faiss_idx,
        top_k=int(top_k),
    )

# If custom product is not present, customize at least one product with the trending colour palette
if is_custom_missing:
    st.subheader("Customized product (trending colour palette) + similar recommendations")
    customized_row = anchor.copy()
    customized_row["productDisplayName"] = f"{custom_query_text} ({chosen_palette_name} Edition)"
    customized_row["baseColour"] = chosen_palette_name

    # Trending palette items + similar items
    trending_names = [p["name"] for p in trending_palettes]
    trend_color_items = df[
        (df["baseColour"].isin(trending_names)) & (df["id"] != int(anchor["id"]))
    ].head(max(1, int(top_k) - 1))

    with st.grid(4, gap="medium"):
        render_product_card(
            customized_row,
            key_prefix="rec_custom_0",
            score_label="Customized",
            reason_text=f"Customized with trending colour palette: {chosen_palette_name}",
            custom_tag="Customized · Trending Palette",
        )
        for _, r in trend_color_items.iterrows():
            render_product_card(
                r,
                key_prefix="rec_trend_pal",
                score_label="Trending Palette",
                reason_text=f"Trending colour ({r['baseColour']}) + {r['articleType']}",
            )

track_labels = [
    ("similar_products", "Similar products"),
    ("alternative_colors", "Alternative colours"),
    ("similar_designs", "Similar designs"),
    ("complementary_categories", "Complementary outfit items"),
    ("seasonal_products", "Seasonal matches"),
    ("trend_supported", "Trend-supported picks"),
]

tabs = st.tabs([lbl for _, lbl in track_labels], on_change="rerun")
for tab, (key_name, label) in zip(tabs, track_labels):
    if tab.open:
        with tab:
            rec_df = recs.get(key_name)
            if rec_df is None or rec_df.empty:
                st.info(f"No recommendations available in track: {label}.")
            else:
                with st.grid(4, gap="medium"):
                    for _, r in rec_df.iterrows():
                        score_val = r.get("rec_score", 0.0)
                        render_product_card(
                            r,
                            key_prefix=f"rec_{key_name}",
                            score_label=f"Match {float(score_val):.2f}",
                            reason_text=str(r.get("reason", "")),
                        )
