"""Page 4: Product Intelligence — BLIP captioning, FashionCLIP attributes, colours & hashtags."""

from __future__ import annotations

import json

import streamlit as st

from src.ai_models import get_fashionclip
from src.caption_hashtag import enrich_product_caption_and_hashtags
from src.color_engine import extract_dominant_colors, recommend_complementary_colors
from src.database import upsert_ai_feature
from src.ui_helpers import (
    clear_all_app_caches,
    get_catalog_cached,
    get_square_thumbnail,
    get_vector_store_cached,
    render_color_swatches,
    render_hashtag_chips,
)

df = get_catalog_cached()
emb, pids, _ = get_vector_store_cached()
id_to_idx = {pid: i for i, pid in enumerate(pids)}

if df.empty:
    st.error("No products found in SQLite.")
    st.stop()

valid_df = df[df["image_status"] == "valid"]
pool = valid_df if not valid_df.empty else df

default_id = st.session_state.get("selected_product_id")
options = pool["id"].tolist()
default_idx = options.index(default_id) if default_id in options else 0

selected_id = st.selectbox(
    "Select a product to inspect",
    options=options,
    index=default_idx,
    format_func=lambda x: f"#{x} — {pool.loc[pool['id'] == x, 'productDisplayName'].iloc[0]}",
    key="prod_intel_selector",
)
st.session_state["selected_product_id"] = selected_id
row = df[df["id"] == selected_id].iloc[0]

col_img, col_info = st.columns([1, 2])
with col_img:
    thumb = get_square_thumbnail(row.get("local_path"), size=(380, 380), fallback_url=row.get("link"))
    if thumb is not None:
        st.image(thumb, width="stretch", alt=str(row["productDisplayName"]))
    else:
        st.info("Local image unavailable for this product.", icon=":material/image_not_supported:")

with col_info:
    st.subheader(str(row["productDisplayName"]))
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Category", str(row["masterCategory"]), border=True)
    m2.metric("Article", str(row["articleType"]), border=True)
    m3.metric("Base colour", str(row["baseColour"]), border=True)
    m4.metric("Period", str(row["period"]), border=True)

    st.markdown(
        f"**Gender:** `{row['gender']}` · **Subcategory:** `{row['subCategory']}` · "
        f"**Usage:** `{row['usage']}` · **Image status:** `{row['image_status']}`"
    )

    if st.button(
        "Run live BLIP caption + colour + hashtag AI analysis",
        type="primary",
        icon=":material/auto_awesome:",
        key="prod_intel_run_ai",
    ):
        with st.spinner("Running local Colour K-Means, FashionCLIP & BLIP inference..."):
            palette = extract_dominant_colors(str(row["local_path"]), n_colors=5) if row.get("local_path") else []
            if palette:
                p_hex = palette[0]["hex"]
                comp = [p["hex"] for p in recommend_complementary_colors(p_hex)["pairings"]]
                upsert_ai_feature(
                    int(selected_id),
                    dominant_colors=palette,
                    primary_hex=p_hex,
                    complementary_hex=comp,
                )
            vec = emb[id_to_idx[int(selected_id)]] if int(selected_id) in id_to_idx else None
            enrich_product_caption_and_hashtags(
                row, image_embedding=vec, dominant_colors=palette, run_blip=True
            )
        clear_all_app_caches()
        st.rerun()

    st.divider()
    st.markdown("#### BLIP image caption")
    if row.get("blip_caption"):
        st.info(str(row["blip_caption"]), icon=":material/chat:")
    else:
        st.caption(f"Status: `{row.get('caption_status', 'pending')}`. Click the button above to generate a live BLIP caption.")

    st.markdown("#### Dominant colour palette (HEX)")
    palette_data = json.loads(row["dominant_colors_json"]) if row.get("dominant_colors_json") else []
    render_color_swatches(palette_data)

    st.markdown("#### FashionCLIP zero-shot style attributes")
    if int(selected_id) in id_to_idx:
        attrs = get_fashionclip().zero_shot_style_attributes(emb[id_to_idx[int(selected_id)]], top_k=4)
        st.markdown(" · ".join(f"`{a}` ({s:.2f})" for a, s in attrs))
    else:
        st.caption("No FashionCLIP embedding cached for this product yet.")

    st.markdown("#### Generated fashion hashtags")
    tags = json.loads(row["hashtags_json"]) if row.get("hashtags_json") else []
    render_hashtag_chips(tags)
