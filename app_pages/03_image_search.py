"""Page 3: Image Upload Search — visual similarity search from uploaded or sample images."""

from __future__ import annotations

from pathlib import Path

import streamlit as st
from PIL import Image

from src.ai_models import get_fashionclip
from src.color_engine import extract_dominant_colors
from src.embeddings_search import image_to_image_search
from src.ui_helpers import (
    get_catalog_cached,
    get_square_thumbnail,
    get_vector_store_cached,
    render_color_swatches,
    render_product_card,
)

df = get_catalog_cached()
emb, pids, faiss_idx = get_vector_store_cached()

st.caption("Upload an outfit or product image to find visually similar catalog items using FashionCLIP + FAISS.")

if emb.shape[0] == 0:
    st.warning("No FashionCLIP embeddings cached yet. Run `python run_pipeline.py` to build the vector index.")
    st.stop()

col_up, col_cfg = st.columns([2, 1])
with col_up:
    uploaded = st.file_uploader(
        "Upload a fashion image (JPG, PNG, WEBP)",
        type=["jpg", "jpeg", "png", "webp"],
        key="img_search_upload",
    )
with col_cfg:
    top_k = st.slider("Top visual matches", min_value=4, max_value=20, value=8, step=4, key="img_search_topk")
    cat_filter = st.selectbox(
        "Restrict to category",
        ["All"] + sorted(df["masterCategory"].unique().tolist()),
        key="img_search_cat",
    )

# Also allow picking a catalog product image for quick visual search when no file is uploaded
valid_df = df[(df["image_status"] == "valid") & df["local_path"].notna()]
query_img: Image.Image | None = None
source_label = ""
temp_color_palette = []

if uploaded is not None:
    try:
        query_img = Image.open(uploaded).convert("RGB")
        source_label = f"Uploaded image: {uploaded.name}"
    except Exception as exc:
        st.error(f"Could not decode uploaded image: {exc}")
elif not valid_df.empty:
    sample_opts = valid_df.head(50)
    chosen_id = st.selectbox(
        "Or test image-to-image search with a catalog product",
        options=sample_opts["id"].tolist(),
        format_func=lambda x: f"{x} — {sample_opts.loc[sample_opts['id'] == x, 'productDisplayName'].iloc[0]}",
        key="img_search_sample_id",
    )
    sample_row = sample_opts[sample_opts["id"] == chosen_id].iloc[0]
    query_img = get_square_thumbnail(
        sample_row.get("local_path"),
        size=(320, 320),
        fallback_url=sample_row.get("link"),
    )
    if query_img is not None:
        source_label = f"Sample product #{chosen_id}: {sample_row['productDisplayName']}"
        if sample_row.get("local_path") and Path(str(sample_row["local_path"])).exists():
            temp_color_palette = extract_dominant_colors(str(sample_row["local_path"]), n_colors=4)
    else:
        st.error("Failed to load sample image from local cache or remote URL.")

if query_img is not None:
    left, right = st.columns([1, 2])
    with left:
        st.image(query_img, width="stretch", alt=source_label)
    with right:
        st.markdown(f"**Query source:** {source_label}")
        if temp_color_palette:
            render_color_swatches(temp_color_palette)
        allowed = (
            set(df[df["masterCategory"] == cat_filter]["id"].astype(int).tolist())
            if cat_filter != "All"
            else None
        )
        with st.spinner("Computing FashionCLIP visual embedding & querying FAISS..."):
            matches, q_vec, latency = image_to_image_search(
                query_img,
                embeddings=emb,
                product_ids=pids,
                top_k=int(top_k),
                faiss_index=faiss_idx,
                allowed_ids=allowed,
            )
            attrs = get_fashionclip().zero_shot_style_attributes(q_vec, top_k=3)
        st.caption(f"Search latency: {latency:.3f}s")
        st.markdown("**Predicted visual attributes (FashionCLIP zero-shot):**")
        for attr, sc in attrs:
            st.markdown(f"- `{attr}` (similarity `{sc:.3f}`)")

    st.subheader("Visually similar catalog products")
    lookup = df.set_index("id")
    with st.grid(4, gap="medium"):
        for pid, score in matches:
            if pid in lookup.index:
                row = lookup.loc[pid].copy()
                row["id"] = pid
                render_product_card(row, key_prefix="i2i", score_label=f"Visual {score:.3f}")
