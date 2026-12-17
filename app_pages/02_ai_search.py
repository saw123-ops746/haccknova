"""Page 2: AI Fashion Search — FashionCLIP natural-language text-to-image retrieval."""

from __future__ import annotations

import streamlit as st

from src.embeddings_search import text_to_image_search
from src.ui_helpers import get_catalog_cached, get_vector_store_cached, render_product_card

df = get_catalog_cached()
emb, pids, faiss_idx = get_vector_store_cached()

st.caption("Search real catalog products using natural language descriptions encoded by local FashionCLIP.")

if emb.shape[0] == 0:
    st.warning("No FashionCLIP embeddings cached yet. Open **Model monitoring** to download images and build embeddings.")
    st.stop()

with st.form("ai_text_search_form"):
    c1, c2 = st.columns([4, 1], vertical_alignment="bottom")
    with c1:
        query = st.text_input(
            "Fashion search query",
            value="red running sports shoes",
            placeholder="e.g., navy blue formal shirt, ethnic printed kurta, black leather handbag",
            key="ai_search_query",
        )
    with c2:
        top_k = st.number_input("Results", min_value=4, max_value=24, value=8, step=4, key="ai_search_topk")

    f1, f2, f3 = st.columns(3)
    with f1:
        gender_filter = st.selectbox("Gender filter", ["All"] + sorted(df["gender"].unique().tolist()), key="ai_search_gender")
    with f2:
        cat_filter = st.selectbox("Master category", ["All"] + sorted(df["masterCategory"].unique().tolist()), key="ai_search_cat")
    with f3:
        usage_filter = st.selectbox("Usage", ["All"] + sorted(df["usage"].unique().tolist()), key="ai_search_usage")

    submitted = st.form_submit_button("Search with FashionCLIP", type="primary", icon=":material/search:")

if submitted or "ai_search_last_results" not in st.session_state:
    sub = df.copy()
    if gender_filter != "All":
        sub = sub[sub["gender"] == gender_filter]
    if cat_filter != "All":
        sub = sub[sub["masterCategory"] == cat_filter]
    if usage_filter != "All":
        sub = sub[sub["usage"] == usage_filter]

    allowed = set(sub["id"].astype(int).tolist())
    if not query.strip():
        st.warning("Enter a descriptive search query.")
    elif not allowed:
        st.info("No products match the metadata filters.")
    else:
        with st.spinner("Encoding query with local FashionCLIP and searching FAISS index..."):
            results, latency = text_to_image_search(
                query.strip(),
                embeddings=emb,
                product_ids=pids,
                top_k=int(top_k),
                faiss_index=faiss_idx,
                allowed_ids=allowed,
            )
        st.session_state["ai_search_last_results"] = (results, latency, query.strip())

if "ai_search_last_results" in st.session_state:
    results, latency, last_q = st.session_state["ai_search_last_results"]
    st.success(f"Found {len(results)} matches for '{last_q}' in {latency:.3f}s (vector index size: {len(pids):,}).")
    lookup = df.set_index("id")
    with st.grid(4, gap="medium"):
        for pid, score in results:
            if pid in lookup.index:
                row = lookup.loc[pid].copy()
                row["id"] = pid
                render_product_card(row, key_prefix="tis", score_label=f"Cosine {score:.3f}")
