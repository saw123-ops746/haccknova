"""Page 6: Alternative Colour Discovery & Similar Pattern Retrieval."""

from __future__ import annotations

import streamlit as st

from src.color_engine import find_alternative_color_products
from src.embeddings_search import search_by_vector
from src.ui_helpers import (
    get_catalog_cached,
    get_square_thumbnail,
    get_vector_store_cached,
    render_product_card,
)

df = get_catalog_cached()
emb, pids, faiss_idx = get_vector_store_cached()
id_to_idx = {pid: i for i, pid in enumerate(pids)}

st.caption("Find similar silhouettes in alternative colours and discover matching visual patterns via FashionCLIP.")

if df.empty:
    st.error("Catalog is empty.")
    st.stop()

valid = df[df["image_status"] == "valid"]
pool = valid if not valid.empty else df

c1, c2, c3 = st.columns([2.4, 1.2, 0.8], vertical_alignment="bottom")
with c1:
    sel_id = st.selectbox(
        "Reference product",
        options=pool["id"].tolist(),
        format_func=lambda x: f"#{x} — {pool.loc[pool['id'] == x, 'productDisplayName'].iloc[0]} ({pool.loc[pool['id'] == x, 'baseColour'].iloc[0]})",
        key="alt_color_ref_id",
    )
with c2:
    all_colors = ["Any"] + sorted(df["baseColour"].unique().tolist())
    target_color = st.selectbox("Desired alternative colour", all_colors, key="alt_color_target")
with c3:
    top_k = st.number_input("Max results", min_value=4, max_value=16, value=8, step=4, key="alt_color_topk")

ref_row = df[df["id"] == sel_id].iloc[0]

visual_scores: dict[int, float] = {}
if int(sel_id) in id_to_idx and emb.shape[0] == len(pids):
    pairs = search_by_vector(
        emb[id_to_idx[int(sel_id)]],
        embeddings=emb,
        product_ids=pids,
        top_k=len(pids),
        faiss_index=faiss_idx,
    )
    visual_scores = {pid: sc for pid, sc in pairs if pid != int(sel_id)}

ref_col, info_col = st.columns([1, 2.5])
with ref_col:
    thumb = get_square_thumbnail(ref_row.get("local_path"), size=(240, 240), fallback_url=ref_row.get("link"))
    if thumb is not None:
        st.image(thumb, width="stretch", alt=str(ref_row["productDisplayName"]))
with info_col:
    st.subheader(str(ref_row["productDisplayName"]))
    st.markdown(
        f"**Original colour:** `{ref_row['baseColour']}` · **Article:** `{ref_row['articleType']}` · "
        f"**Subcategory:** `{ref_row['subCategory']}` · **Gender:** `{ref_row['gender']}`"
    )
    st.caption(
        "Visual embeddings enabled for pattern & silhouette ranking."
        if visual_scores
        else "Using metadata matching (build FashionCLIP embeddings in Model monitoring for visual pattern ranking)."
    )

tab_alt, tab_pat = st.tabs(["Alternative colourways", "Similar patterns (visual)"], on_change="rerun")

if tab_alt.open:
    with tab_alt:
        alt_df = find_alternative_color_products(
            ref_row,
            df,
            visual_scores=visual_scores,
            target_color=target_color,
            top_k=int(top_k),
        )
        if alt_df.empty:
            st.info("No alternative colour products matched those filters.")
        else:
            with st.grid(4, gap="medium"):
                for _, r in alt_df.iterrows():
                    render_product_card(
                        r,
                        key_prefix="altc",
                        score_label=f"Score {r['similarity_score']:.2f}",
                        reason_text=f"Colour: {r['baseColour']} (vs {ref_row['baseColour']})",
                    )

if tab_pat.open:
    with tab_pat:
        if not visual_scores:
            st.warning("FashionCLIP embeddings are required for visual pattern similarity.")
        else:
            pat_ids = sorted(visual_scores.items(), key=lambda x: -x[1])[: int(top_k)]
            lookup = df.set_index("id")
            with st.grid(4, gap="medium"):
                for pid, sc in pat_ids:
                    if pid in lookup.index:
                        r = lookup.loc[pid].copy()
                        r["id"] = pid
                        render_product_card(
                            r,
                            key_prefix="pat",
                            score_label=f"Pattern {sc:.3f}",
                            reason_text="Ranked by FashionCLIP visual embedding cosine similarity",
                        )
