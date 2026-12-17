"""Page 10: Model Monitoring, K-Means Clustering & Agentic Pipeline Orchestrator."""

from __future__ import annotations

import plotly.express as px
import streamlit as st

from src.agents import StyleWeaverOrchestrator
from src.clustering import evaluate_k_range
from src.config import AppConfig
from src.database import load_agent_logs, load_model_metrics, load_pipeline_runs
from src.ui_helpers import (
    clear_all_app_caches,
    get_catalog_cached,
    get_vector_store_cached,
    load_cluster_summary,
    render_product_card,
    style_plotly_fig,
)

cfg = AppConfig()
df = get_catalog_cached()
emb, pids, faiss_idx = get_vector_store_cached()
orch = StyleWeaverOrchestrator()

st.caption(f"Local compute: `{cfg.device.upper()}` · FashionCLIP: `{cfg.fashionclip_model_id}` · BLIP: `{cfg.blip_model_id}`")

tab_pipe, tab_cluster, tab_logs = st.tabs(
    ["Agentic pipeline control", "K-Means clustering & Silhouette", "Logs & model metrics"],
    on_change="rerun",
)

if tab_pipe.open:
    with tab_pipe:
        st.subheader("Execute local free AI agents")
        c1, c2, c3 = st.columns(3)
        with c1:
            max_imgs = st.number_input("Max images to validate/download", min_value=50, max_value=3000, value=300, step=50, key="mon_max_imgs")
        with c2:
            max_colors = st.number_input("Max products for colour K-Means", min_value=20, max_value=3000, value=200, step=20, key="mon_max_colors")
        with c3:
            max_caps = st.number_input("Max products for BLIP captions", min_value=5, max_value=500, value=25, step=5, key="mon_max_caps")

        b1, b2, b3, b4, b5 = st.columns(5)
        if b1.button("1. DataPrep", width="stretch", key="btn_dataprep"):
            with st.spinner("Running DataPrepAgent..."):
                res = orch.run_data_prep()
            clear_all_app_caches()
            st.success(f"DataPrep finished: {res}")

        if b2.button("2. Images", width="stretch", key="btn_images"):
            with st.spinner("Downloading & validating images..."):
                res = orch.run_image_validation(download_missing=True, max_items=int(max_imgs))
            clear_all_app_caches()
            st.success(f"ImageValidation finished: {res}")

        if b3.button("3. FashionCLIP", width="stretch", key="btn_clip"):
            with st.spinner("Encoding local FashionCLIP embeddings & FAISS index..."):
                res = orch.run_embeddings()
            clear_all_app_caches()
            st.success(f"EmbeddingAgent finished: {res}")

        if b4.button("4. Colours", width="stretch", key="btn_colors"):
            with st.spinner("Extracting dominant HEX palettes..."):
                res = orch.run_color_extraction(max_items=int(max_colors), resume=True)
            clear_all_app_caches()
            st.success(f"ColorAgent finished: {res}")

        if b5.button("5. BLIP Captions", width="stretch", key="btn_blip"):
            with st.spinner("Generating local BLIP captions & hashtags..."):
                res = orch.run_captioning(max_items=int(max_caps), resume=True)
            clear_all_app_caches()
            st.success(f"CaptioningAgent finished: {res}")

        st.divider()
        st.subheader("Recent pipeline runs")
        runs_df = load_pipeline_runs(limit=25)
        if runs_df.empty:
            st.info("No pipeline runs logged yet.")
        else:
            st.dataframe(runs_df, width="stretch", hide_index=True, alt="Recent agent pipeline executions")

if tab_cluster.open:
    with tab_cluster:
        if emb.shape[0] < 10:
            st.warning("Need at least 10 FashionCLIP embeddings to train K-Means clustering.")
        else:
            k_col, btn_col1, btn_col2 = st.columns([1.2, 1, 1], vertical_alignment="bottom")
            with k_col:
                k_val = st.slider("Number of clusters (K)", min_value=3, max_value=14, value=8, key="mon_k_val")
            with btn_col1:
                if st.button("Train K-Means & assign clusters", type="primary", width="stretch", key="btn_train_km"):
                    with st.spinner("Training K-Means & computing Silhouette score..."):
                        res = orch.run_clustering(n_clusters=int(k_val))
                    clear_all_app_caches()
                    st.success(f"Clustered {res['processed']} items (Silhouette={res['silhouette_score']})")
            with btn_col2:
                if st.button("Evaluate K=4..12 curve", width="stretch", key="btn_eval_k"):
                    with st.spinner("Evaluating Silhouette scores across K=4..12..."):
                        eval_df = evaluate_k_range(emb, [4, 6, 8, 10, 12])
                    st.session_state["k_eval_df"] = eval_df

            if "k_eval_df" in st.session_state and not st.session_state["k_eval_df"].empty:
                ev = st.session_state["k_eval_df"]
                fig_ev = px.line(
                    ev, x="k", y="silhouette", markers=True,
                    labels={"k": "Number of clusters (K)", "silhouette": "Silhouette score (cosine)"},
                )
                st.plotly_chart(style_plotly_fig(fig_ev, height=280), width="stretch", alt="Silhouette score across K")

            clustered = df[df["cluster_id"].notna()].copy()
            summary = load_cluster_summary()
            if not clustered.empty:
                clustered["cluster_label"] = clustered["cluster_id"].astype(int).astype(str)
                fig_pca = px.scatter(
                    clustered,
                    x="pca_x",
                    y="pca_y",
                    color="cluster_label",
                    hover_data=["id", "productDisplayName", "articleType", "baseColour"],
                    labels={"pca_x": "PCA Component 1", "pca_y": "PCA Component 2", "cluster_label": "Cluster"},
                )
                st.plotly_chart(
                    style_plotly_fig(fig_pca, height=430),
                    width="stretch",
                    alt="2D PCA projection of FashionCLIP clusters",
                )

                if summary and summary.get("clusters"):
                    st.markdown(f"**Silhouette score:** `{summary['silhouette_score']}` · **Clusters:** `{summary['n_clusters']}`")
                    chosen_cid = st.selectbox(
                        "Inspect representative products for cluster",
                        options=[c["cluster_id"] for c in summary["clusters"]],
                        format_func=lambda cid: next(c["label"] + f" (n={c['size']})" for c in summary["clusters"] if c["cluster_id"] == cid),
                        key="mon_rep_cluster",
                    )
                    c_info = next(c for c in summary["clusters"] if c["cluster_id"] == chosen_cid)
                    lookup = df.set_index("id")
                    with st.grid(4, gap="medium"):
                        for rep_id in c_info["representative_ids"][:4]:
                            if rep_id in lookup.index:
                                r = lookup.loc[rep_id].copy()
                                r["id"] = rep_id
                                render_product_card(r, key_prefix="clrep")

if tab_logs.open:
    with tab_logs:
        st.subheader("Model evaluation & inference telemetry")
        metrics_df = load_model_metrics(limit=50)
        if metrics_df.empty:
            st.info("No model metrics recorded yet.")
        else:
            st.dataframe(metrics_df, width="stretch", hide_index=True, alt="Model metrics telemetry")

        st.subheader("Agent execution & error logs")
        logs_df = load_agent_logs(limit=100)
        if logs_df.empty:
            st.info("No agent logs recorded yet.")
        else:
            st.dataframe(logs_df, width="stretch", hide_index=True, alt="Structured agent logs")
