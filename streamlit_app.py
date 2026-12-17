"""STYLE WEAVER — Complete Free Local AI Fashion Platform entrypoint."""

from __future__ import annotations

import streamlit as st

from src.config import AppConfig, ensure_directories
from src.database import init_db
from src.ui_helpers import clear_all_app_caches, get_catalog_cached, inject_custom_css

ensure_directories()
init_db()

if "selected_product_id" not in st.session_state:
    st.session_state["selected_product_id"] = None

inject_custom_css()

pages = {
    "Overview": [
        st.Page(
            "app_pages/01_home.py",
            title="Home dashboard",
            icon=":material/home:",
            default=True,
            help="Catalog overview, image coverage, AI enrichment status, and dataset timeline.",
        ),
    ],
    "Visual & AI Search": [
        st.Page(
            "app_pages/02_ai_search.py",
            title="AI fashion search",
            icon=":material/search:",
            help="Natural-language text-to-image search powered by local FashionCLIP and FAISS.",
        ),
        st.Page(
            "app_pages/03_image_search.py",
            title="Image upload search",
            icon=":material/image_search:",
            help="Upload any fashion image to retrieve visually similar catalog items.",
        ),
        st.Page(
            "app_pages/04_product_intelligence.py",
            title="Product intelligence",
            icon=":material/auto_awesome:",
            help="Inspect BLIP captions, dominant HEX palettes, FashionCLIP tags, and hashtags.",
        ),
    ],
    "Colour & Design Discovery": [
        st.Page(
            "app_pages/05_color_intelligence.py",
            title="Colour intelligence",
            icon=":material/palette:",
            help="Extract dominant colour palettes, HEX codes, and complementary colour pairings.",
        ),
        st.Page(
            "app_pages/06_alt_color_discovery.py",
            title="Alternative colour discovery",
            icon=":material/invert_colors:",
            help="Discover similar silhouettes in alternative colourways and matching patterns.",
        ),
    ],
    "Trends, Forecasting & Recommendations": [
        st.Page(
            "app_pages/08_forecasting.py",
            title="Forecasting & trending palettes",
            icon=":material/query_stats:",
            help="Trending colour palettes and chronological trend forecasting with MAE/RMSE validation.",
        ),
        st.Page(
            "app_pages/09_recommendations.py",
            title="Recommendation engine",
            icon=":material/recommend:",
            help="Predict product trends, customize with trending colour palettes, and get multi-signal recommendations.",
        ),
    ],
}

current_page = st.navigation(pages, position="sidebar")

with st.sidebar:
    cfg = AppConfig()
    df_meta = get_catalog_cached()
    st.divider()
    st.caption(f"Compute: `{cfg.device.upper()}` · Local free inference")
    valid_imgs = int((df_meta["image_status"] == "valid").sum()) if not df_meta.empty else 0
    embedded = int((df_meta["has_embedding"] == 1).sum()) if not df_meta.empty else 0
    st.caption(f"Catalog: {len(df_meta):,} items · Images: {valid_imgs:,} · Embedded: {embedded:,}")
    if st.button("Refresh data cache", icon=":material/refresh:", width="stretch"):
        clear_all_app_caches()
        st.rerun()

st.title(current_page.title, icon=current_page.icon, anchor=False)
current_page.run()
