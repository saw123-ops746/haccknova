"""Shared Streamlit UI helpers, custom CSS, caching, Plotly styling, and product cards."""

from __future__ import annotations

import json
from io import BytesIO
from pathlib import Path
from typing import Any
from urllib.parse import quote_plus

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st
from PIL import Image, ImageOps

from src.config import CLUSTER_MODEL_PATH, DB_PATH, IMAGES_DIR, RAW_DATA_PATH
from src.data_pipeline import validate_and_clean_dataset
from src.database import load_catalog_df
from src.embeddings_search import load_embedding_cache, load_or_build_faiss_index


def inject_custom_css() -> None:
    """Inject refined custom CSS for Style Weaver cards, swatches, and hashtag chips."""
    st.html(
        """
        <style>
        .sw-hero {
            padding: 1.35rem 1.6rem;
            border-radius: 14px;
            border: 1px solid rgba(99, 102, 241, 0.28);
            background: linear-gradient(135deg, rgba(79, 70, 229, 0.12), rgba(14, 165, 233, 0.08));
            box-shadow: 0 4px 20px rgba(15, 23, 42, 0.06);
            margin-bottom: 1.1rem;
        }
        .sw-hero h2 {
            margin: 0 0 0.3rem 0;
            font-size: 1.45rem;
            font-weight: 700;
            letter-spacing: -0.01em;
        }
        .sw-hero p {
            margin: 0;
            opacity: 0.9;
            font-size: 0.95rem;
        }
        .sw-swatch-row {
            display: flex;
            flex-wrap: wrap;
            gap: 8px;
            margin: 0.45rem 0 0.7rem 0;
        }
        .sw-swatch-chip {
            display: inline-flex;
            align-items: center;
            gap: 7px;
            padding: 5px 11px;
            border-radius: 999px;
            border: 1px solid rgba(148, 163, 184, 0.35);
            background: rgba(255, 255, 255, 0.04);
            font-size: 0.79rem;
            font-family: 'JetBrains Mono', monospace;
        }
        .sw-swatch-dot {
            width: 14px;
            height: 14px;
            border-radius: 50%;
            border: 1px solid rgba(15, 23, 42, 0.25);
            display: inline-block;
        }
        .sw-tag-wrap {
            display: flex;
            flex-wrap: wrap;
            gap: 6px;
            margin: 0.35rem 0;
        }
        .sw-tag {
            display: inline-block;
            padding: 3px 10px;
            border-radius: 999px;
            background: rgba(79, 70, 229, 0.12);
            border: 1px solid rgba(79, 70, 229, 0.28);
            font-size: 0.78rem;
            font-weight: 500;
        }
        .sw-custom-badge {
            display: inline-block;
            padding: 3px 10px;
            border-radius: 999px;
            background: linear-gradient(90deg, rgba(236, 72, 153, 0.18), rgba(79, 70, 229, 0.18));
            border: 1px solid rgba(236, 72, 153, 0.45);
            font-size: 0.76rem;
            font-weight: 600;
            margin-bottom: 0.35rem;
        }
        </style>
        """
    )


def build_marketplace_links(row: pd.Series | dict[str, Any]) -> tuple[str, str]:
    """Build Amazon & Flipkart search URLs for the product's colour + article type."""
    colour = str(row.get("baseColour", "")).strip()
    article = str(row.get("articleType", "")).strip()
    gender = str(row.get("gender", "")).strip()
    parts = [p for p in (gender, colour, article) if p and p.lower() not in {"unknown", "none", "unisex"}]
    if not parts:
        parts = [str(row.get("productDisplayName", "fashion"))]
    query = quote_plus(" ".join(parts))
    amazon_url = f"https://www.amazon.in/s?k={query}"
    flipkart_url = f"https://www.flipkart.com/search?q={query}"
    return amazon_url, flipkart_url


@st.cache_data(ttl="5m", show_spinner="Loading fashion catalog from SQLite...")
def get_catalog_cached() -> pd.DataFrame:
    """Load catalog from SQLite; bootstrap from raw CSV on first run."""
    df = load_catalog_df(DB_PATH)
    if df.empty and RAW_DATA_PATH.exists():
        validate_and_clean_dataset(RAW_DATA_PATH, db_path=DB_PATH, persist_to_db=True)
        df = load_catalog_df(DB_PATH)
    return df


@st.cache_resource(show_spinner="Loading FashionCLIP vector cache & FAISS index...")
def get_vector_store_cached() -> tuple[np.ndarray, list[int], Any]:
    """Load cached FashionCLIP embeddings and FAISS index."""
    emb, pids = load_embedding_cache()
    idx = load_or_build_faiss_index(emb) if emb.shape[0] > 0 else None
    return emb, pids, idx


def clear_all_app_caches() -> None:
    """Clear Streamlit data and resource caches after pipeline mutations."""
    get_catalog_cached.clear()
    get_vector_store_cached.clear()


def load_cluster_summary() -> dict[str, Any] | None:
    """Read cached K-Means clustering summary if available."""
    if not CLUSTER_MODEL_PATH.exists():
        return None
    try:
        return json.loads(CLUSTER_MODEL_PATH.read_text(encoding="utf-8"))
    except Exception:
        return None


def style_plotly_fig(fig: go.Figure, height: int = 380) -> go.Figure:
    """Apply consistent layout defaults to Plotly figures."""
    fig.update_layout(
        height=height,
        margin=dict(l=20, r=20, t=42, b=24),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


@st.cache_data(ttl="1h", max_entries=500, show_spinner=False)
def _fetch_remote_image_bytes(url: str) -> bytes | None:
    """Fetch and cache product image bytes from remote URL when local file is absent."""
    try:
        resp = requests.get(url, timeout=6)
        if resp.status_code == 200 and resp.content:
            return resp.content
    except Exception:
        pass
    return None


def get_square_thumbnail(
    local_path: str | None,
    size: tuple[int, int] = (260, 260),
    fallback_url: str | None = None,
) -> Image.Image | None:
    """Load a local product image (cross-platform) or fallback to its remote URL."""
    candidates: list[Path] = []
    if local_path:
        p = Path(str(local_path))
        candidates.append(p)
        # Handle Windows-recorded paths when running on Linux/Streamlit Cloud
        fname = str(local_path).replace("\\", "/").split("/")[-1]
        if fname:
            candidates.append(IMAGES_DIR / fname)

    for cand in candidates:
        if cand.exists() and cand.is_file():
            try:
                with Image.open(cand) as im:
                    return ImageOps.pad(im.convert("RGB"), size, color=(255, 255, 255))
            except Exception:
                pass

    if fallback_url and str(fallback_url).startswith(("http://", "https://")):
        raw = _fetch_remote_image_bytes(str(fallback_url))
        if raw:
            try:
                with Image.open(BytesIO(raw)) as im:
                    return ImageOps.pad(im.convert("RGB"), size, color=(255, 255, 255))
            except Exception:
                pass
    return None


def render_color_swatches(colors: list[dict[str, Any]]) -> None:
    """Render dominant HEX colour swatches using styled pill chips."""
    if not colors:
        st.caption("No dominant palette extracted yet for this product.")
        return
    chips = []
    for c in colors:
        hx = str(c.get("hex", "#888888"))
        name = str(c.get("name", ""))
        share = c.get("share")
        pct_txt = f" {int(round(float(share) * 100))}%" if share is not None else ""
        chips.append(
            f'<span class="sw-swatch-chip">'
            f'<span class="sw-swatch-dot" style="background:{hx};"></span>'
            f'{hx} · {name}{pct_txt}</span>'
        )
    st.html(f'<div class="sw-swatch-row">{"".join(chips)}</div>')


def render_hashtag_chips(hashtags: list[str]) -> None:
    """Render clean fashion hashtags as chips."""
    if not hashtags:
        st.caption("No hashtags generated yet.")
        return
    tags_html = "".join(f'<span class="sw-tag">{t}</span>' for t in hashtags)
    st.html(f'<div class="sw-tag-wrap">{tags_html}</div>')


def render_product_card(
    row: pd.Series | dict[str, Any],
    *,
    key_prefix: str,
    score_label: str | None = None,
    reason_text: str | None = None,
    custom_tag: str | None = None,
) -> None:
    """Render a uniform product card with image, metadata, marketplace links, and inspect action."""
    pid = int(row["id"])
    name = str(row.get("productDisplayName", f"Product {pid}"))
    article = str(row.get("articleType", ""))
    colour = str(row.get("baseColour", ""))
    gender = str(row.get("gender", ""))
    period = str(row.get("period", ""))
    local_path = row.get("local_path")
    amazon_url, flipkart_url = build_marketplace_links(row)

    with st.container(border=True, height="stretch"):
        thumb = get_square_thumbnail(local_path, fallback_url=row.get("link"))
        if thumb is not None:
            st.image(thumb, width="stretch", alt=f"{name} ({colour} {article})")
        else:
            st.info("Local image unavailable", icon=":material/image_not_supported:")

        if custom_tag:
            st.html(f'<span class="sw-custom-badge">{custom_tag}</span>')
        st.markdown(f"**{name}**")
        st.caption(f"ID `{pid}` · {gender} · {article} · {colour} · {period}")
        if score_label:
            st.markdown(f":violet-badge[{score_label}]")
        if reason_text:
            st.caption(reason_text)
        st.space("stretch")

        c_amz, c_flp = st.columns(2)
        with c_amz:
            st.link_button("Amazon", amazon_url, width="stretch", icon=":material/shopping_bag:")
        with c_flp:
            st.link_button("Flipkart", flipkart_url, width="stretch", icon=":material/storefront:")

        if st.button(
            "Inspect product",
            key=f"{key_prefix}_inspect_{pid}",
            icon=":material/manage_search:",
            width="stretch",
        ):
            st.session_state["selected_product_id"] = pid
            st.switch_page("app_pages/04_product_intelligence.py")
