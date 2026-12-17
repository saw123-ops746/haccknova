"""BLIP captioning + FashionCLIP attribute fusion -> deduplicated fashion hashtags."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.ai_models import get_blip_captioner, get_fashionclip
from src.config import DB_PATH
from src.database import log_agent_event, upsert_ai_feature

STOPWORDS = {
    "a",
    "an",
    "the",
    "of",
    "with",
    "and",
    "or",
    "in",
    "on",
    "for",
    "to",
    "is",
    "are",
    "this",
    "that",
    "photo",
    "picture",
    "image",
    "product",
    "fashion",
    "white",
    "background",
    "pair",
    "isolated",
    "unknown",
    "undefined",
}

SPAM_TERMS = {"sale", "discount", "buynow", "cheap", "free", "promo", "click", "followme", "viral"}


def _clean_token_to_hashtag(text: str) -> str | None:
    cleaned = re.sub(r"[^a-zA-Z0-9]+", "", str(text).strip().lower())
    if len(cleaned) < 3 or len(cleaned) > 28:
        return None
    if cleaned in STOPWORDS or cleaned in SPAM_TERMS:
        return None
    if cleaned.isdigit():
        return None
    return f"#{cleaned}"


def generate_hashtags(
    product_row: pd.Series | dict[str, Any],
    blip_caption: str | None = None,
    clip_attributes: list[tuple[str, float]] | None = None,
    dominant_color_names: list[str] | None = None,
    max_tags: int = 12,
) -> list[str]:
    """Fuse metadata, BLIP caption keywords, and FashionCLIP attributes into clean hashtags."""
    candidates: list[str] = []

    meta_fields = [
        product_row.get("articleType"),
        product_row.get("subCategory"),
        product_row.get("masterCategory"),
        product_row.get("baseColour"),
        product_row.get("gender"),
        product_row.get("usage"),
        product_row.get("season"),
    ]
    for val in meta_fields:
        if val and str(val).lower() != "unknown":
            # Compound tag + individual words
            tag = _clean_token_to_hashtag(str(val))
            if tag:
                candidates.append(tag)

    # Extract brand/title tokens (e.g. Nike, Puma, Kurta, Sneakers)
    title = str(product_row.get("productDisplayName", ""))
    for word in re.findall(r"[A-Za-z]{3,}", title):
        tag = _clean_token_to_hashtag(word)
        if tag:
            candidates.append(tag)

    # Add FashionCLIP zero-shot visual attributes above minimal confidence
    if clip_attributes:
        for attr, score in clip_attributes:
            if score >= 0.18:
                tag = _clean_token_to_hashtag(attr)
                if tag:
                    candidates.append(tag)

    # Add BLIP caption descriptive tokens
    if blip_caption:
        for word in re.findall(r"[A-Za-z]{3,}", blip_caption):
            tag = _clean_token_to_hashtag(word)
            if tag:
                candidates.append(tag)

    # Add extracted dominant palette colour names
    if dominant_color_names:
        for cname in dominant_color_names[:2]:
            tag = _clean_token_to_hashtag(cname)
            if tag:
                candidates.append(tag)

    # Deduplicate preserving priority order
    seen: set[str] = set()
    final_tags: list[str] = []
    for t in candidates:
        if t not in seen:
            seen.add(t)
            final_tags.append(t)
        if len(final_tags) >= max_tags:
            break
    return final_tags


def enrich_product_caption_and_hashtags(
    product_row: pd.Series,
    image_embedding: np.ndarray | None = None,
    dominant_colors: list[dict[str, Any]] | None = None,
    run_blip: bool = True,
    db_path: Path | str = DB_PATH,
) -> dict[str, Any]:
    """Run BLIP captioning + FashionCLIP attribute fusion for one product and cache to SQLite."""
    pid = int(product_row["id"])
    local_path = product_row.get("local_path")

    caption: str | None = product_row.get("blip_caption")
    caption_status = str(product_row.get("caption_status") or "pending")
    err_msg: str | None = None

    if run_blip and (not caption or caption_status != "success"):
        if local_path and Path(str(local_path)).exists():
            blip = get_blip_captioner()
            caption, err_msg = blip.generate_caption(str(local_path))
            caption_status = "success" if caption else "failed"
            if err_msg:
                log_agent_event(
                    "CaptioningAgent",
                    "ERROR",
                    f"BLIP caption failed for id={pid}: {err_msg}",
                    product_id=pid,
                    db_path=db_path,
                )
        else:
            caption_status = "no_image"

    clip_attrs: list[tuple[str, float]] = []
    if image_embedding is not None and image_embedding.size > 0:
        try:
            clip_attrs = get_fashionclip().zero_shot_style_attributes(image_embedding, top_k=3)
        except Exception as exc:
            log_agent_event(
                "CaptioningAgent",
                "WARNING",
                f"FashionCLIP attribute scoring skipped for id={pid}: {exc}",
                product_id=pid,
                db_path=db_path,
            )

    color_names = [c["name"] for c in (dominant_colors or []) if "name" in c]
    hashtags = generate_hashtags(
        product_row,
        blip_caption=caption,
        clip_attributes=clip_attrs,
        dominant_color_names=color_names,
    )

    upsert_ai_feature(
        pid,
        blip_caption=caption,
        caption_status=caption_status,
        hashtags=hashtags,
        db_path=db_path,
    )
    return {
        "product_id": pid,
        "caption": caption,
        "caption_status": caption_status,
        "error": err_msg,
        "clip_attributes": clip_attrs,
        "hashtags": hashtags,
    }
