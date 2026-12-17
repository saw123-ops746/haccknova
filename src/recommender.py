"""Multi-signal fashion recommendation engine with human-readable explanations."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.color_engine import color_distance_hex, find_alternative_color_products
from src.embeddings_search import search_by_vector

# Complementary outfit / styling category map
COMPLEMENTARY_CATEGORY_MAP: dict[str, list[str]] = {
    "Topwear": ["Bottomwear", "Shoes", "Bags", "Watches", "Belts", "Scarves"],
    "Bottomwear": ["Topwear", "Shoes", "Belts", "Bags", "Socks"],
    "Dress": ["Shoes", "Bags", "Jewellery", "Heels", "Flats", "Clutches"],
    "Saree": ["Jewellery", "Bags", "Heels", "Clutches", "Flats"],
    "Apparel Set": ["Shoes", "Jewellery", "Bags", "Dupatta"],
    "Shoes": ["Topwear", "Bottomwear", "Socks", "Bags", "Watches"],
    "Sandal": ["Topwear", "Bottomwear", "Dress", "Bags", "Sunglasses"],
    "Flip Flops": ["Shorts", "Tshirts", "Sunglasses", "Water Bottle", "Bags"],
    "Bags": ["Topwear", "Dress", "Shoes", "Wallets", "Sunglasses"],
    "Watches": ["Shirts", "Formal Shoes", "Belts", "Ties", "Cufflinks"],
    "Jewellery": ["Dress", "Kurtas", "Saree", "Bags", "Heels"],
    "Innerwear": ["Loungewear and Nightwear", "Bottomwear", "Topwear"],
    "Loungewear and Nightwear": ["Flip Flops", "Innerwear"],
}


def compute_historical_trend_support(catalog_df: pd.DataFrame) -> dict[tuple[str, str], float]:
    """Score (articleType, baseColour) pairs by historical prevalence and recent momentum."""
    if catalog_df.empty:
        return {}
    periods = sorted(catalog_df["period_sort_key"].unique().tolist())
    recent_cutoff = periods[max(0, len(periods) - 4)]
    recent_df = catalog_df[catalog_df["period_sort_key"] >= recent_cutoff]

    overall_counts = catalog_df.groupby(["articleType", "baseColour"]).size()
    recent_counts = recent_df.groupby(["articleType", "baseColour"]).size()

    max_overall = max(1, int(overall_counts.max()))
    max_recent = max(1, int(recent_counts.max())) if not recent_counts.empty else 1

    support: dict[tuple[str, str], float] = {}
    for key, cnt in overall_counts.items():
        rec_cnt = int(recent_counts.get(key, 0))
        score = 0.5 * (float(cnt) / max_overall) + 0.5 * (float(rec_cnt) / max_recent)
        support[(str(key[0]), str(key[1]))] = round(min(1.0, score), 4)
    return support


def generate_recommendations(
    target_product: pd.Series,
    catalog_df: pd.DataFrame,
    embeddings: np.ndarray,
    product_ids: list[int],
    faiss_index: Any = None,
    top_k: int = 6,
) -> dict[str, pd.DataFrame]:
    """Generate 6 recommendation views with explicit rationale explanations."""
    pid = int(target_product["id"])
    id_to_pos = {int(p): idx for idx, p in enumerate(product_ids)}
    trend_support = compute_historical_trend_support(catalog_df)

    # Compute visual similarity scores against entire embedded catalog if available
    visual_scores: dict[int, float] = {}
    if pid in id_to_pos and embeddings.shape[0] == len(product_ids):
        q_vec = embeddings[id_to_pos[pid]]
        pairs = search_by_vector(
            q_vec,
            embeddings=embeddings,
            product_ids=product_ids,
            top_k=len(product_ids),
            faiss_index=faiss_index,
        )
        visual_scores = {p: sc for p, sc in pairs if p != pid}

    pool = catalog_df[catalog_df["id"] != pid].copy()
    if pool.empty:
        return {k: pd.DataFrame() for k in [
            "similar_products",
            "alternative_colors",
            "similar_designs",
            "complementary_categories",
            "seasonal_products",
            "trend_supported",
        ]}

    pool["visual_sim"] = pool["id"].map(lambda x: float(visual_scores.get(int(x), 0.0)))
    pool["same_article"] = (pool["articleType"] == target_product["articleType"]).astype(float)
    pool["same_sub"] = (pool["subCategory"] == target_product["subCategory"]).astype(float)
    pool["same_gender"] = (
        (pool["gender"] == target_product["gender"]) | (pool["gender"] == "Unisex")
    ).astype(float)
    pool["same_usage"] = (pool["usage"] == target_product["usage"]).astype(float)
    pool["same_season"] = (pool["season"] == target_product["season"]).astype(float)
    pool["trend_score"] = [
        trend_support.get((str(a), str(c)), 0.0)
        for a, c in zip(pool["articleType"], pool["baseColour"])
    ]

    target_hex = target_product.get("primary_hex")

    def _colour_sim(row: pd.Series) -> float:
        other_hex = row.get("primary_hex")
        if pd.notna(target_hex) and pd.notna(other_hex) and target_hex and other_hex:
            dist = color_distance_hex(str(target_hex), str(other_hex))
            return max(0.0, 1.0 - dist / 441.67)
        return 1.0 if str(row["baseColour"]).lower() == str(target_product["baseColour"]).lower() else 0.2

    pool["color_sim"] = pool.apply(_colour_sim, axis=1)

    # 1. Similar Products (multi-signal blend)
    sim_df = pool.copy()
    sim_df["rec_score"] = (
        0.45 * sim_df["visual_sim"]
        + 0.25 * sim_df["same_article"]
        + 0.10 * sim_df["same_sub"]
        + 0.10 * sim_df["color_sim"]
        + 0.05 * sim_df["same_gender"]
        + 0.05 * sim_df["trend_score"]
    )
    sim_df["reason"] = sim_df.apply(
        lambda r: (
            f"Visual match {r['visual_sim']:.2f} | "
            f"{'Same ' + str(r['articleType']) if r['same_article'] else 'Related ' + str(r['subCategory'])} | "
            f"Colour alignment {r['color_sim']:.2f}"
        ),
        axis=1,
    )
    similar_products = sim_df.sort_values("rec_score", ascending=False).head(top_k).reset_index(drop=True)

    # 2. Alternative Colours
    alt_colors = find_alternative_color_products(
        target_product,
        catalog_df,
        visual_scores=visual_scores,
        top_k=top_k,
    )
    if not alt_colors.empty:
        alt_colors["rec_score"] = alt_colors["similarity_score"]
        alt_colors["reason"] = alt_colors.apply(
            lambda r: f"Alternative colour ({r['baseColour']} vs {target_product['baseColour']}) in {r['articleType']}",
            axis=1,
        )

    # 3. Similar Designs / Patterns (pure visual embedding similarity)
    design_df = pool[pool["visual_sim"] > 0].copy()
    if design_df.empty:
        design_df = pool[pool["same_sub"] > 0].copy()
        design_df["rec_score"] = design_df["same_article"] * 0.7 + design_df["same_usage"] * 0.3
        design_df["reason"] = "Metadata design match (run FashionCLIP embeddings for visual pattern similarity)"
    else:
        design_df["rec_score"] = 0.8 * design_df["visual_sim"] + 0.2 * design_df["same_sub"]
        design_df["reason"] = design_df.apply(
            lambda r: f"Pattern & silhouette similarity ({r['visual_sim']:.2f}) via FashionCLIP",
            axis=1,
        )
    similar_designs = design_df.sort_values("rec_score", ascending=False).head(top_k).reset_index(drop=True)

    # 4. Complementary Categories (outfit pairing)
    sub_cat = str(target_product["subCategory"])
    art_cat = str(target_product["articleType"])
    comp_targets = COMPLEMENTARY_CATEGORY_MAP.get(sub_cat) or COMPLEMENTARY_CATEGORY_MAP.get(art_cat) or ["Shoes", "Bags", "Watches"]
    comp_df = pool[
        (pool["subCategory"].isin(comp_targets) | pool["articleType"].isin(comp_targets))
        & (pool["same_gender"] > 0)
    ].copy()
    if comp_df.empty:
        comp_df = pool[pool["masterCategory"] != target_product["masterCategory"]].copy()
    comp_df["rec_score"] = (
        0.35 * comp_df["same_usage"]
        + 0.25 * comp_df["same_season"]
        + 0.20 * comp_df["color_sim"]
        + 0.20 * comp_df["trend_score"]
    )
    comp_df["reason"] = comp_df.apply(
        lambda r: f"Pairs {r['articleType']} with {target_product['articleType']} for {target_product['usage']} ({target_product['season']})",
        axis=1,
    )
    complementary_categories = comp_df.sort_values("rec_score", ascending=False).head(top_k).reset_index(drop=True)

    # 5. Seasonal Products
    seas_df = pool[pool["season"] == target_product["season"]].copy()
    seas_df["rec_score"] = (
        0.40 * seas_df["visual_sim"]
        + 0.30 * seas_df["same_sub"]
        + 0.15 * seas_df["same_gender"]
        + 0.15 * seas_df["trend_score"]
    )
    seas_df["reason"] = seas_df.apply(
        lambda r: f"Matched to {target_product['season']} season ({r['period']}) & {r['subCategory']}",
        axis=1,
    )
    seasonal_products = seas_df.sort_values("rec_score", ascending=False).head(top_k).reset_index(drop=True)

    # 6. Trend-Supported Products
    trend_df = pool[(pool["same_sub"] > 0) | (pool["same_article"] > 0)].copy()
    if trend_df.empty:
        trend_df = pool.copy()
    trend_df["rec_score"] = 0.65 * trend_df["trend_score"] + 0.35 * trend_df["visual_sim"]
    trend_df["reason"] = trend_df.apply(
        lambda r: f"High historical trend support ({r['trend_score']:.2f}) in {r['articleType']} · {r['baseColour']}",
        axis=1,
    )
    trend_supported = trend_df.sort_values("rec_score", ascending=False).head(top_k).reset_index(drop=True)

    return {
        "similar_products": similar_products,
        "alternative_colors": alt_colors,
        "similar_designs": similar_designs,
        "complementary_categories": complementary_categories,
        "seasonal_products": seasonal_products,
        "trend_supported": trend_supported,
    }
