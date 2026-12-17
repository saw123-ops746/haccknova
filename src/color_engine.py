"""Colour intelligence: dominant palette extraction, HEX codes, colour theory, and alt-colour discovery."""

from __future__ import annotations

import colorsys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

# Curated fashion colour reference table (name -> RGB)
FASHION_COLOR_PALETTE: dict[str, tuple[int, int, int]] = {
    "Black": (20, 20, 22),
    "Charcoal": (54, 58, 64),
    "Grey": (128, 130, 133),
    "Silver": (192, 196, 200),
    "White": (245, 245, 245),
    "Off White": (238, 234, 224),
    "Cream": (245, 236, 212),
    "Beige": (214, 195, 165),
    "Khaki": (182, 164, 122),
    "Tan": (196, 152, 102),
    "Brown": (120, 76, 44),
    "Coffee Brown": (78, 48, 32),
    "Rust": (175, 72, 36),
    "Maroon": (118, 26, 36),
    "Burgundy": (102, 18, 42),
    "Red": (205, 38, 42),
    "Coral": (235, 105, 88),
    "Orange": (232, 122, 34),
    "Mustard": (212, 160, 36),
    "Yellow": (238, 202, 52),
    "Olive": (104, 118, 62),
    "Green": (46, 132, 72),
    "Sea Green": (66, 158, 136),
    "Teal": (24, 128, 132),
    "Turquoise Blue": (42, 178, 196),
    "Blue": (44, 108, 196),
    "Navy Blue": (28, 46, 92),
    "Purple": (118, 56, 156),
    "Lavender": (176, 152, 210),
    "Magenta": (198, 42, 128),
    "Pink": (232, 132, 168),
    "Peach": (242, 182, 152),
    "Gold": (204, 164, 62),
    "Bronze": (152, 104, 56),
    "Copper": (182, 102, 64),
}


def rgb_to_hex(rgb: tuple[int, int, int] | np.ndarray) -> str:
    """Convert an RGB triplet (0..255) to #RRGGBB hex."""
    r, g, b = [int(np.clip(round(float(v)), 0, 255)) for v in rgb]
    return f"#{r:02X}{g:02X}{b:02X}"


def hex_to_rgb(hex_code: str) -> tuple[int, int, int]:
    """Convert #RRGGBB hex string to an (R, G, B) tuple."""
    cleaned = hex_code.strip().lstrip("#")
    if len(cleaned) != 6:
        return (128, 128, 128)
    return (int(cleaned[0:2], 16), int(cleaned[2:4], 16), int(cleaned[4:6], 16))


def nearest_fashion_color_name(rgb: tuple[int, int, int]) -> str:
    """Map an RGB value to the closest human-readable fashion colour name."""
    target = np.array(rgb, dtype=np.float32)
    best_name = "Grey"
    best_dist = float("inf")
    for name, ref_rgb in FASHION_COLOR_PALETTE.items():
        dist = float(np.linalg.norm(target - np.array(ref_rgb, dtype=np.float32)))
        if dist < best_dist:
            best_dist = dist
            best_name = name
    return best_name


def extract_dominant_colors(
    image_path: str | Path,
    n_colors: int = 5,
    ignore_white_bg: bool = True,
) -> list[dict[str, Any]]:
    """Extract dominant garment/product colours from a real image using K-Means."""
    path = Path(image_path)
    if not path.exists():
        return []
    raw = np.fromfile(str(path), dtype=np.uint8)
    bgr = cv2.imdecode(raw, cv2.IMREAD_COLOR)
    if bgr is None or bgr.size == 0:
        return []

    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    # Resize for fast CPU clustering
    h, w = rgb.shape[:2]
    max_dim = 160
    if max(h, w) > max_dim:
        scale = max_dim / float(max(h, w))
        rgb = cv2.resize(rgb, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)

    pixels = rgb.reshape(-1, 3)

    if ignore_white_bg:
        # Remove near-pure white studio background pixels if sufficient subject pixels remain
        non_white_mask = np.any(pixels < 238, axis=1)
        if int(non_white_mask.sum()) >= max(80, int(0.05 * len(pixels))):
            pixels = pixels[non_white_mask]
        else:
            # Focus on center 60% crop for light-colored products on white backdrop
            ch, cw = rgb.shape[:2]
            y0, y1 = int(ch * 0.2), int(ch * 0.8)
            x0, x1 = int(cw * 0.2), int(cw * 0.8)
            center = rgb[y0:y1, x0:x1].reshape(-1, 3)
            if len(center) > 20:
                pixels = center

    k = min(int(n_colors), max(1, len(np.unique(pixels, axis=0))))
    if k == 1:
        mean_rgb = tuple(int(v) for v in pixels.mean(axis=0))
        return [
            {
                "hex": rgb_to_hex(mean_rgb),
                "rgb": list(mean_rgb),
                "share": 1.0,
                "name": nearest_fashion_color_name(mean_rgb),
            }
        ]

    # Deterministic subsample for speed on large images
    if len(pixels) > 6000:
        step = max(1, len(pixels) // 6000)
        pixels = pixels[::step]

    km = KMeans(n_clusters=k, n_init=5, random_state=42)
    labels = km.fit_predict(pixels.astype(np.float32))
    counts = np.bincount(labels, minlength=k)
    total = float(counts.sum()) or 1.0

    palette: list[dict[str, Any]] = []
    for idx in np.argsort(-counts):
        center = tuple(int(np.clip(round(float(v)), 0, 255)) for v in km.cluster_centers_[idx])
        palette.append(
            {
                "hex": rgb_to_hex(center),
                "rgb": list(center),
                "share": round(float(counts[idx] / total), 4),
                "name": nearest_fashion_color_name(center),
            }
        )
    return palette


def recommend_complementary_colors(hex_code: str) -> dict[str, Any]:
    """Compute complementary, analogous, triadic, and neutral pairings in HSV space."""
    r, g, b = hex_to_rgb(hex_code)
    h, s, v = colorsys.rgb_to_hsv(r / 255.0, g / 255.0, b / 255.0)

    def _hsv_to_entry(hue: float, sat: float, val: float, role: str) -> dict[str, str]:
        rr, gg, bb = colorsys.hsv_to_rgb(hue % 1.0, np.clip(sat, 0.0, 1.0), np.clip(val, 0.0, 1.0))
        rgb_t = (int(round(rr * 255)), int(round(gg * 255)), int(round(bb * 255)))
        hx = rgb_to_hex(rgb_t)
        return {"role": role, "hex": hx, "name": nearest_fashion_color_name(rgb_t)}

    # For near-achromatic colours (black/white/grey), pair with crisp accent + neutral contrast
    if s < 0.14:
        comp_val = 0.85 if v < 0.45 else 0.18
        pairings = [
            _hsv_to_entry(0.60, 0.55, 0.65, "Accent Contrast (Cobalt)"),
            _hsv_to_entry(0.08, 0.45, 0.72, "Warm Earth Accent"),
            _hsv_to_entry(h, 0.04, comp_val, "Tonal Neutral Contrast"),
            _hsv_to_entry(0.95, 0.50, 0.55, "Statement Accent"),
        ]
    else:
        pairings = [
            _hsv_to_entry((h + 0.5) % 1.0, max(0.35, s * 0.85), max(0.35, v), "Complementary"),
            _hsv_to_entry((h + 1 / 12) % 1.0, s * 0.9, v, "Analogous Warm"),
            _hsv_to_entry((h - 1 / 12) % 1.0, s * 0.9, v, "Analogous Cool"),
            _hsv_to_entry((h + 1 / 3) % 1.0, s * 0.75, max(0.4, v * 0.9), "Triadic 1"),
            _hsv_to_entry((h + 2 / 3) % 1.0, s * 0.75, max(0.4, v * 0.9), "Triadic 2"),
        ]

    return {
        "source_hex": hex_code.upper(),
        "source_name": nearest_fashion_color_name((r, g, b)),
        "pairings": pairings,
    }


def color_distance_hex(hex_a: str, hex_b: str) -> float:
    """Compute Euclidean RGB distance between two HEX colours."""
    a = np.array(hex_to_rgb(hex_a), dtype=np.float32)
    b = np.array(hex_to_rgb(hex_b), dtype=np.float32)
    return float(np.linalg.norm(a - b))


def find_alternative_color_products(
    target_product: pd.Series,
    catalog_df: pd.DataFrame,
    visual_scores: dict[int, float] | None = None,
    target_color: str | None = None,
    top_k: int = 8,
) -> pd.DataFrame:
    """Find similar products (same articleType/subCategory) in alternative colours."""
    pid = int(target_product["id"])
    orig_colour = str(target_product["baseColour"]).strip().lower()

    candidates = catalog_df[catalog_df["id"] != pid].copy()
    if candidates.empty:
        return candidates

    # Prefer alternative colour from original product
    alt_mask = candidates["baseColour"].astype(str).str.strip().str.lower() != orig_colour
    candidates = candidates[alt_mask].copy()
    if candidates.empty:
        return candidates

    if target_color and target_color.lower() != "any":
        filtered = candidates[
            candidates["baseColour"].astype(str).str.strip().str.lower() == target_color.strip().lower()
        ]
        if not filtered.empty:
            candidates = filtered.copy()

    # Score by category structure + gender + optional FashionCLIP visual similarity
    same_article = (candidates["articleType"] == target_product["articleType"]).astype(float)
    same_sub = (candidates["subCategory"] == target_product["subCategory"]).astype(float)
    same_gender = (candidates["gender"] == target_product["gender"]).astype(float)
    same_usage = (candidates["usage"] == target_product["usage"]).astype(float)

    if visual_scores:
        vis = candidates["id"].map(lambda x: float(visual_scores.get(int(x), 0.0)))
        candidates["similarity_score"] = (
            0.55 * vis + 0.25 * same_article + 0.10 * same_sub + 0.05 * same_gender + 0.05 * same_usage
        )
    else:
        candidates["similarity_score"] = (
            0.55 * same_article + 0.25 * same_sub + 0.10 * same_gender + 0.10 * same_usage
        )

    candidates = candidates[
        (candidates["articleType"] == target_product["articleType"])
        | (candidates["subCategory"] == target_product["subCategory"])
    ]
    return candidates.sort_values("similarity_score", ascending=False).head(int(top_k)).reset_index(drop=True)
