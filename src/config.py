"""Central configuration for STYLE WEAVER (100% free & local)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import torch


ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
RAW_DATA_PATH = DATA_DIR / "raw" / "style_weaver_wide_3000(2).csv"
IMAGES_DIR = DATA_DIR / "images"
CACHE_DIR = DATA_DIR / "cache"
DB_PATH = DATA_DIR / "style_weaver.db"

EMBEDDINGS_NPY_PATH = CACHE_DIR / "fashionclip_embeddings.npy"
EMBEDDINGS_IDS_PATH = CACHE_DIR / "fashionclip_ids.json"
FAISS_INDEX_PATH = CACHE_DIR / "fashionclip.index"
CLUSTER_MODEL_PATH = CACHE_DIR / "kmeans_model.json"
TREND_CACHE_PATH = CACHE_DIR / "trend_summary.json"

REQUIRED_CSV_COLUMNS = [
    "id",
    "filename",
    "link",
    "gender",
    "masterCategory",
    "subCategory",
    "articleType",
    "baseColour",
    "season",
    "year",
    "usage",
    "productDisplayName",
    "period",
]

SEASON_ORDER = {"Spring": 1, "Summer": 2, "Fall": 3, "Winter": 4}


def detect_device(requested: str | None = None) -> str:
    """Resolve compute device without requiring paid cloud GPUs."""
    req = (requested or os.getenv("STYLE_WEAVER_DEVICE", "auto")).lower().strip()
    if req == "cuda" and torch.cuda.is_available():
        return "cuda"
    if req == "cpu":
        return "cpu"
    return "cuda" if torch.cuda.is_available() else "cpu"


@dataclass(frozen=True)
class AppConfig:
    """Runtime settings optimized for limited CPU/RAM with optional GPU."""

    fashionclip_model_id: str = os.getenv(
        "STYLE_WEAVER_FASHIONCLIP_MODEL", "patrickjohncyh/fashion-clip"
    )
    blip_model_id: str = os.getenv(
        "STYLE_WEAVER_BLIP_MODEL", "Salesforce/blip-image-captioning-base"
    )
    device: str = detect_device()
    batch_size: int = int(os.getenv("STYLE_WEAVER_BATCH_SIZE", "16"))
    max_download_workers: int = int(os.getenv("STYLE_WEAVER_MAX_WORKERS", "8"))
    low_ram_mode: bool = os.getenv("STYLE_WEAVER_LOW_RAM_MODE", "true").lower() == "true"
    request_timeout_sec: int = 12


def ensure_directories() -> None:
    """Create local storage directories if missing."""
    for folder in (DATA_DIR, DATA_DIR / "raw", IMAGES_DIR, CACHE_DIR):
        folder.mkdir(parents=True, exist_ok=True)
