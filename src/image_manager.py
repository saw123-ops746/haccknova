"""Image downloading, integrity validation, and product-image matching."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np
import pandas as pd
import requests
from PIL import Image, UnidentifiedImageError
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from src.config import DB_PATH, IMAGES_DIR, AppConfig, ensure_directories
from src.database import log_agent_event, upsert_image_status, utc_now_iso


def validate_image_file(image_path: Path) -> tuple[bool, int | None, int | None, int, str | None]:
    """Verify an image exists, is non-empty, and decodes cleanly in PIL and OpenCV."""
    if not image_path.exists():
        return False, None, None, 0, "File does not exist"
    size = image_path.stat().st_size
    if size <= 100:
        return False, None, None, size, "File is empty or too small"
    try:
        with Image.open(image_path) as img:
            img.verify()
        with Image.open(image_path) as img:
            rgb = img.convert("RGB")
            width, height = rgb.size
        if width <= 0 or height <= 0:
            return False, width, height, size, "Zero image dimensions"
        # Confirm OpenCV can decode bytes cleanly (supports unicode Windows paths)
        raw_bytes = np.fromfile(str(image_path), dtype=np.uint8)
        cv_img = cv2.imdecode(raw_bytes, cv2.IMREAD_COLOR)
        if cv_img is None or cv_img.size == 0:
            return False, width, height, size, "OpenCV failed to decode image"
        return True, int(width), int(height), int(size), None
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        return False, None, None, size, f"Corrupt image: {exc}"


def _build_session() -> requests.Session:
    session = requests.Session()
    retries = Retry(
        total=2,
        backoff_factor=0.4,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["GET"],
    )
    adapter = HTTPAdapter(max_retries=retries, pool_connections=16, pool_maxsize=16)
    session.mount("http://", adapter)
    session.mount("https://", adapter)
    session.headers.update(
        {
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0 Safari/537.36"
            ),
            "Accept": "image/avif,image/webp,image/apng,image/*,*/*;q=0.8",
        }
    )
    return session


def _process_single_image(
    row: dict[str, Any],
    images_dir: Path,
    download_missing: bool,
    timeout_sec: int,
    session: requests.Session | None,
) -> dict[str, Any]:
    product_id = int(row["id"])
    filename = str(row["filename"])
    link = row.get("link")
    target_path = images_dir / filename
    now = utc_now_iso()

    # Reuse existing valid image without re-downloading
    if target_path.exists():
        ok, w, h, size, err = validate_image_file(target_path)
        if ok:
            return {
                "product_id": product_id,
                "filename": filename,
                "local_path": str(target_path),
                "status": "valid",
                "width": w,
                "height": h,
                "file_size_bytes": size,
                "error_message": None,
                "validated_at": now,
            }
        # Remove corrupt partial file before attempting fresh download
        try:
            target_path.unlink(missing_ok=True)
        except OSError:
            pass

    if not link or pd.isna(link) or not (str(link).startswith("http://") or str(link).startswith("https://")):
        return {
            "product_id": product_id,
            "filename": filename,
            "local_path": None,
            "status": "missing_url",
            "width": None,
            "height": None,
            "file_size_bytes": 0,
            "error_message": "URL is undefined or invalid",
            "validated_at": now,
        }

    if not download_missing or session is None:
        return {
            "product_id": product_id,
            "filename": filename,
            "local_path": None,
            "status": "not_downloaded",
            "width": None,
            "height": None,
            "file_size_bytes": 0,
            "error_message": None,
            "validated_at": now,
        }

    tmp_path = images_dir / f".tmp_{product_id}_{filename}"
    try:
        resp = session.get(str(link), timeout=timeout_sec, stream=True)
        if resp.status_code != 200:
            return {
                "product_id": product_id,
                "filename": filename,
                "local_path": None,
                "status": "download_failed",
                "width": None,
                "height": None,
                "file_size_bytes": 0,
                "error_message": f"HTTP {resp.status_code}",
                "validated_at": now,
            }
        with open(tmp_path, "wb") as fh:
            for chunk in resp.iter_content(chunk_size=16384):
                if chunk:
                    fh.write(chunk)
        ok, w, h, size, err = validate_image_file(tmp_path)
        if not ok:
            tmp_path.unlink(missing_ok=True)
            return {
                "product_id": product_id,
                "filename": filename,
                "local_path": None,
                "status": "corrupt_image",
                "width": w,
                "height": h,
                "file_size_bytes": size,
                "error_message": err,
                "validated_at": now,
            }
        tmp_path.replace(target_path)
        return {
            "product_id": product_id,
            "filename": filename,
            "local_path": str(target_path),
            "status": "valid",
            "width": w,
            "height": h,
            "file_size_bytes": size,
            "error_message": None,
            "validated_at": now,
        }
    except Exception as exc:
        tmp_path.unlink(missing_ok=True)
        return {
            "product_id": product_id,
            "filename": filename,
            "local_path": None,
            "status": "download_failed",
            "width": None,
            "height": None,
            "file_size_bytes": 0,
            "error_message": str(exc)[:240],
            "validated_at": now,
        }


def sync_and_validate_images(
    df: pd.DataFrame,
    images_dir: Path = IMAGES_DIR,
    db_path: Path | str = DB_PATH,
    download_missing: bool = True,
    max_items: int | None = None,
    max_workers: int | None = None,
    progress_callback: Callable[[int, int], None] | None = None,
) -> dict[str, Any]:
    """Download missing images (resumable) and validate product-image matching."""
    ensure_directories()
    images_dir.mkdir(parents=True, exist_ok=True)
    cfg = AppConfig()
    workers = max_workers or cfg.max_download_workers

    subset = df if max_items is None else df.head(int(max_items))
    records_in = subset[["id", "filename", "link"]].to_dict(orient="records")
    total = len(records_in)
    results: list[dict[str, Any]] = []

    session = _build_session() if download_missing else None
    try:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [
                pool.submit(
                    _process_single_image,
                    rec,
                    images_dir,
                    download_missing,
                    cfg.request_timeout_sec,
                    session,
                )
                for rec in records_in
            ]
            done_count = 0
            for fut in as_completed(futures):
                results.append(fut.result())
                done_count += 1
                if progress_callback and (done_count % 25 == 0 or done_count == total):
                    progress_callback(done_count, total)
    finally:
        if session is not None:
            session.close()

    upsert_image_status(results, db_path=db_path)

    status_counts: dict[str, int] = {}
    for r in results:
        st = r["status"]
        status_counts[st] = status_counts.get(st, 0) + 1

    log_agent_event(
        "ImageValidationAgent",
        "INFO",
        f"Image sync/validation finished for {total} products: {status_counts}",
        db_path=db_path,
    )
    return {
        "total_checked": total,
        "status_counts": status_counts,
        "valid_count": status_counts.get("valid", 0),
        "failed_count": status_counts.get("download_failed", 0)
        + status_counts.get("corrupt_image", 0),
        "missing_url_count": status_counts.get("missing_url", 0),
    }


def load_rgb_image(image_path: str | Path) -> Image.Image | None:
    """Safely open a local image file as RGB PIL Image."""
    path = Path(image_path)
    if not path.exists():
        return None
    try:
        with Image.open(path) as img:
            return img.convert("RGB")
    except Exception:
        return None
