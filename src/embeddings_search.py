"""FashionCLIP embedding cache, cosine similarity, and FAISS vector search."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
from PIL import Image

from src.ai_models import get_fashionclip
from src.config import (
    CACHE_DIR,
    DB_PATH,
    EMBEDDINGS_IDS_PATH,
    EMBEDDINGS_NPY_PATH,
    FAISS_INDEX_PATH,
    AppConfig,
)
from src.database import get_connection, log_agent_event, record_model_metric, utc_now_iso
from src.image_manager import load_rgb_image

try:
    import faiss

    HAS_FAISS = True
except ImportError:
    faiss = None
    HAS_FAISS = False


def save_embedding_cache(
    embeddings: np.ndarray,
    product_ids: list[int],
    npy_path: Path = EMBEDDINGS_NPY_PATH,
    ids_path: Path = EMBEDDINGS_IDS_PATH,
) -> None:
    """Persist L2-normalized embeddings and aligned product ID mapping."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    np.save(str(npy_path), embeddings.astype(np.float32))
    ids_path.write_text(json.dumps([int(pid) for pid in product_ids]), encoding="utf-8")


def load_embedding_cache(
    npy_path: Path = EMBEDDINGS_NPY_PATH,
    ids_path: Path = EMBEDDINGS_IDS_PATH,
) -> tuple[np.ndarray, list[int]]:
    """Load cached embeddings and product IDs if present."""
    if not npy_path.exists() or not ids_path.exists():
        return np.zeros((0, 512), dtype=np.float32), []
    emb = np.load(str(npy_path)).astype(np.float32)
    ids = [int(x) for x in json.loads(ids_path.read_text(encoding="utf-8"))]
    if len(ids) != emb.shape[0]:
        return np.zeros((0, 512), dtype=np.float32), []
    return emb, ids


def build_faiss_index(
    embeddings: np.ndarray,
    index_path: Path = FAISS_INDEX_PATH,
) -> Any:
    """Build and save a FAISS IndexFlatIP (cosine similarity on L2-norm vectors)."""
    if embeddings.shape[0] == 0:
        return None
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    normed = (embeddings / np.clip(norms, 1e-12, None)).astype(np.float32)
    if not HAS_FAISS:
        return None
    dim = normed.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(normed)
    index_path.parent.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(index_path))
    return index


def load_or_build_faiss_index(
    embeddings: np.ndarray,
    index_path: Path = FAISS_INDEX_PATH,
) -> Any:
    """Load existing FAISS index matching embedding count, or rebuild."""
    if not HAS_FAISS or embeddings.shape[0] == 0:
        return None
    if index_path.exists():
        try:
            idx = faiss.read_index(str(index_path))
            if idx.ntotal == embeddings.shape[0] and idx.d == embeddings.shape[1]:
                return idx
        except Exception:
            pass
    return build_faiss_index(embeddings, index_path=index_path)


def generate_and_cache_embeddings(
    catalog_df: pd.DataFrame,
    db_path: Path | str = DB_PATH,
    npy_path: Path = EMBEDDINGS_NPY_PATH,
    ids_path: Path = EMBEDDINGS_IDS_PATH,
    index_path: Path = FAISS_INDEX_PATH,
    batch_size: int | None = None,
    max_items: int | None = None,
    progress_callback: Callable[[int, int], None] | None = None,
) -> dict[str, Any]:
    """Generate FashionCLIP embeddings incrementally for valid local images and build FAISS index."""
    cfg = AppConfig()
    bs = batch_size or cfg.batch_size
    clip = get_fashionclip()

    existing_emb, existing_ids = load_embedding_cache(npy_path=npy_path, ids_path=ids_path)
    existing_map: dict[int, np.ndarray] = {
        pid: existing_emb[i] for i, pid in enumerate(existing_ids)
    }

    valid_df = catalog_df[
        (catalog_df["image_status"] == "valid") & catalog_df["local_path"].notna()
    ].copy()
    if max_items is not None:
        valid_df = valid_df.head(int(max_items))

    to_encode = valid_df[~valid_df["id"].isin(existing_map.keys())].copy()
    total_todo = len(to_encode)
    newly_encoded = 0
    failed_count = 0
    t0 = time.perf_counter()

    if total_todo > 0:
        rows = to_encode[["id", "local_path"]].to_dict(orient="records")
        for start in range(0, total_todo, bs):
            chunk = rows[start : start + bs]
            imgs: list[Image.Image] = []
            chunk_ids: list[int] = []
            for r in chunk:
                im = load_rgb_image(r["local_path"])
                if im is not None:
                    imgs.append(im)
                    chunk_ids.append(int(r["id"]))
                else:
                    failed_count += 1
            if imgs:
                vecs = clip.encode_images(imgs, batch_size=len(imgs))
                for pid, vec in zip(chunk_ids, vecs):
                    existing_map[pid] = vec
                    newly_encoded += 1
            if progress_callback:
                progress_callback(min(start + bs, total_todo), total_todo)

    # Align final embeddings with catalog order for valid ids present in map
    ordered_ids = [int(pid) for pid in valid_df["id"].tolist() if int(pid) in existing_map]
    # Also keep any remaining valid cached ids not in subset
    ordered_set = set(ordered_ids)
    for pid in existing_map:
        if pid not in ordered_set:
            ordered_ids.append(pid)

    if ordered_ids:
        final_emb = np.vstack([existing_map[pid] for pid in ordered_ids]).astype(np.float32)
        save_embedding_cache(final_emb, ordered_ids, npy_path=npy_path, ids_path=ids_path)
        build_faiss_index(final_emb, index_path=index_path)

        now = utc_now_iso()
        with get_connection(db_path) as conn:
            conn.executemany(
                """
                INSERT INTO ai_features (product_id, has_embedding, updated_at)
                VALUES (?, 1, ?)
                ON CONFLICT(product_id) DO UPDATE SET
                    has_embedding = 1,
                    updated_at = excluded.updated_at
                """,
                [(pid, now) for pid in ordered_ids],
            )
    else:
        final_emb = np.zeros((0, 512), dtype=np.float32)

    elapsed = round(time.perf_counter() - t0, 3)
    if newly_encoded > 0:
        record_model_metric(
            "FashionCLIP",
            "image_embedding",
            "throughput_img_per_sec",
            round(newly_encoded / max(elapsed, 0.001), 2),
            sample_size=newly_encoded,
            metadata={"device": clip.device, "elapsed_sec": elapsed},
            db_path=db_path,
        )
    log_agent_event(
        "EmbeddingAgent",
        "INFO",
        f"Embeddings ready: {len(ordered_ids)} cached ({newly_encoded} newly encoded, {failed_count} failed) in {elapsed}s",
        db_path=db_path,
    )
    return {
        "total_embeddings": len(ordered_ids),
        "newly_encoded": newly_encoded,
        "reused_cached": len(ordered_ids) - newly_encoded,
        "failed_count": failed_count,
        "elapsed_sec": elapsed,
        "faiss_enabled": HAS_FAISS,
    }


def search_by_vector(
    query_vec: np.ndarray,
    embeddings: np.ndarray,
    product_ids: list[int],
    top_k: int = 12,
    faiss_index: Any = None,
    allowed_ids: set[int] | None = None,
) -> list[tuple[int, float]]:
    """Return top-k (product_id, cosine_similarity) pairs using FAISS or numpy fallback."""
    if embeddings.shape[0] == 0 or not product_ids:
        return []

    q = query_vec.reshape(1, -1).astype(np.float32)
    q_norm = np.linalg.norm(q)
    if q_norm > 0:
        q = q / q_norm

    fetch_k = len(product_ids) if allowed_ids is not None else min(int(top_k), len(product_ids))

    if HAS_FAISS and faiss_index is not None and faiss_index.ntotal == len(product_ids):
        scores, indices = faiss_index.search(q, fetch_k)
        raw_pairs = [
            (int(product_ids[int(idx)]), float(sc))
            for idx, sc in zip(indices[0], scores[0])
            if 0 <= int(idx) < len(product_ids)
        ]
    else:
        sims = (embeddings @ q.T).flatten()
        order = np.argsort(-sims)[:fetch_k]
        raw_pairs = [(int(product_ids[int(idx)]), float(sims[int(idx)])) for idx in order]

    if allowed_ids is not None:
        raw_pairs = [(pid, sc) for pid, sc in raw_pairs if pid in allowed_ids][: int(top_k)]
    return raw_pairs


def text_to_image_search(
    query_text: str,
    embeddings: np.ndarray,
    product_ids: list[int],
    top_k: int = 12,
    faiss_index: Any = None,
    allowed_ids: set[int] | None = None,
) -> tuple[list[tuple[int, float]], float]:
    """Search fashion catalog images from natural language query via FashionCLIP."""
    t0 = time.perf_counter()
    clip = get_fashionclip()
    q_vec = clip.encode_texts([query_text])[0]
    results = search_by_vector(
        q_vec,
        embeddings=embeddings,
        product_ids=product_ids,
        top_k=top_k,
        faiss_index=faiss_index,
        allowed_ids=allowed_ids,
    )
    return results, round(time.perf_counter() - t0, 4)


def image_to_image_search(
    query_image: Image.Image,
    embeddings: np.ndarray,
    product_ids: list[int],
    top_k: int = 12,
    faiss_index: Any = None,
    allowed_ids: set[int] | None = None,
) -> tuple[list[tuple[int, float]], np.ndarray, float]:
    """Search visually similar fashion products from an uploaded or selected image."""
    t0 = time.perf_counter()
    clip = get_fashionclip()
    q_vec = clip.encode_images([query_image])[0]
    results = search_by_vector(
        q_vec,
        embeddings=embeddings,
        product_ids=product_ids,
        top_k=top_k,
        faiss_index=faiss_index,
        allowed_ids=allowed_ids,
    )
    return results, q_vec, round(time.perf_counter() - t0, 4)
