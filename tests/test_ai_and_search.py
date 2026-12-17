"""Integration & performance tests for FashionCLIP, BLIP, FAISS search, and error handling."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
from PIL import Image

from src.ai_models import get_blip_captioner, get_fashionclip
from src.config import IMAGES_DIR
from src.embeddings_search import (
    HAS_FAISS,
    build_faiss_index,
    image_to_image_search,
    load_embedding_cache,
    load_or_build_faiss_index,
    text_to_image_search,
)


def _get_real_sample_image() -> Image.Image:
    imgs = sorted(IMAGES_DIR.glob("*.jpg"))
    if imgs:
        with Image.open(imgs[0]) as im:
            return im.convert("RGB")
    arr = np.zeros((224, 224, 3), dtype=np.uint8)
    arr[40:180, 60:160] = [200, 40, 40]
    return Image.fromarray(arr)


def test_fashionclip_and_search_performance(tmp_path: Path) -> None:
    clip = get_fashionclip()
    img = _get_real_sample_image()

    t0 = time.perf_counter()
    img_vec = clip.encode_images([img])[0]
    img_ms = (time.perf_counter() - t0) * 1000.0
    assert img_vec.shape == (512,)
    assert abs(float(np.linalg.norm(img_vec)) - 1.0) < 1e-3

    txt_vec = clip.encode_texts(["red casual shoes"])[0]
    assert txt_vec.shape == (512,)
    assert img_ms < 60000.0

    # Test against real cached embeddings if available, else tiny synthetic index
    emb, pids = load_embedding_cache()
    if emb.shape[0] > 0:
        idx = load_or_build_faiss_index(emb)
        t_res, t_lat = text_to_image_search("black shoes", emb, pids, top_k=5, faiss_index=idx)
        assert len(t_res) == 5
        assert t_lat < 10.0

        i_res, _, i_lat = image_to_image_search(img, emb, pids, top_k=5, faiss_index=idx)
        assert len(i_res) == 5
        assert i_lat < 10.0
    else:
        syn_emb = np.vstack([img_vec, txt_vec]).astype(np.float32)
        syn_ids = [101, 102]
        idx = build_faiss_index(syn_emb, index_path=tmp_path / "test.index")
        if HAS_FAISS:
            assert idx is not None
        t_res, _ = text_to_image_search("red casual shoes", syn_emb, syn_ids, top_k=2, faiss_index=idx)
        assert len(t_res) == 2


def test_blip_captioning_and_error_handling() -> None:
    blip = get_blip_captioner()
    img = _get_real_sample_image()
    caption, err = blip.generate_caption(img)
    assert err is None
    assert caption is not None and len(caption) > 3

    # Graceful error handling on non-existent path
    bad_cap, bad_err = blip.generate_caption("C:/nonexistent_path/no_such_image_12345.jpg")
    assert bad_cap is None
    assert bad_err is not None
