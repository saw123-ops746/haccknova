"""Unit & integration tests for data, database, colour, hashtags, clustering, trends, forecasting, recommendations, and error handling."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from src.caption_hashtag import generate_hashtags
from src.clustering import evaluate_k_range, fit_and_persist_clusters
from src.color_engine import (
    extract_dominant_colors,
    find_alternative_color_products,
    recommend_complementary_colors,
)
from src.config import RAW_DATA_PATH
from src.data_pipeline import is_valid_image_url, validate_and_clean_dataset
from src.database import init_db, load_catalog_df, log_agent_event, upsert_image_status
from src.forecasting import run_chronological_forecast
from src.image_manager import validate_image_file
from src.recommender import generate_recommendations
from src.trend_analytics import (
    compute_category_distribution,
    compute_colour_trends,
    compute_period_comparison,
    compute_seasonal_trends,
)


def test_data_pipeline_and_database(tmp_path: Path) -> None:
    db_file = tmp_path / "test.db"
    df, report = validate_and_clean_dataset(RAW_DATA_PATH, db_path=db_file, persist_to_db=True)
    assert report.schema_valid is True
    assert report.cleaned_rows == 2957
    assert report.duplicate_id_count == 0
    assert report.invalid_link_count == 2
    assert not is_valid_image_url("undefined")
    assert is_valid_image_url("http://example.com/a.jpg")

    loaded = load_catalog_df(db_file)
    assert len(loaded) == 2957
    log_agent_event("TestAgent", "INFO", "DB check ok", db_path=db_file)
    with sqlite3.connect(db_file) as conn:
        cnt = conn.execute("SELECT COUNT(*) FROM agent_logs").fetchone()[0]
        assert cnt >= 1


def test_color_extraction_and_theory(tmp_path: Path) -> None:
    # Create synthetic red-dominant image on white background
    arr = np.full((120, 120, 3), 255, dtype=np.uint8)
    arr[25:95, 25:95] = [210, 30, 35]
    img_path = tmp_path / "red_shirt.jpg"
    Image.fromarray(arr).save(img_path)

    ok, w, h, size, err = validate_image_file(img_path)
    assert ok is True and w == 120 and h == 120 and size > 100 and err is None

    palette = extract_dominant_colors(img_path, n_colors=3)
    assert len(palette) >= 1
    assert palette[0]["hex"].startswith("#")
    assert palette[0]["name"] == "Red"

    theory = recommend_complementary_colors(palette[0]["hex"])
    assert len(theory["pairings"]) >= 4


def test_error_handling_corrupt_and_missing_files(tmp_path: Path) -> None:
    bad_file = tmp_path / "corrupt.jpg"
    bad_file.write_bytes(b"not-an-image-bytes" * 20)
    ok, _, _, _, err = validate_image_file(bad_file)
    assert ok is False
    assert err is not None

    missing = tmp_path / "missing.jpg"
    ok_m, _, _, _, _ = validate_image_file(missing)
    assert ok_m is False
    assert extract_dominant_colors(missing) == []


def test_alternative_color_discovery_and_hashtags() -> None:
    df, _ = validate_and_clean_dataset(RAW_DATA_PATH, persist_to_db=False)
    target = df[df["articleType"] == "Shirts"].iloc[0]
    alt = find_alternative_color_products(target, df, top_k=5)
    assert not alt.empty
    assert all(alt["baseColour"].str.lower() != str(target["baseColour"]).lower())

    tags = generate_hashtags(
        target,
        blip_caption="a man wearing a casual striped cotton shirt",
        clip_attributes=[("striped pattern", 0.31)],
        dominant_color_names=["Blue"],
    )
    assert len(tags) >= 4
    assert len(tags) == len(set(tags))
    assert all(t.startswith("#") for t in tags)


def test_kmeans_clustering(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    # 3 distinct synthetic normalized clusters
    c1 = rng.normal([1, 0, 0, 0, 0, 0, 0, 0], 0.08, size=(15, 8))
    c2 = rng.normal([0, 1, 0, 0, 0, 0, 0, 0], 0.08, size=(15, 8))
    c3 = rng.normal([0, 0, 1, 0, 0, 0, 0, 0], 0.08, size=(15, 8))
    emb = np.vstack([c1, c2, c3]).astype(np.float32)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)

    df, _ = validate_and_clean_dataset(RAW_DATA_PATH, persist_to_db=False)
    sub_df = df.head(45).copy()
    db_file = tmp_path / "cluster.db"
    init_db(db_file)
    from src.database import upsert_products

    upsert_products(sub_df, db_path=db_file)
    pids = sub_df["id"].astype(int).tolist()

    eval_df = evaluate_k_range(emb, [2, 3, 4])
    assert len(eval_df) == 3

    summary = fit_and_persist_clusters(
        emb,
        pids,
        sub_df,
        n_clusters=3,
        db_path=db_file,
        cache_path=tmp_path / "km.json",
    )
    assert summary["silhouette_score"] > 0.5
    assert summary["n_clusters"] == 3


def test_trends_forecasting_and_recommendations() -> None:
    df, _ = validate_and_clean_dataset(RAW_DATA_PATH, persist_to_db=False)
    cat = compute_category_distribution(df, "masterCategory")
    assert int(cat["count"].sum()) == len(df)
    assert not compute_colour_trends(df, top_n=5).empty
    assert not compute_seasonal_trends(df).empty
    comp = compute_period_comparison(df, "2010-Fall", "2018-Winter", "masterCategory")
    assert not comp.empty

    fc = run_chronological_forecast(df, dimension="masterCategory", target_value="Footwear")
    assert fc.sufficient_data is True
    assert fc.model_mae is not None and fc.model_rmse is not None
    assert fc.baseline_mae is not None and fc.baseline_rmse is not None
    assert len(fc.forecast_df) == 3

    # Insufficient data check on sparse target
    fc_sparse = run_chronological_forecast(df, dimension="articleType", target_value="Rucksacks")
    assert isinstance(fc_sparse.sufficient_data, bool)

    # Recommendations
    anchor = df.iloc[0]
    recs = generate_recommendations(
        anchor,
        df,
        embeddings=np.zeros((0, 512), dtype=np.float32),
        product_ids=[],
        top_k=4,
    )
    assert not recs["similar_products"].empty
    assert not recs["complementary_categories"].empty
    assert "reason" in recs["similar_products"].columns
