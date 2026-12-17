"""Agentic workflow orchestrator with retry, resume, caching, status & SQLite logging."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Callable

import pandas as pd

from src.caption_hashtag import enrich_product_caption_and_hashtags
from src.clustering import fit_and_persist_clusters
from src.color_engine import extract_dominant_colors, recommend_complementary_colors
from src.config import DB_PATH, RAW_DATA_PATH
from src.data_pipeline import validate_and_clean_dataset
from src.database import (
    load_catalog_df,
    log_agent_event,
    record_pipeline_run,
    upsert_ai_feature,
    utc_now_iso,
)
from src.embeddings_search import generate_and_cache_embeddings, load_embedding_cache
from src.forecasting import run_chronological_forecast
from src.image_manager import sync_and_validate_images
from src.trend_analytics import summarize_dataset_timeline


def execute_with_retry(
    agent_name: str,
    fn: Callable[[], dict[str, Any]],
    max_retries: int = 2,
    backoff_sec: float = 1.0,
    db_path: Path | str = DB_PATH,
) -> dict[str, Any]:
    """Run an agent step with retry, exception capture, and SQLite run logging."""
    started_at = utc_now_iso()
    t0 = time.perf_counter()
    last_exc: Exception | None = None

    for attempt in range(1, max_retries + 2):
        try:
            result = fn()
            duration = time.perf_counter() - t0
            record_pipeline_run(
                agent_name=agent_name,
                status="success",
                processed_count=int(result.get("processed", 0)),
                success_count=int(result.get("success", result.get("processed", 0))),
                failed_count=int(result.get("failed", 0)),
                skipped_count=int(result.get("skipped", 0)),
                duration_sec=duration,
                details=result,
                started_at=started_at,
                db_path=db_path,
            )
            return {"status": "success", "duration_sec": round(duration, 3), **result}
        except Exception as exc:
            last_exc = exc
            log_agent_event(
                agent_name,
                "WARNING" if attempt <= max_retries else "ERROR",
                f"Attempt {attempt} failed: {exc}",
                db_path=db_path,
            )
            if attempt <= max_retries:
                time.sleep(backoff_sec * attempt)

    duration = time.perf_counter() - t0
    err_msg = str(last_exc) if last_exc else "Unknown failure"
    record_pipeline_run(
        agent_name=agent_name,
        status="failed",
        failed_count=1,
        duration_sec=duration,
        details={"error": err_msg},
        started_at=started_at,
        db_path=db_path,
    )
    return {"status": "failed", "error": err_msg, "duration_sec": round(duration, 3)}


class StyleWeaverOrchestrator:
    """Coordinates modular free local agents with resume & caching."""

    def __init__(self, db_path: Path | str = DB_PATH) -> None:
        self.db_path = db_path

    def run_data_prep(self, csv_path: Path | str = RAW_DATA_PATH) -> dict[str, Any]:
        def _task() -> dict[str, Any]:
            df, report = validate_and_clean_dataset(
                csv_path=csv_path, db_path=self.db_path, persist_to_db=True
            )
            return {
                "processed": report.raw_rows,
                "success": report.cleaned_rows,
                "failed": report.raw_rows - report.cleaned_rows,
                "invalid_links": report.invalid_link_count,
                "near_duplicates": report.near_duplicate_meta_count,
            }

        return execute_with_retry("DataPrepAgent", _task, db_path=self.db_path)

    def run_image_validation(
        self,
        download_missing: bool = True,
        max_items: int | None = None,
    ) -> dict[str, Any]:
        def _task() -> dict[str, Any]:
            df = load_catalog_df(self.db_path)
            res = sync_and_validate_images(
                df,
                db_path=self.db_path,
                download_missing=download_missing,
                max_items=max_items,
            )
            return {
                "processed": res["total_checked"],
                "success": res["valid_count"],
                "failed": res["failed_count"],
                "skipped": res["missing_url_count"],
                "status_counts": res["status_counts"],
            }

        return execute_with_retry("ImageValidationAgent", _task, db_path=self.db_path)

    def run_embeddings(self, max_items: int | None = None) -> dict[str, Any]:
        def _task() -> dict[str, Any]:
            df = load_catalog_df(self.db_path)
            res = generate_and_cache_embeddings(
                df, db_path=self.db_path, max_items=max_items
            )
            return {
                "processed": res["total_embeddings"],
                "success": res["newly_encoded"],
                "skipped": res["reused_cached"],
                "failed": res["failed_count"],
                "faiss_enabled": res["faiss_enabled"],
            }

        return execute_with_retry("EmbeddingAgent", _task, db_path=self.db_path)

    def run_color_extraction(
        self,
        max_items: int = 200,
        resume: bool = True,
    ) -> dict[str, Any]:
        def _task() -> dict[str, Any]:
            df = load_catalog_df(self.db_path)
            valid = df[(df["image_status"] == "valid") & df["local_path"].notna()].copy()
            if resume:
                todo = valid[valid["primary_hex"].isna()].head(int(max_items))
            else:
                todo = valid.head(int(max_items))

            ok, fail = 0, 0
            for _, row in todo.iterrows():
                pid = int(row["id"])
                palette = extract_dominant_colors(str(row["local_path"]), n_colors=5)
                if palette:
                    primary = palette[0]["hex"]
                    comp = [p["hex"] for p in recommend_complementary_colors(primary)["pairings"]]
                    upsert_ai_feature(
                        pid,
                        dominant_colors=palette,
                        primary_hex=primary,
                        complementary_hex=comp,
                        db_path=self.db_path,
                    )
                    ok += 1
                else:
                    fail += 1
            log_agent_event(
                "ColorAgent",
                "INFO",
                f"Extracted dominant palettes for {ok} products (failed={fail}).",
                db_path=self.db_path,
            )
            return {"processed": len(todo), "success": ok, "failed": fail}

        return execute_with_retry("ColorAgent", _task, db_path=self.db_path)

    def run_captioning(
        self,
        max_items: int = 30,
        resume: bool = True,
    ) -> dict[str, Any]:
        def _task() -> dict[str, Any]:
            df = load_catalog_df(self.db_path)
            emb, pids = load_embedding_cache()
            id_to_idx = {pid: idx for idx, pid in enumerate(pids)}

            valid = df[(df["image_status"] == "valid") & df["local_path"].notna()].copy()
            if resume:
                todo = valid[valid["caption_status"] != "success"].head(int(max_items))
            else:
                todo = valid.head(int(max_items))

            ok, fail = 0, 0
            for _, row in todo.iterrows():
                pid = int(row["id"])
                vec = emb[id_to_idx[pid]] if pid in id_to_idx else None
                res = enrich_product_caption_and_hashtags(
                    row, image_embedding=vec, run_blip=True, db_path=self.db_path
                )
                if res["caption_status"] == "success":
                    ok += 1
                else:
                    fail += 1
            return {"processed": len(todo), "success": ok, "failed": fail}

        return execute_with_retry("CaptioningAgent", _task, db_path=self.db_path)

    def run_clustering(self, n_clusters: int = 8) -> dict[str, Any]:
        def _task() -> dict[str, Any]:
            df = load_catalog_df(self.db_path)
            emb, pids = load_embedding_cache()
            summary = fit_and_persist_clusters(
                emb, pids, df, n_clusters=n_clusters, db_path=self.db_path
            )
            return {
                "processed": summary["n_samples"],
                "success": summary["n_samples"],
                "silhouette_score": summary["silhouette_score"],
                "n_clusters": summary["n_clusters"],
            }

        return execute_with_retry("ClusteringAgent", _task, db_path=self.db_path)

    def run_trends_and_forecast(self) -> dict[str, Any]:
        def _task() -> dict[str, Any]:
            df = load_catalog_df(self.db_path)
            timeline = summarize_dataset_timeline(df)
            fc = run_chronological_forecast(df, dimension="masterCategory", target_value="Footwear")
            return {
                "processed": timeline["total_records"],
                "success": len(timeline["periods"]),
                "forecast_sufficient": fc.sufficient_data,
                "footwear_mae": fc.model_mae,
            }

        return execute_with_retry("TrendAgent", _task, db_path=self.db_path)
