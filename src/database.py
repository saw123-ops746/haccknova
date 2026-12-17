"""SQLite persistence layer for STYLE WEAVER."""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

import pandas as pd

from src.config import DB_PATH, ensure_directories


def utc_now_iso() -> str:
    """Return ISO-8601 UTC timestamp string."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@contextmanager
def get_connection(db_path: Path | str = DB_PATH) -> Iterator[sqlite3.Connection]:
    """Yield a configured SQLite connection, gracefully handling read-only/cloud mounts."""
    ensure_directories()
    conn = sqlite3.connect(str(db_path), timeout=30.0, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    try:
        try:
            conn.execute("PRAGMA journal_mode=WAL;")
        except sqlite3.OperationalError:
            # Streamlit Cloud / network mounts may disallow WAL sidecar files
            pass
        conn.execute("PRAGMA foreign_keys=ON;")
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(db_path: Path | str = DB_PATH) -> None:
    """Initialize all STYLE WEAVER SQLite tables and indexes."""
    with get_connection(db_path) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS products (
                id INTEGER PRIMARY KEY,
                filename TEXT NOT NULL,
                link TEXT,
                gender TEXT NOT NULL,
                masterCategory TEXT NOT NULL,
                subCategory TEXT NOT NULL,
                articleType TEXT NOT NULL,
                baseColour TEXT NOT NULL,
                season TEXT NOT NULL,
                year INTEGER NOT NULL,
                usage TEXT NOT NULL,
                productDisplayName TEXT NOT NULL,
                period TEXT NOT NULL,
                period_sort_key INTEGER NOT NULL,
                is_valid_link INTEGER NOT NULL DEFAULT 0,
                is_duplicate_meta INTEGER NOT NULL DEFAULT 0,
                cleaned_at TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_products_period ON products(period_sort_key);
            CREATE INDEX IF NOT EXISTS idx_products_master ON products(masterCategory);
            CREATE INDEX IF NOT EXISTS idx_products_article ON products(articleType);
            CREATE INDEX IF NOT EXISTS idx_products_colour ON products(baseColour);

            CREATE TABLE IF NOT EXISTS image_status (
                product_id INTEGER PRIMARY KEY REFERENCES products(id) ON DELETE CASCADE,
                filename TEXT NOT NULL,
                local_path TEXT,
                status TEXT NOT NULL,
                width INTEGER,
                height INTEGER,
                file_size_bytes INTEGER,
                error_message TEXT,
                validated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS ai_features (
                product_id INTEGER PRIMARY KEY REFERENCES products(id) ON DELETE CASCADE,
                blip_caption TEXT,
                caption_status TEXT DEFAULT 'pending',
                dominant_colors_json TEXT,
                primary_hex TEXT,
                complementary_hex_json TEXT,
                hashtags_json TEXT,
                cluster_id INTEGER,
                pca_x REAL,
                pca_y REAL,
                has_embedding INTEGER NOT NULL DEFAULT 0,
                updated_at TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_ai_cluster ON ai_features(cluster_id);

            CREATE TABLE IF NOT EXISTS pipeline_runs (
                run_id INTEGER PRIMARY KEY AUTOINCREMENT,
                agent_name TEXT NOT NULL,
                status TEXT NOT NULL,
                processed_count INTEGER NOT NULL DEFAULT 0,
                success_count INTEGER NOT NULL DEFAULT 0,
                failed_count INTEGER NOT NULL DEFAULT 0,
                skipped_count INTEGER NOT NULL DEFAULT 0,
                duration_sec REAL,
                details_json TEXT,
                started_at TEXT NOT NULL,
                finished_at TEXT
            );

            CREATE TABLE IF NOT EXISTS agent_logs (
                log_id INTEGER PRIMARY KEY AUTOINCREMENT,
                agent_name TEXT NOT NULL,
                level TEXT NOT NULL,
                product_id INTEGER,
                message TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS model_metrics (
                metric_id INTEGER PRIMARY KEY AUTOINCREMENT,
                model_name TEXT NOT NULL,
                task_type TEXT NOT NULL,
                metric_name TEXT NOT NULL,
                metric_value REAL,
                sample_size INTEGER,
                metadata_json TEXT,
                recorded_at TEXT NOT NULL
            );
            """
        )


def upsert_products(df: pd.DataFrame, db_path: Path | str = DB_PATH) -> int:
    """Upsert cleaned product records into SQLite without fabricating rows."""
    init_db(db_path)
    now = utc_now_iso()
    rows = []
    for rec in df.to_dict(orient="records"):
        rows.append(
            (
                int(rec["id"]),
                str(rec["filename"]),
                None if pd.isna(rec["link"]) else str(rec["link"]),
                str(rec["gender"]),
                str(rec["masterCategory"]),
                str(rec["subCategory"]),
                str(rec["articleType"]),
                str(rec["baseColour"]),
                str(rec["season"]),
                int(rec["year"]),
                str(rec["usage"]),
                str(rec["productDisplayName"]),
                str(rec["period"]),
                int(rec["period_sort_key"]),
                int(bool(rec.get("is_valid_link", False))),
                int(bool(rec.get("is_duplicate_meta", False))),
                now,
            )
        )
    with get_connection(db_path) as conn:
        conn.executemany(
            """
            INSERT INTO products (
                id, filename, link, gender, masterCategory, subCategory,
                articleType, baseColour, season, year, usage, productDisplayName,
                period, period_sort_key, is_valid_link, is_duplicate_meta, cleaned_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                filename=excluded.filename,
                link=excluded.link,
                gender=excluded.gender,
                masterCategory=excluded.masterCategory,
                subCategory=excluded.subCategory,
                articleType=excluded.articleType,
                baseColour=excluded.baseColour,
                season=excluded.season,
                year=excluded.year,
                usage=excluded.usage,
                productDisplayName=excluded.productDisplayName,
                period=excluded.period,
                period_sort_key=excluded.period_sort_key,
                is_valid_link=excluded.is_valid_link,
                is_duplicate_meta=excluded.is_duplicate_meta,
                cleaned_at=excluded.cleaned_at
            """,
            rows,
        )
    return len(rows)


def upsert_image_status(records: list[dict[str, Any]], db_path: Path | str = DB_PATH) -> int:
    """Persist validated image statuses to SQLite."""
    if not records:
        return 0
    now = utc_now_iso()
    rows = [
        (
            int(r["product_id"]),
            str(r["filename"]),
            r.get("local_path"),
            str(r["status"]),
            r.get("width"),
            r.get("height"),
            r.get("file_size_bytes"),
            r.get("error_message"),
            r.get("validated_at", now),
        )
        for r in records
    ]
    with get_connection(db_path) as conn:
        conn.executemany(
            """
            INSERT INTO image_status (
                product_id, filename, local_path, status, width, height,
                file_size_bytes, error_message, validated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(product_id) DO UPDATE SET
                filename=excluded.filename,
                local_path=excluded.local_path,
                status=excluded.status,
                width=excluded.width,
                height=excluded.height,
                file_size_bytes=excluded.file_size_bytes,
                error_message=excluded.error_message,
                validated_at=excluded.validated_at
            """,
            rows,
        )
    return len(rows)


def upsert_ai_feature(
    product_id: int,
    *,
    blip_caption: str | None = None,
    caption_status: str | None = None,
    dominant_colors: list[dict[str, Any]] | None = None,
    primary_hex: str | None = None,
    complementary_hex: list[str] | None = None,
    hashtags: list[str] | None = None,
    cluster_id: int | None = None,
    pca_x: float | None = None,
    pca_y: float | None = None,
    has_embedding: int | None = None,
    db_path: Path | str = DB_PATH,
) -> None:
    """Upsert partial or full AI enrichments for a product."""
    now = utc_now_iso()
    with get_connection(db_path) as conn:
        existing = conn.execute(
            "SELECT * FROM ai_features WHERE product_id = ?", (int(product_id),)
        ).fetchone()
        if existing is None:
            conn.execute(
                """
                INSERT INTO ai_features (
                    product_id, blip_caption, caption_status, dominant_colors_json,
                    primary_hex, complementary_hex_json, hashtags_json,
                    cluster_id, pca_x, pca_y, has_embedding, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    int(product_id),
                    blip_caption,
                    caption_status or "pending",
                    json.dumps(dominant_colors) if dominant_colors is not None else None,
                    primary_hex,
                    json.dumps(complementary_hex) if complementary_hex is not None else None,
                    json.dumps(hashtags) if hashtags is not None else None,
                    cluster_id,
                    pca_x,
                    pca_y,
                    int(has_embedding or 0),
                    now,
                ),
            )
        else:
            conn.execute(
                """
                UPDATE ai_features SET
                    blip_caption = COALESCE(?, blip_caption),
                    caption_status = COALESCE(?, caption_status),
                    dominant_colors_json = COALESCE(?, dominant_colors_json),
                    primary_hex = COALESCE(?, primary_hex),
                    complementary_hex_json = COALESCE(?, complementary_hex_json),
                    hashtags_json = COALESCE(?, hashtags_json),
                    cluster_id = COALESCE(?, cluster_id),
                    pca_x = COALESCE(?, pca_x),
                    pca_y = COALESCE(?, pca_y),
                    has_embedding = COALESCE(?, has_embedding),
                    updated_at = ?
                WHERE product_id = ?
                """,
                (
                    blip_caption,
                    caption_status,
                    json.dumps(dominant_colors) if dominant_colors is not None else None,
                    primary_hex,
                    json.dumps(complementary_hex) if complementary_hex is not None else None,
                    json.dumps(hashtags) if hashtags is not None else None,
                    cluster_id,
                    pca_x,
                    pca_y,
                    has_embedding,
                    now,
                    int(product_id),
                ),
            )


def bulk_update_clusters(
    assignments: list[tuple[int, int, float, float]],
    db_path: Path | str = DB_PATH,
) -> None:
    """Persist K-Means cluster assignments and 2D PCA coordinates."""
    now = utc_now_iso()
    with get_connection(db_path) as conn:
        for product_id, cluster_id, pca_x, pca_y in assignments:
            conn.execute(
                """
                INSERT INTO ai_features (product_id, cluster_id, pca_x, pca_y, updated_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(product_id) DO UPDATE SET
                    cluster_id = excluded.cluster_id,
                    pca_x = excluded.pca_x,
                    pca_y = excluded.pca_y,
                    updated_at = excluded.updated_at
                """,
                (int(product_id), int(cluster_id), float(pca_x), float(pca_y), now),
            )


def log_agent_event(
    agent_name: str,
    level: str,
    message: str,
    product_id: int | None = None,
    db_path: Path | str = DB_PATH,
) -> None:
    """Write a structured agent execution log entry."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO agent_logs (agent_name, level, product_id, message, created_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (agent_name, level.upper(), product_id, message, utc_now_iso()),
        )


def record_pipeline_run(
    agent_name: str,
    status: str,
    processed_count: int = 0,
    success_count: int = 0,
    failed_count: int = 0,
    skipped_count: int = 0,
    duration_sec: float = 0.0,
    details: dict[str, Any] | None = None,
    started_at: str | None = None,
    db_path: Path | str = DB_PATH,
) -> int:
    """Insert a pipeline run execution record."""
    init_db(db_path)
    now = utc_now_iso()
    with get_connection(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO pipeline_runs (
                agent_name, status, processed_count, success_count, failed_count,
                skipped_count, duration_sec, details_json, started_at, finished_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                agent_name,
                status,
                processed_count,
                success_count,
                failed_count,
                skipped_count,
                round(float(duration_sec), 3),
                json.dumps(details or {}),
                started_at or now,
                now,
            ),
        )
        return int(cur.lastrowid)


def record_model_metric(
    model_name: str,
    task_type: str,
    metric_name: str,
    metric_value: float | None,
    sample_size: int | None = None,
    metadata: dict[str, Any] | None = None,
    db_path: Path | str = DB_PATH,
) -> None:
    """Store model evaluation or latency metric in SQLite."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO model_metrics (
                model_name, task_type, metric_name, metric_value,
                sample_size, metadata_json, recorded_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                model_name,
                task_type,
                metric_name,
                metric_value,
                sample_size,
                json.dumps(metadata or {}),
                utc_now_iso(),
            ),
        )


def load_catalog_df(db_path: Path | str = DB_PATH) -> pd.DataFrame:
    """Load joined products, image status, and AI features as a DataFrame."""
    init_db(db_path)
    query = """
        SELECT
            p.*,
            i.local_path,
            COALESCE(i.status, 'not_checked') AS image_status,
            i.width AS image_width,
            i.height AS image_height,
            i.file_size_bytes,
            i.error_message AS image_error,
            a.blip_caption,
            COALESCE(a.caption_status, 'pending') AS caption_status,
            a.dominant_colors_json,
            a.primary_hex,
            a.complementary_hex_json,
            a.hashtags_json,
            a.cluster_id,
            a.pca_x,
            a.pca_y,
            COALESCE(a.has_embedding, 0) AS has_embedding
        FROM products p
        LEFT JOIN image_status i ON p.id = i.product_id
        LEFT JOIN ai_features a ON p.id = a.product_id
        ORDER BY p.period_sort_key ASC, p.id ASC
    """
    with get_connection(db_path) as conn:
        return pd.read_sql_query(query, conn)


def load_pipeline_runs(limit: int = 50, db_path: Path | str = DB_PATH) -> pd.DataFrame:
    """Return recent pipeline run records."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        return pd.read_sql_query(
            "SELECT * FROM pipeline_runs ORDER BY run_id DESC LIMIT ?",
            conn,
            params=(int(limit),),
        )


def load_agent_logs(limit: int = 100, db_path: Path | str = DB_PATH) -> pd.DataFrame:
    """Return recent agent logs."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        return pd.read_sql_query(
            "SELECT * FROM agent_logs ORDER BY log_id DESC LIMIT ?",
            conn,
            params=(int(limit),),
        )


def load_model_metrics(limit: int = 100, db_path: Path | str = DB_PATH) -> pd.DataFrame:
    """Return recent model evaluation & performance metrics."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        return pd.read_sql_query(
            "SELECT * FROM model_metrics ORDER BY metric_id DESC LIMIT ?",
            conn,
            params=(int(limit),),
        )
