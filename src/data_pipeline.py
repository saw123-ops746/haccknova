"""Dataset validation, cleaning, duplicate detection, and SQLite ingestion."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from src.config import DB_PATH, RAW_DATA_PATH, REQUIRED_CSV_COLUMNS, SEASON_ORDER
from src.database import log_agent_event, upsert_products


@dataclass
class DataValidationReport:
    """Summary of real dataset validation and cleaning results."""

    source_path: str
    raw_rows: int
    cleaned_rows: int
    missing_values_by_col: dict[str, int]
    duplicate_id_count: int
    duplicate_filename_count: int
    near_duplicate_meta_count: int
    invalid_link_count: int
    invalid_year_count: int
    periods_found: list[str]
    schema_valid: bool
    errors: list[str]


def is_valid_image_url(url: Any) -> bool:
    """Check whether a URL string is a usable HTTP/HTTPS image link."""
    if url is None or pd.isna(url):
        return False
    text = str(url).strip()
    if not text or text.lower() in {"undefined", "none", "null", "nan", "na"}:
        return False
    return text.startswith("http://") or text.startswith("https://")


def compute_period_sort_key(year: Any, season: Any) -> int:
    """Convert year + season into a deterministic chronological sort key."""
    try:
        yr = int(year)
    except (TypeError, ValueError):
        yr = 0
    s_order = SEASON_ORDER.get(str(season).strip(), 9)
    return yr * 10 + s_order


def validate_and_clean_dataset(
    csv_path: Path | str = RAW_DATA_PATH,
    db_path: Path | str = DB_PATH,
    persist_to_db: bool = True,
) -> tuple[pd.DataFrame, DataValidationReport]:
    """Load, validate, clean, deduplicate, and optionally persist the CSV dataset."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")

    df = pd.read_csv(path)
    raw_rows = len(df)
    errors: list[str] = []

    missing_cols = [c for c in REQUIRED_CSV_COLUMNS if c not in df.columns]
    if missing_cols:
        errors.append(f"Missing required columns: {missing_cols}")
        report = DataValidationReport(
            source_path=str(path),
            raw_rows=raw_rows,
            cleaned_rows=0,
            missing_values_by_col={},
            duplicate_id_count=0,
            duplicate_filename_count=0,
            near_duplicate_meta_count=0,
            invalid_link_count=0,
            invalid_year_count=0,
            periods_found=[],
            schema_valid=False,
            errors=errors,
        )
        return pd.DataFrame(), report

    missing_by_col = {col: int(df[col].isna().sum()) for col in df.columns}

    # Numeric validation for id and year; never invent synthetic rows
    df["id"] = pd.to_numeric(df["id"], errors="coerce")
    bad_id_mask = df["id"].isna()
    if bad_id_mask.any():
        errors.append(f"Dropped {int(bad_id_mask.sum())} rows with non-numeric/missing id.")
        df = df[~bad_id_mask].copy()
    df["id"] = df["id"].astype(int)

    df["year"] = pd.to_numeric(df["year"], errors="coerce")
    invalid_year_mask = df["year"].isna() | (df["year"] < 1990) | (df["year"] > 2030)
    invalid_year_count = int(invalid_year_mask.sum())
    if invalid_year_count > 0:
        errors.append(f"Dropped {invalid_year_count} rows with invalid year.")
        df = df[~invalid_year_mask].copy()
    df["year"] = df["year"].astype(int)

    # Clean string fields honestly: missing strings become "Unknown" (not fabricated values)
    text_cols = [
        "filename",
        "gender",
        "masterCategory",
        "subCategory",
        "articleType",
        "baseColour",
        "season",
        "usage",
        "productDisplayName",
        "period",
    ]
    for col in text_cols:
        df[col] = df[col].fillna("Unknown").astype(str).str.strip()
        df.loc[df[col] == "", col] = "Unknown"

    df["link"] = df["link"].astype(str).str.strip()
    df["is_valid_link"] = df["link"].apply(is_valid_image_url)
    invalid_link_count = int((~df["is_valid_link"]).sum())
    df.loc[~df["is_valid_link"], "link"] = None

    # Duplicate detection
    dup_id_count = int(df["id"].duplicated().sum())
    if dup_id_count > 0:
        df = df.drop_duplicates(subset=["id"], keep="first").copy()

    dup_filename_count = int(df["filename"].duplicated().sum())
    if dup_filename_count > 0:
        errors.append(f"Detected {dup_filename_count} duplicate filenames (kept unique ids).")

    meta_key = ["productDisplayName", "articleType", "baseColour", "season", "year"]
    df["is_duplicate_meta"] = df.duplicated(subset=meta_key, keep="first")
    near_dup_count = int(df["is_duplicate_meta"].sum())

    # Ensure filename matches id if missing, otherwise preserve real filename
    df["period"] = df.apply(
        lambda r: f"{r['year']}-{r['season']}" if r["period"] == "Unknown" else r["period"],
        axis=1,
    )
    df["period_sort_key"] = [
        compute_period_sort_key(yr, sn) for yr, sn in zip(df["year"], df["season"])
    ]
    df = df.sort_values(["period_sort_key", "id"]).reset_index(drop=True)

    periods_found = sorted(
        df[["period", "period_sort_key"]]
        .drop_duplicates()
        .sort_values("period_sort_key")["period"]
        .tolist()
    )

    if persist_to_db:
        upsert_products(df, db_path=db_path)
        log_agent_event(
            "DataPrepAgent",
            "INFO",
            f"Validated {raw_rows} rows -> {len(df)} clean records persisted to SQLite. "
            f"Invalid links: {invalid_link_count}, Near-dup metadata: {near_dup_count}.",
            db_path=db_path,
        )

    report = DataValidationReport(
        source_path=str(path),
        raw_rows=raw_rows,
        cleaned_rows=len(df),
        missing_values_by_col=missing_by_col,
        duplicate_id_count=dup_id_count,
        duplicate_filename_count=dup_filename_count,
        near_duplicate_meta_count=near_dup_count,
        invalid_link_count=invalid_link_count,
        invalid_year_count=invalid_year_count,
        periods_found=periods_found,
        schema_valid=True,
        errors=errors,
    )
    return df, report
