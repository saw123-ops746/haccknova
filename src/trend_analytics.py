"""Historical fashion trend analytics computed strictly from actual dataset records."""

from __future__ import annotations

from typing import Any

import pandas as pd


def compute_category_distribution(
    df: pd.DataFrame,
    column: str = "masterCategory",
    top_n: int = 15,
) -> pd.DataFrame:
    """Compute real counts and percentage shares for a metadata category."""
    if df.empty or column not in df.columns:
        return pd.DataFrame(columns=[column, "count", "share_pct"])
    counts = df[column].value_counts(dropna=False).head(top_n).reset_index()
    counts.columns = [column, "count"]
    total = float(len(df)) or 1.0
    counts["share_pct"] = (counts["count"] / total * 100.0).round(2)
    return counts


def compute_colour_trends(df: pd.DataFrame, top_n: int = 10) -> pd.DataFrame:
    """Compute period-by-period counts and shares for top colours."""
    if df.empty:
        return pd.DataFrame()
    top_colours = df["baseColour"].value_counts().head(top_n).index.tolist()
    sub = df[df["baseColour"].isin(top_colours)].copy()
    period_totals = df.groupby(["period_sort_key", "period"]).size().rename("period_total")
    grouped = (
        sub.groupby(["period_sort_key", "period", "baseColour"])
        .size()
        .rename("count")
        .reset_index()
        .merge(period_totals, on=["period_sort_key", "period"], how="left")
    )
    grouped["share_pct"] = (grouped["count"] / grouped["period_total"] * 100.0).round(2)
    return grouped.sort_values(["period_sort_key", "count"], ascending=[True, False]).reset_index(drop=True)


def compute_seasonal_trends(df: pd.DataFrame, group_col: str = "masterCategory") -> pd.DataFrame:
    """Compute seasonal distribution and percentage share per group."""
    if df.empty:
        return pd.DataFrame()
    season_totals = df.groupby("season").size().rename("season_total")
    grouped = (
        df.groupby(["season", group_col])
        .size()
        .rename("count")
        .reset_index()
        .merge(season_totals, on="season", how="left")
    )
    grouped["share_pct"] = (grouped["count"] / grouped["season_total"] * 100.0).round(2)
    return grouped.sort_values(["season", "count"], ascending=[True, False]).reset_index(drop=True)


def compute_period_comparison(
    df: pd.DataFrame,
    period_a: str,
    period_b: str,
    dimension: str = "articleType",
    min_sample_threshold: int = 5,
) -> pd.DataFrame:
    """Compare two historical periods with sample sizes and percentage changes."""
    if df.empty:
        return pd.DataFrame()
    df_a = df[df["period"] == period_a]
    df_b = df[df["period"] == period_b]
    n_a_total = len(df_a)
    n_b_total = len(df_b)

    cnt_a = df_a[dimension].value_counts().rename("count_a")
    cnt_b = df_b[dimension].value_counts().rename("count_b")
    comp = pd.concat([cnt_a, cnt_b], axis=1).fillna(0).astype(int).reset_index()
    comp.columns = [dimension, "count_a", "count_b"]

    comp["share_a_pct"] = (comp["count_a"] / max(1, n_a_total) * 100.0).round(2)
    comp["share_b_pct"] = (comp["count_b"] / max(1, n_b_total) * 100.0).round(2)
    comp["abs_change"] = comp["count_b"] - comp["count_a"]
    comp["share_diff_pp"] = (comp["share_b_pct"] - comp["share_a_pct"]).round(2)

    def _pct_change(row: pd.Series) -> float | None:
        if row["count_a"] == 0:
            return None
        return round(((row["count_b"] - row["count_a"]) / float(row["count_a"])) * 100.0, 2)

    comp["pct_change"] = comp.apply(_pct_change, axis=1)
    comp["sample_note"] = comp.apply(
        lambda r: (
            "Low sample size (n<5)"
            if max(r["count_a"], r["count_b"]) < min_sample_threshold
            else "Sufficient sample"
        ),
        axis=1,
    )
    return comp.sort_values("share_diff_pp", key=lambda s: s.abs(), ascending=False).reset_index(drop=True)


def summarize_dataset_timeline(df: pd.DataFrame) -> dict[str, Any]:
    """Return period coverage, sample sizes, and honest gap diagnostics."""
    if df.empty:
        return {"periods": [], "missing_years": [], "total_records": 0, "notes": ["Empty dataset"]}

    period_counts = (
        df.groupby(["period_sort_key", "period", "year", "season"])
        .size()
        .rename("sample_size")
        .reset_index()
        .sort_values("period_sort_key")
    )
    years_present = sorted(df["year"].unique().tolist())
    all_span = list(range(min(years_present), max(years_present) + 1))
    missing_years = [y for y in all_span if y not in years_present]

    notes = [
        f"Dataset spans {min(years_present)}–{max(years_present)} across {len(period_counts)} discrete seasonal periods.",
    ]
    if missing_years:
        notes.append(f"No historical records exist for year(s): {missing_years} (gap preserved, never interpolated).")
    capped_200 = int((period_counts["sample_size"] == 200).sum())
    if capped_200 > 0:
        notes.append(
            f"{capped_200} of {len(period_counts)} periods have exactly 200 sampled products; "
            "share (%) within period is more informative than raw volume for those periods."
        )

    return {
        "period_table": period_counts,
        "periods": period_counts["period"].tolist(),
        "years_present": years_present,
        "missing_years": missing_years,
        "total_records": int(len(df)),
        "notes": notes,
    }


def get_trending_color_palettes(df: pd.DataFrame, top_n: int = 6) -> list[dict[str, Any]]:
    """Return top trending colours from recent historical periods with HEX codes."""
    from src.color_engine import FASHION_COLOR_PALETTE, rgb_to_hex

    if df.empty:
        return []
    periods = sorted(df["period_sort_key"].unique().tolist())
    recent_cutoff = periods[max(0, len(periods) - 3)]
    recent_df = df[df["period_sort_key"] >= recent_cutoff]
    total_recent = max(1, len(recent_df))

    counts = recent_df["baseColour"].value_counts().head(top_n)
    palettes: list[dict[str, Any]] = []
    for color_name, cnt in counts.items():
        cname = str(color_name)
        rgb = FASHION_COLOR_PALETTE.get(cname, (100, 116, 139))
        palettes.append(
            {
                "name": cname,
                "hex": rgb_to_hex(rgb),
                "count": int(cnt),
                "share_pct": round(float(cnt) / total_recent * 100.0, 1),
            }
        )
    return palettes
