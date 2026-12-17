"""K-Means clustering on FashionCLIP embeddings with Silhouette evaluation and 2D PCA."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

from src.config import CLUSTER_MODEL_PATH, DB_PATH
from src.database import bulk_update_clusters, log_agent_event, record_model_metric


def evaluate_k_range(
    embeddings: np.ndarray,
    k_values: list[int] | None = None,
) -> pd.DataFrame:
    """Evaluate inertia and Silhouette score across candidate k values."""
    if embeddings.shape[0] < 6:
        return pd.DataFrame(columns=["k", "inertia", "silhouette"])

    ks = k_values or [4, 6, 8, 10, 12]
    n_samples = embeddings.shape[0]
    valid_ks = [k for k in ks if 2 <= k < n_samples]
    if not valid_ks:
        return pd.DataFrame(columns=["k", "inertia", "silhouette"])

    # PCA to <= 32 dims improves K-Means speed and stability on CPU
    n_comp = min(32, embeddings.shape[1], n_samples)
    reduced = PCA(n_components=n_comp, random_state=42).fit_transform(embeddings)

    # Subsample for silhouette if very large to keep CPU execution snappy
    eval_idx = np.arange(n_samples)
    if n_samples > 1500:
        rng = np.random.default_rng(42)
        eval_idx = rng.choice(n_samples, size=1500, replace=False)

    rows = []
    for k in valid_ks:
        km = KMeans(n_clusters=k, n_init=8, random_state=42)
        labels = km.fit_predict(reduced)
        sil = float(silhouette_score(reduced[eval_idx], labels[eval_idx], metric="cosine"))
        rows.append({"k": int(k), "inertia": round(float(km.inertia_), 3), "silhouette": round(sil, 4)})
    return pd.DataFrame(rows)


def fit_and_persist_clusters(
    embeddings: np.ndarray,
    product_ids: list[int],
    catalog_df: pd.DataFrame,
    n_clusters: int = 8,
    db_path: Path | str = DB_PATH,
    cache_path: Path = CLUSTER_MODEL_PATH,
) -> dict[str, Any]:
    """Train K-Means on real embeddings, evaluate silhouette, and save assignments."""
    n_samples = len(product_ids)
    if n_samples < 4 or embeddings.shape[0] != n_samples:
        raise ValueError("Embeddings and product_ids must match and contain >= 4 samples.")

    k = min(int(n_clusters), max(2, n_samples - 1))
    n_comp_cluster = min(32, embeddings.shape[1], n_samples)
    pca_cluster = PCA(n_components=n_comp_cluster, random_state=42)
    X_cluster = pca_cluster.fit_transform(embeddings)

    km = KMeans(n_clusters=k, n_init=10, random_state=42)
    labels = km.fit_predict(X_cluster)

    eval_idx = np.arange(n_samples)
    if n_samples > 1500:
        rng = np.random.default_rng(42)
        eval_idx = rng.choice(n_samples, size=1500, replace=False)
    sil = float(silhouette_score(X_cluster[eval_idx], labels[eval_idx], metric="cosine"))

    # 2D PCA coordinates for Plotly visualization
    coords_2d = PCA(n_components=2, random_state=42).fit_transform(embeddings)

    assignments = [
        (int(pid), int(lbl), float(coords_2d[i, 0]), float(coords_2d[i, 1]))
        for i, (pid, lbl) in enumerate(zip(product_ids, labels))
    ]
    bulk_update_clusters(assignments, db_path=db_path)

    # Identify representative products (closest to cluster center in PCA space)
    cat_lookup = catalog_df.set_index("id")
    cluster_summaries: list[dict[str, Any]] = []
    for cid in range(k):
        member_mask = labels == cid
        member_indices = np.where(member_mask)[0]
        if len(member_indices) == 0:
            continue
        centroid = km.cluster_centers_[cid]
        dists = np.linalg.norm(X_cluster[member_indices] - centroid, axis=1)
        rep_order = member_indices[np.argsort(dists)[:6]]
        rep_ids = [int(product_ids[idx]) for idx in rep_order]
        member_ids = [int(product_ids[idx]) for idx in member_indices]

        sub_meta = cat_lookup.loc[cat_lookup.index.intersection(member_ids)]
        top_master = (
            sub_meta["masterCategory"].mode().iloc[0] if not sub_meta.empty else "Mixed"
        )
        top_article = (
            sub_meta["articleType"].mode().iloc[0] if not sub_meta.empty else "Style"
        )
        top_colour = (
            sub_meta["baseColour"].mode().iloc[0] if not sub_meta.empty else "Multi"
        )
        cluster_summaries.append(
            {
                "cluster_id": int(cid),
                "size": int(len(member_ids)),
                "label": f"Cluster {cid}: {top_article} ({top_master})",
                "top_masterCategory": str(top_master),
                "top_articleType": str(top_article),
                "top_baseColour": str(top_colour),
                "representative_ids": rep_ids,
            }
        )

    summary_payload = {
        "n_clusters": int(k),
        "n_samples": int(n_samples),
        "silhouette_score": round(sil, 4),
        "inertia": round(float(km.inertia_), 3),
        "clusters": cluster_summaries,
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")

    record_model_metric(
        "KMeans",
        "clustering",
        "silhouette_score",
        round(sil, 4),
        sample_size=n_samples,
        metadata={"n_clusters": k, "inertia": round(float(km.inertia_), 3)},
        db_path=db_path,
    )
    log_agent_event(
        "ClusteringAgent",
        "INFO",
        f"Trained K-Means (k={k}) on {n_samples} embeddings; Silhouette={sil:.4f}",
        db_path=db_path,
    )
    return summary_payload
