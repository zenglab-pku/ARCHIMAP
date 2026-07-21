"""Shared helpers for clone PHATE embedding and downstream analysis.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import scanpy as sc
from scipy.cluster.hierarchy import linkage
from scipy.spatial.distance import squareform
from scipy.stats import spearmanr
from sklearn.cluster import KMeans


def ensure_dir(path: str | Path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def deduplicate_smoothed_layer(
    bcr_data: sc.AnnData,
    *,
    layer: str = "smoothed",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    matrix = bcr_data.layers[layer]
    if hasattr(matrix, "toarray"):
        matrix = matrix.toarray()
    unique_rows, inverse_indices, unique_indices = np.unique(
        matrix, axis=0, return_inverse=True, return_index=True
    )
    return unique_rows, inverse_indices, unique_indices


def run_phate_embedding(
    smoothed_unique: np.ndarray,
    *,
    n_pca: int = 30,
    knn: int = 3,
    n_jobs: int = -2,
) -> np.ndarray:
    import phate

    operator = phate.PHATE(n_pca=n_pca, knn=knn, n_jobs=n_jobs)
    return operator.fit_transform(smoothed_unique)


def cluster_phate(
    phate_embedding: np.ndarray,
    *,
    n_clusters: int = 10,
    random_state: int = 42,
) -> np.ndarray:
    return KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10).fit_predict(phate_embedding)


def export_phate_csv(
    phate_embedding: np.ndarray,
    clusters: np.ndarray,
    obs_names: pd.Index,
    output_path: str | Path,
) -> Path:
    df = pd.DataFrame(
        {
            "phate_x": phate_embedding[:, 0],
            "phate_y": phate_embedding[:, 1],
            "phate_cluster": clusters,
        },
        index=obs_names,
    )
    df.to_csv(output_path)
    return Path(output_path)


def load_phate_embedding(bcr_data: sc.AnnData, csv_path: str | Path) -> sc.AnnData:
    phate_df = pd.read_csv(csv_path, index_col=0)
    bcr_data = bcr_data.copy()
    bcr_data.obsm["X_phate"] = phate_df[["phate_x", "phate_y"]].to_numpy()
    bcr_data.obs["phate_cluster"] = phate_df["phate_cluster"].astype(str)
    return bcr_data


def compute_weighted_distance(
    bcr_data: sc.AnnData,
    seq_distance_csv: str | Path,
    *,
    linkage_method: str = "average",
    linkage_metric: str = "cosine",
) -> pd.Series:
    dist_df = pd.read_csv(seq_distance_csv, index_col=0)
    condensed = squareform(dist_df.to_numpy(), checks=False)
    link = linkage(condensed, method=linkage_method, metric=linkage_metric)
    cluster_order = pd.Series(range(len(dist_df)), index=dist_df.index)
    weighted = cluster_order / cluster_order.max()
    return weighted.reindex(bcr_data.obs_names)


def reorder_clusters_by_distance(
    bcr_data: sc.AnnData,
    *,
    cluster_col: str = "phate_cluster",
    distance_col: str = "weighted_distance",
) -> sc.AnnData:
    out = bcr_data.copy()
    mean_dist = out.obs.groupby(cluster_col)[distance_col].mean().sort_values()
    mapping = {old: f"c{i+1}" for i, old in enumerate(mean_dist.index)}
    out.obs["cluster_phate_ordered"] = out.obs[cluster_col].map(mapping)
    return out


def spatial_aggregate(
    adata: sc.AnnData,
    diameter: float,
    *,
    agg_factor: int = 32,
    bcr_data: sc.AnnData | None = None,
) -> sc.AnnData:
    step = diameter * agg_factor
    obs = adata.obs.copy()
    obs["bin_id"] = (
        (obs["pxl_row_in_fullres"] // step).astype(int).astype(str)
        + "_"
        + (obs["pxl_col_in_fullres"] // step).astype(int).astype(str)
    )
    adata = adata.copy()
    adata.obs["bin_id"] = obs["bin_id"]
    grouped = adata.obs.groupby("bin_id").size()
    keep_bins = grouped[grouped > 0].index
    adata = adata[adata.obs["bin_id"].isin(keep_bins)].copy()
    if bcr_data is not None:
        bcr_data = bcr_data.copy()
        bcr_data.obs["bin_id"] = obs.reindex(bcr_data.obs_names)["bin_id"]
    return adata


def compute_cluster_proportions(
    adata: sc.AnnData,
    *,
    bin_col: str = "bin_id",
    cluster_col: str = "cluster_phate_ordered",
) -> pd.DataFrame:
    counts = adata.obs.groupby([bin_col, cluster_col]).size().unstack(fill_value=0)
    return counts.div(counts.sum(axis=1), axis=0)


def spearman_gene_distance_correlation(
    bcr_data: sc.AnnData,
    *,
    distance_col: str = "weighted_distance",
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    dist = bcr_data.obs[distance_col].astype(float)
    for gene in bcr_data.var_names:
        expr = np.asarray(bcr_data[:, gene].X).ravel()
        rho, pval = spearmanr(expr, dist)
        rows.append({"gene": gene, "spearman_r": rho, "p_value": pval})
    return pd.DataFrame(rows).sort_values("spearman_r", ascending=False)


def top_genes_for_go(corr_df: pd.DataFrame, n: int = 50, *, tail: str = "head") -> list[str]:
    if tail == "head":
        return corr_df.head(n)["gene"].tolist()
    return corr_df.tail(n)["gene"].tolist()
