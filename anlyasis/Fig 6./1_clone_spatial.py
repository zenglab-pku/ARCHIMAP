"""Shared helpers for B-lymphoma clone spatial overlays and phenotype analysis.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import scanpy as sc
from scipy.stats import fisher_exact, mannwhitneyu


def ensure_dir(path: str | Path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def load_scale_factor(scalefactors_json: str | Path) -> float:
    with open(scalefactors_json, encoding="utf-8") as handle:
        return float(json.load(handle)["tissue_hires_scalef"])


def load_bcr_table(path: str | Path) -> pd.DataFrame:
    return pd.read_csv(path, sep="\t", index_col=0)


def load_tcr_table(path: str | Path) -> pd.DataFrame:
    return pd.read_csv(path, sep="\t", index_col=0)


def load_spatial_positions(parquet_path: str | Path) -> pd.DataFrame:
    return pd.read_parquet(parquet_path).set_index("barcode")


def attach_pixel_coords(
    bcr_df: pd.DataFrame,
    spatial_df: pd.DataFrame,
    *,
    barcode_suffix: str = "-1",
) -> pd.DataFrame:
    out = bcr_df.copy()
    out["barcode_key"] = out["barcode"].astype(str) + barcode_suffix
    for col in ("pxl_col_in_fullres", "pxl_row_in_fullres", "in_tissue"):
        if col in spatial_df.columns:
            out[col] = out["barcode_key"].map(spatial_df[col])
    return out


def attach_resolution_barcode(
    df: pd.DataFrame,
    barcode_mapping: pd.DataFrame,
    *,
    from_col: str = "square_002um",
    to_col: str = "square_016um",
) -> pd.DataFrame:
    mapping = barcode_mapping.set_index(from_col)
    out = df.copy()
    key = out["barcode"].astype(str) + "-1"
    out[to_col] = key.map(mapping[to_col])
    return out


def label_lymphoma_normal(
    df: pd.DataFrame,
    lymphoma_clones: list[str],
    *,
    clone_col: str = "clone_family",
    label_col: str = "bcr_type",
) -> pd.DataFrame:
    out = df.copy()
    out[label_col] = np.where(out[clone_col].isin(lymphoma_clones), "Lymphoma", "Normal")
    return out


def label_cluster(
    bcr_df: pd.DataFrame,
    adata: sc.AnnData,
    sample: str,
    *,
    resolution_col: str = "square_016um",
    cluster_col: str = "cluster",
) -> pd.DataFrame:
    sample_adata = adata[adata.obs["sample"] == sample].copy() if "sample" in adata.obs else adata
    cluster_map = sample_adata.obs[cluster_col].astype(str)
    cluster_map.index = sample_adata.obs_names
    out = bcr_df.copy()
    out["cluster"] = out[resolution_col].map(cluster_map)
    out["cluster_name"] = "N" + (out["cluster"].astype(float) + 1).astype(int).astype(str)
    return out


def make_64um_bins(
    obs_df: pd.DataFrame,
    diameter: float,
    *,
    factor: int = 32,
    x_col: str = "pxl_col_in_fullres",
    y_col: str = "pxl_row_in_fullres",
) -> pd.Series:
    step = diameter * factor
    row_bin = (obs_df[y_col] // step).astype(int)
    col_bin = (obs_df[x_col] // step).astype(int)
    return row_bin.astype(str) + "_" + col_bin.astype(str)


def extract_gene_expression(
    adata: sc.AnnData,
    gene: str,
    *,
    sample: str | None = None,
) -> pd.Series:
    sub = adata[adata.obs["sample"] == sample].copy() if sample and "sample" in adata.obs else adata
    if gene not in sub.var_names:
        raise KeyError(f"Gene {gene} not found in AnnData.")
    values = sub[:, gene].X
    if hasattr(values, "toarray"):
        values = values.toarray()
    return pd.Series(np.asarray(values).ravel(), index=sub.obs_names, name=gene)


def compare_cd38_lymphoma_normal(
    plot_df: pd.DataFrame,
    *,
    cd38_col: str = "CD38",
    group_col: str = "bcr_type",
) -> tuple[float, float]:
    lymphoma = plot_df.loc[plot_df[group_col] == "Lymphoma", cd38_col].dropna()
    normal = plot_df.loc[plot_df[group_col] == "Normal", cd38_col].dropna()
    stat = mannwhitneyu(lymphoma, normal, alternative="two-sided")
    return float(stat.statistic), float(stat.pvalue)


def aggregate_cluster_bcr_counts(
    plot_df: pd.DataFrame,
    *,
    cluster_col: str = "cluster_name",
    type_col: str = "bcr_type",
) -> pd.DataFrame:
    return (
        plot_df.groupby([cluster_col, type_col])
        .size()
        .reset_index(name="count")
    )


def fisher_tcr_enrichment(
    tcr_df: pd.DataFrame,
    malignant_clusters: list[str],
    *,
    clone_col: str = "clone_id",
    cluster_col: str = "cluster_name",
    log2_or_threshold: float = 0.5,
    p_threshold: float = 0.05,
) -> pd.DataFrame:
    malignant_mask = tcr_df[cluster_col].isin(malignant_clusters)
    rows: list[dict[str, Any]] = []
    for clone_id in tcr_df[clone_col].dropna().unique():
        clone_mask = tcr_df[clone_col] == clone_id
        table = pd.crosstab(clone_mask, malignant_mask)
        if table.shape != (2, 2):
            continue
        odds_ratio, p_value = fisher_exact(table.values)
        log2_or = np.log2(odds_ratio) if odds_ratio > 0 else 0.0
        rows.append(
            {
                clone_col: clone_id,
                "odds_ratio": odds_ratio,
                "log2_or": log2_or,
                "p_value": p_value,
            }
        )
    result = pd.DataFrame(rows)
    if result.empty:
        return result
    return result[
        (result["log2_or"].abs() > log2_or_threshold) & (result["p_value"] < p_threshold)
    ].copy()


def score_tcell_markers(
    adata: sc.AnnData,
    marker_dict: dict[str, list[str]],
) -> pd.DataFrame:
    scores = {}
    for program, genes in marker_dict.items():
        present = [g for g in genes if g in adata.var_names]
        if not present:
            continue
        sc.tl.score_genes(adata, present, score_name=program)
        scores[program] = adata.obs[program]
    return pd.DataFrame(scores, index=adata.obs_names)


def crop_roi(
    df: pd.DataFrame,
    *,
    min_x: float,
    min_y: float,
    size: float,
    scale_factor: float = 1.0,
    x_col: str = "pxl_col_in_fullres",
    y_col: str = "pxl_row_in_fullres",
) -> pd.DataFrame:
    x = df[x_col] * scale_factor
    y = df[y_col] * scale_factor
    return df[
        (x >= min_x)
        & (x <= min_x + size)
        & (y >= min_y)
        & (y <= min_y + size)
    ].copy()
