"""Shared helpers for HD Visium RCTD deconvolution.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
import scanpy as sc
import yaml
from scipy import sparse
from shapely.geometry import Polygon


def load_config(config_path: str | Path) -> dict[str, Any]:
    with open(config_path, encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def ensure_output_dir(path: str | Path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def ensure_integer_counts(matrix: sparse.csr_matrix) -> sparse.csr_matrix:
    matrix = matrix.copy()
    matrix.data = np.rint(matrix.data).astype(np.int64)
    matrix.eliminate_zeros()
    return matrix


def pick_count_layer(adata: sc.AnnData, layer: str | None = None) -> sparse.csr_matrix:
    if layer is not None:
        counts = adata.layers[layer]
    elif adata.raw is not None:
        counts = adata.raw.X
    else:
        counts = adata.X
    if sparse.issparse(counts):
        counts = counts.tocsr()
    else:
        counts = sparse.csr_matrix(counts)
    return ensure_integer_counts(counts.T.tocsr())


def load_hd_h5ad(h5ad_path: str | Path) -> sc.AnnData:
    adata = sc.read_h5ad(h5ad_path)
    if "spatial" not in adata.obsm:
        if {"pxl_col_in_fullres", "pxl_row_in_fullres"}.issubset(adata.obs.columns):
            adata.obsm["spatial"] = adata.obs[["pxl_col_in_fullres", "pxl_row_in_fullres"]].to_numpy()
        else:
            raise KeyError("Expected spatial coordinates in adata.obsm['spatial'].")
    return adata


def load_hd_spaceranger(
    sample_id: str,
    bin_size: str,
    spaceranger_root: str | Path,
) -> sc.AnnData:
    sample_dir = Path(spaceranger_root) / sample_id / "outs" / "binned_outputs" / bin_size
    adata = sc.read_visium(path=sample_dir, library_id=sample_id, load_images=True)
    adata.var_names_make_unique()
    adata.obs["sample"] = sample_id
    return adata


def load_spatial_from_config(cfg: dict[str, Any]) -> sc.AnnData:
    spatial_cfg = cfg["spatial"]
    if spatial_cfg["source"] == "h5ad":
        adata = load_hd_h5ad(spatial_cfg["h5ad_path"])
        sample = spatial_cfg.get("sample_id")
        if sample and "sample" in adata.obs.columns:
            adata = adata[adata.obs["sample"] == sample].copy()
        return adata
    if spatial_cfg["source"] == "spaceranger":
        return load_hd_spaceranger(
            sample_id=spatial_cfg["sample_id"],
            bin_size=spatial_cfg["bin_size"],
            spaceranger_root=spatial_cfg["spaceranger_root"],
        )
    raise ValueError(f"Unknown spatial source: {spatial_cfg['source']}")


def subset_for_demo(
    adata: sc.AnnData,
    *,
    sample: str | None = None,
    n_spots: int | None = None,
    min_counts: int | None = None,
    seed: int = 0,
) -> sc.AnnData:
    out = adata.copy()
    if sample is not None and "sample" in out.obs.columns:
        out = out[out.obs["sample"] == sample].copy()
    if min_counts is not None:
        totals = np.asarray(out.X.sum(axis=1)).ravel()
        out = out[totals >= min_counts].copy()
    if n_spots is not None and out.n_obs > int(n_spots):
        rng = np.random.default_rng(seed)
        idx = rng.choice(out.n_obs, size=int(n_spots), replace=False)
        out = out[idx].copy()
    return out


def infer_scale_factor(cfg: dict[str, Any]) -> float:
    seg_cfg = cfg["segmentation"]
    if seg_cfg.get("scale_factor") is not None:
        return float(seg_cfg["scale_factor"])
    json_path = seg_cfg.get("scalefactors_json")
    if json_path and Path(json_path).exists():
        with open(json_path, encoding="utf-8") as handle:
            return float(json.load(handle)["tissue_hires_scalef"])
    raise ValueError("Could not infer scale_factor from config.")


def _load_single_reference(source_cfg: dict[str, Any]) -> sc.AnnData:
    adata = sc.read_h5ad(source_cfg["h5ad_path"], backed="r")
    label_col = source_cfg["label_column"]
    mapping = source_cfg["celltype_map"]
    labels = adata.obs[label_col].astype(str)
    keep_mask = labels.isin(mapping)
    adata = adata[adata.obs_names[keep_mask.to_numpy()].tolist()].to_memory()
    if "geneSymbol" in adata.var.columns:
        symbols = adata.var["geneSymbol"].astype(str).replace("nan", np.nan)
        adata = adata[:, symbols.notna()].copy()
        adata.var_names = symbols[symbols.notna()].values
        adata.var_names_make_unique()
    adata.obs["rctd_celltype"] = adata.obs[label_col].astype(str).map(mapping)
    adata = adata[adata.obs["rctd_celltype"].notna()].copy()
    include_types = source_cfg.get("include_types")
    if include_types:
        adata = adata[adata.obs["rctd_celltype"].isin(include_types)].copy()
    return adata


def load_reference_adata(cfg: dict[str, Any]) -> sc.AnnData:
    ref_cfg = cfg["reference"]
    sources = ref_cfg.get("sources")
    if sources:
        return sc.concat([_load_single_reference(source) for source in sources], join="inner", merge="same")
    return _load_single_reference(ref_cfg)


def subsample_reference(
    ref_adata: sc.AnnData,
    cells_per_type: int,
    min_umi: int,
    seed: int,
    *,
    label_col: str = "rctd_celltype",
    cells_per_type_override: dict[str, int] | None = None,
) -> sc.AnnData:
    rng = np.random.default_rng(seed)
    totals = np.asarray(ref_adata.X.sum(axis=1)).ravel()
    ref_adata = ref_adata[totals >= min_umi].copy()
    override = cells_per_type_override or {}
    picked: list[int] = []
    for celltype in ref_adata.obs[label_col].unique():
        n_cells = int(override.get(celltype, cells_per_type))
        idx = np.where(ref_adata.obs[label_col].values == celltype)[0]
        if len(idx) > n_cells:
            idx = rng.choice(idx, size=n_cells, replace=False)
        picked.extend(idx.tolist())
    return ref_adata[picked].copy()


def reference_to_rctd_tables(ref_adata: sc.AnnData, label_col: str = "rctd_celltype"):
    counts = pick_count_layer(ref_adata)
    labels = ref_adata.obs[label_col].astype(str)
    numi = pd.Series(
        np.asarray(counts.sum(axis=0)).ravel().astype(int),
        index=ref_adata.obs_names,
        name="nUMI",
    )
    ref_df = pd.DataFrame.sparse.from_spmatrix(counts, index=ref_adata.var_names, columns=ref_adata.obs_names)
    return ref_df, labels, numi


def export_rctd_inputs(
    spatial_adata: sc.AnnData,
    ref_counts: pd.DataFrame,
    ref_labels: pd.Series,
    ref_numi: pd.Series,
    output_dir: str | Path,
    prefix: str,
) -> dict[str, Path]:
    output_dir = ensure_output_dir(output_dir)
    shared_genes = spatial_adata.var_names.intersection(ref_counts.index)
    if len(shared_genes) < 500:
        raise ValueError(f"Too few shared genes: {len(shared_genes)}")
    shared_genes = shared_genes.sort_values()
    spatial_adata = spatial_adata[:, shared_genes].copy()
    ref_counts = ref_counts.loc[shared_genes, ref_counts.columns]

    coords = pd.DataFrame(spatial_adata.obsm["spatial"], index=spatial_adata.obs_names, columns=["x", "y"])
    spatial_counts = pick_count_layer(spatial_adata)
    spatial_numi = pd.Series(
        np.asarray(spatial_counts.sum(axis=0)).ravel().astype(int),
        index=spatial_adata.obs_names,
        name="nUMI",
    )

    from scipy.io import mmwrite

    paths = {
        "spatial_counts": output_dir / f"{prefix}_spatial_counts.mtx",
        "spatial_genes": output_dir / f"{prefix}_spatial_genes.tsv",
        "spatial_barcodes": output_dir / f"{prefix}_spatial_barcodes.tsv",
        "spatial_coords": output_dir / f"{prefix}_spatial_coords.csv",
        "spatial_numi": output_dir / f"{prefix}_spatial_numi.csv",
        "ref_counts": output_dir / f"{prefix}_ref_counts.mtx",
        "ref_genes": output_dir / f"{prefix}_ref_genes.tsv",
        "ref_cells": output_dir / f"{prefix}_ref_cells.tsv",
        "ref_labels": output_dir / f"{prefix}_ref_labels.csv",
        "ref_numi": output_dir / f"{prefix}_ref_numi.csv",
    }
    ref_matrix = ref_counts.sparse.to_coo().tocsr() if hasattr(ref_counts, "sparse") else ref_counts
    mmwrite(paths["spatial_counts"], spatial_counts)
    mmwrite(paths["ref_counts"], ref_matrix)
    pd.Series(spatial_adata.var_names, name="gene").to_csv(paths["spatial_genes"], sep="\t", index=False, header=False)
    pd.Series(ref_counts.index, name="gene").to_csv(paths["ref_genes"], sep="\t", index=False, header=False)
    pd.Series(spatial_adata.obs_names, name="barcode").to_csv(paths["spatial_barcodes"], sep="\t", index=False, header=False)
    pd.Series(ref_counts.columns, name="cell").to_csv(paths["ref_cells"], sep="\t", index=False, header=False)
    coords.to_csv(paths["spatial_coords"])
    spatial_numi.to_csv(paths["spatial_numi"])
    ref_labels.to_frame().to_csv(paths["ref_labels"])
    ref_numi.to_csv(paths["ref_numi"])
    return paths


def run_rctd_rscript(
    input_dir: str | Path,
    prefix: str,
    *,
    max_cores: int = 4,
    doublet_mode: str = "doublet",
    script_path: str | Path | None = None,
) -> Path:
    if script_path is None:
        script_path = Path(__file__).with_name("3_rctd_run.R")
    cmd = ["Rscript", str(script_path), str(input_dir), prefix, str(max_cores), doublet_mode]
    subprocess.run(cmd, check=True)
    return Path(input_dir) / f"{prefix}_rctd_weights.csv"


def assign_rctd_first_type(
    weights: pd.DataFrame,
    plasma_min: float | None = None,
) -> tuple[pd.Series, pd.Series]:
    w = weights.astype(float)
    first_type = w.idxmax(axis=1, skipna=True)
    max_weight = w.max(axis=1)
    if plasma_min is not None and "Plasma" in w.columns:
        plasma_call = w["Plasma"] >= plasma_min
        first_type = first_type.where(~plasma_call, "Plasma")
        max_weight = max_weight.where(~plasma_call, w["Plasma"])
    return first_type, max_weight


def load_cell_matrix(h5_path: str | Path) -> sc.AnnData:
    adata = sc.read_10x_h5(str(h5_path))
    adata.var_names_make_unique()
    return adata


def parse_cell_id_from_obs(adata: sc.AnnData) -> pd.Series:
    if "cell_id" in adata.obs.columns:
        return adata.obs["cell_id"].astype(int)
    return adata.obs_names.to_series().str.split("_").str[1].str.split("-").str[0].astype(int)


def load_scaled_segmentations(cfg: dict[str, Any]) -> gpd.GeoDataFrame:
    seg_cfg = cfg["segmentation"]
    scale_factor = infer_scale_factor(cfg)
    segments = gpd.read_file(seg_cfg["geojson_path"])
    scaled = segments.copy()
    scaled["geometry"] = segments.geometry.scale(xfact=scale_factor, yfact=scale_factor, origin=(0, 0))
    scaled["cell_id"] = scaled["cell_id"].astype(int)
    scaled.attrs["scale_factor"] = scale_factor
    return scaled


def filter_segmentations_roi(segments: gpd.GeoDataFrame, cfg: dict[str, Any]) -> gpd.GeoDataFrame:
    roi = cfg["segmentation"].get("roi", {})
    if not roi.get("enabled", False):
        return segments.copy()
    bbox = Polygon(
        [
            (roi["x_min"], roi["y_min"]),
            (roi["x_max"], roi["y_min"]),
            (roi["x_max"], roi["y_max"]),
            (roi["x_min"], roi["y_max"]),
        ]
    )
    return segments[segments.geometry.intersects(bbox)].copy()


def attach_rctd_to_segmentations(
    segments: gpd.GeoDataFrame,
    spatial_adata: sc.AnnData,
    weights: pd.DataFrame,
    plasma_min: float | None = None,
) -> gpd.GeoDataFrame:
    out = segments.copy()
    lookup = spatial_adata.obs[["cell_id"]].join(weights) if "cell_id" in spatial_adata.obs.columns else weights
    lookup = lookup.set_index("cell_id") if "cell_id" in lookup.columns else lookup
    weight_cols = [c for c in weights.columns if c in lookup.columns]
    for col in weight_cols:
        out[col] = out["cell_id"].map(lookup[col])
    out["rctd_first_type"], out["rctd_max_weight"] = assign_rctd_first_type(out[weight_cols].astype(float), plasma_min)
    return out


def prepare_rctd_demo(cfg: dict[str, Any]) -> tuple[sc.AnnData, sc.AnnData, dict[str, Path]]:
    spatial = load_spatial_from_config(cfg)
    spatial = subset_for_demo(
        spatial,
        sample=cfg["spatial"].get("sample_id"),
        n_spots=cfg["rctd"].get("max_spots"),
        min_counts=cfg["rctd"].get("min_counts"),
        seed=cfg["reference"]["seed"],
    )
    ref = load_reference_adata(cfg)
    ref = subsample_reference(
        ref,
        cells_per_type=cfg["reference"]["cells_per_type"],
        min_umi=cfg["reference"]["min_umi"],
        seed=cfg["reference"]["seed"],
        cells_per_type_override=cfg["reference"].get("cells_per_type_override"),
    )
    ref_counts, ref_labels, ref_numi = reference_to_rctd_tables(ref)
    paths = export_rctd_inputs(
        spatial,
        ref_counts,
        ref_labels,
        ref_numi,
        cfg["output_dir"],
        cfg["rctd"]["prefix"],
    )
    return spatial, ref, paths
