"""Shared analysis helpers for XL spatial benchmarks and ROI overlays.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import geopandas as gpd
import networkx as nx
import numpy as np
import pandas as pd
import scanpy as sc
from networkx.readwrite import json_graph
from scipy.spatial.distance import pdist, squareform
from shapely.geometry import Polygon


def ensure_dir(path: str | Path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def load_scale_factor(scalefactors_json: str | Path) -> float:
    with open(scalefactors_json, encoding="utf-8") as handle:
        return float(json.load(handle)["tissue_hires_scalef"])


def dice_coefficient(set_a: set, set_b: set) -> float:
    if not set_a and not set_b:
        return 1.0
    if not set_a or not set_b:
        return 0.0
    return 2.0 * len(set_a & set_b) / (len(set_a) + len(set_b))


def get_barcode_column(df: pd.DataFrame, resolution: str = "8um") -> str:
    if resolution == "8um" and "barcode_008um" in df.columns:
        return "barcode_008um"
    if resolution == "16um" and "barcode_016um" in df.columns:
        return "barcode_016um"
    if resolution == "2um" and "barcode" in df.columns:
        return "barcode"
    for col in ("barcode_008um", "barcode_016um", "barcode"):
        if col in df.columns:
            return col
    raise KeyError("No barcode column found in dataframe.")


def load_cdr_table(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path, sep="\t", index_col=0)
    if "in_tissue" in df.columns:
        df = df[df["in_tissue"] > 0].copy()
    return df


def filter_valid_cdr(df: pd.DataFrame, cdr_col: str) -> pd.DataFrame:
    return df[
        df[cdr_col].notna()
        & (df[cdr_col] != "region_not_covered")
        & df[cdr_col].astype(str).str.isupper()
    ].copy()


def export_cdr12_from_xcr(
    xcr_df: pd.DataFrame,
    cdr1_output: str | Path,
    cdr2_output: str | Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    cdr1 = filter_valid_cdr(xcr_df, "nSeqImputedCDR1")
    cdr2 = filter_valid_cdr(xcr_df, "nSeqImputedCDR2")
    cdr1.to_csv(cdr1_output, sep="\t")
    cdr2.to_csv(cdr2_output, sep="\t")
    return cdr1, cdr2


def map_barcodes(
    clone_df: pd.DataFrame,
    barcode_mapping: pd.DataFrame,
    *,
    from_resolution: str = "square_002um",
) -> pd.DataFrame:
    out = clone_df.copy()
    mapping = barcode_mapping.set_index(from_resolution)
    out["barcode_cell"] = out["barcode"].astype(str) + "-1"
    if "square_008um" in mapping.columns:
        out["barcode_008um"] = out["barcode_cell"].map(mapping["square_008um"])
    if "square_016um" in mapping.columns:
        out["barcode_016um"] = out["barcode_cell"].map(mapping["square_016um"])
    if "cell_id" in mapping.columns:
        out["cell_id"] = out["barcode_cell"].map(mapping["cell_id"])
    return out


def compute_cdr_dice_per_sample(
    sample_configs: list[dict[str, Any]],
    *,
    resolutions: tuple[str, ...] = ("2um", "8um", "16um"),
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    comparisons = [
        ("CDR1", "CDR2", "cdr1", "cdr2"),
        ("CDR1", "CDR3", "cdr1", "clone"),
        ("CDR2", "CDR3", "cdr2", "clone"),
    ]
    for cfg in sample_configs:
        sample = cfg["sample"]
        cdr1 = load_cdr_table(cfg["cdr1_path"])
        cdr2 = load_cdr_table(cfg["cdr2_path"])
        cdr3 = load_cdr_table(cfg["clone_path"])
        tables = {"cdr1": cdr1, "cdr2": cdr2, "clone": cdr3}
        for resolution in resolutions:
            for left_name, right_name, left_key, right_key in comparisons:
                left_df = tables[left_key]
                right_df = tables[right_key]
                left_col = get_barcode_column(left_df, resolution)
                right_col = get_barcode_column(right_df, resolution)
                dice = dice_coefficient(
                    set(left_df[left_col].dropna().astype(str)),
                    set(right_df[right_col].dropna().astype(str)),
                )
                rows.append(
                    {
                        "sample": sample,
                        "resolution": resolution,
                        "comparison": f"{left_name}_vs_{right_name}",
                        "dice": dice,
                    }
                )
    return pd.DataFrame(rows)


def compute_chain_dice_per_sample(
    sample_configs: list[dict[str, Any]],
    *,
    resolution: str = "8um",
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    chain_pairs = [("IGH", "IGL"), ("IGH", "IGK")]
    for cfg in sample_configs:
        clone_df = load_cdr_table(cfg["clone_path"])
        if "topChains" not in clone_df.columns:
            continue
        barcode_col = get_barcode_column(clone_df, resolution)
        for chain_a, chain_b in chain_pairs:
            set_a = set(
                clone_df.loc[clone_df["topChains"] == chain_a, barcode_col].dropna().astype(str)
            )
            set_b = set(
                clone_df.loc[clone_df["topChains"] == chain_b, barcode_col].dropna().astype(str)
            )
            rows.append(
                {
                    "sample": cfg["sample"],
                    "resolution": resolution,
                    "comparison": f"{chain_a}_vs_{chain_b}",
                    "dice": dice_coefficient(set_a, set_b),
                }
            )
    return pd.DataFrame(rows)


def aggregate_dice_stats(dice_df: pd.DataFrame) -> pd.DataFrame:
    return (
        dice_df.groupby(["comparison", "resolution"], as_index=False)["dice"]
        .agg(mean="mean", std="std")
        .fillna({"std": 0.0})
    )


def compute_segmentation_metrics(clone_df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    clone_col = "clone" if "clone" in clone_df.columns else "clone_id"
    metrics: dict[str, pd.DataFrame] = {}

    for label, barcode_col in (
        ("Cell Segments", "cell_id"),
        ("8um Bins", "barcode_008um"),
    ):
        if barcode_col not in clone_df.columns:
            continue
        sub = clone_df.dropna(subset=[barcode_col]).copy()
        clone_per_barcode = sub.groupby(barcode_col)[clone_col].nunique()
        metrics[label] = pd.DataFrame(
            {
                "barcode_type": label,
                "unambiguous_barcodes": int((clone_per_barcode >= 1).sum()),
                "total_umis": len(sub),
                "unique_barcodes": sub[barcode_col].nunique(),
                "umi_per_barcode": len(sub) / max(sub[barcode_col].nunique(), 1),
                "clone_per_barcode": clone_per_barcode,
            }
        )
    return metrics


def aggregate_segmentation_across_samples(
    sample_metrics: dict[str, dict[str, pd.DataFrame]],
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for sample, metrics in sample_metrics.items():
        for barcode_type, metric_df in metrics.items():
            if "barcode_type" not in metric_df.columns:
                continue
            rows.append(
                {
                    "sample": sample,
                    "barcode_type": barcode_type,
                    "unambiguous_barcodes": metric_df["unambiguous_barcodes"].iloc[0],
                    "total_umis": metric_df["total_umis"].iloc[0],
                    "unique_barcodes": metric_df["unique_barcodes"].iloc[0],
                    "umi_per_barcode": metric_df["umi_per_barcode"].iloc[0],
                }
            )
    return pd.DataFrame(rows)


def load_microbiome_spatial(
    micro_path: str | Path,
    tax_ref_path: str | Path,
    *,
    taxon_corrections: dict[str, str] | None = None,
) -> pd.DataFrame:
    spatial_df = pd.read_csv(micro_path, sep="\t")
    spatial_df = spatial_df[spatial_df["barcode"].notna()].copy()
    if "is_mapped" in spatial_df.columns:
        spatial_df = spatial_df[spatial_df["is_mapped"] == "C"].copy()
    spatial_df = spatial_df.drop_duplicates(subset=["barcode", "umi", "tax"])

    tax_df = pd.read_csv(tax_ref_path, sep="\t", header=None, names=["tax", "Name", "type"])
    spatial_df = spatial_df.merge(tax_df, on="tax", how="left")
    spatial_df = spatial_df[spatial_df["type"] == "genus"].copy()
    spatial_df = spatial_df[~spatial_df["Name"].astype(str).str.contains("uncultured", case=False, na=False)]

    if taxon_corrections:
        spatial_df["Name"] = spatial_df["Name"].replace(taxon_corrections)
    return spatial_df


def top_genera(genus_df: pd.DataFrame, n: int = 10) -> list[str]:
    return genus_df["Name"].value_counts().head(n).index.tolist()


def load_clustered_h5ad(path: str | Path, sample: str | None = None) -> sc.AnnData:
    adata = sc.read_h5ad(path)
    if sample is not None and "sample" in adata.obs.columns:
        adata = adata[adata.obs["sample"] == sample].copy()
    if "pxl_col_in_fullres" in adata.obs.columns:
        adata.obsm["spatial"] = adata.obs[["pxl_col_in_fullres", "pxl_row_in_fullres"]].to_numpy()
    return adata


def scale_segmentations(
    geojson_path: str | Path,
    scale_factor: float,
) -> gpd.GeoDataFrame:
    segments = gpd.read_file(geojson_path)
    scaled = segments.copy()
    scaled["geometry"] = segments.geometry.scale(
        xfact=scale_factor, yfact=scale_factor, origin=(0, 0)
    )
    if "cell_id" in scaled.columns:
        scaled["cell_id"] = scaled["cell_id"].astype(int)
    scaled.attrs["scale_factor"] = scale_factor
    return scaled


def filter_roi_bbox(
    df: pd.DataFrame,
    x_range: tuple[float, float],
    y_range: tuple[float, float],
    *,
    scale_factor: float = 1.0,
    x_col: str = "pxl_col_in_fullres",
    y_col: str = "pxl_row_in_fullres",
) -> pd.DataFrame:
    x = df[x_col] * scale_factor
    y = df[y_col] * scale_factor
    return df[(x >= x_range[0]) & (x <= x_range[1]) & (y >= y_range[0]) & (y <= y_range[1])].copy()


def filter_roi_segments(
    segments: gpd.GeoDataFrame,
    x_range: tuple[float, float],
    y_range: tuple[float, float],
) -> gpd.GeoDataFrame:
    bbox = Polygon(
        [
            (x_range[0], y_range[0]),
            (x_range[1], y_range[0]),
            (x_range[1], y_range[1]),
            (x_range[0], y_range[1]),
        ]
    )
    return segments[segments.geometry.intersects(bbox)].copy()


def filter_expanded_clones(
    clone_df: pd.DataFrame,
    *,
    min_count: int = 3,
    clone_col: str = "clone_family",
) -> pd.DataFrame:
    counts = clone_df[clone_col].value_counts()
    keep = counts[counts > min_count].index
    return clone_df[clone_df[clone_col].isin(keep)].copy()


def add_germline_and_full_seq(
    cdr123_df: pd.DataFrame,
    fr2_constant_reference_file: str | Path,
    cdr_germline_reference_file: str | Path,
) -> pd.DataFrame:
    cdr_ref_df = pd.read_csv(cdr_germline_reference_file, index_col=0)
    const_ref_df = pd.read_csv(fr2_constant_reference_file, sep=",", index_col=0)
    v_genes = cdr123_df["V_gene"] if "V_gene" in cdr123_df.columns else cdr123_df.index.get_level_values(0)
    fr2_seqs = const_ref_df.loc[v_genes, "FR2"]
    cdr1_ref = cdr_ref_df.loc[v_genes, "CDR1"]
    cdr2_ref = cdr_ref_df.loc[v_genes, "CDR2"]
    out = cdr123_df.copy()
    out["full_seq"] = (
        out["nSeqImputedCDR1"].fillna("").astype(str)
        + fr2_seqs.reset_index(drop=True).astype(str)
        + out["nSeqImputedCDR2"].fillna("").astype(str)
    )
    out["germline"] = (cdr1_ref.reset_index(drop=True).astype(str) + fr2_seqs.reset_index(drop=True).astype(str) + cdr2_ref.reset_index(drop=True).astype(str))
    return out


def filter_clone_families_for_lineage(
    cdr123_df: pd.DataFrame,
    *,
    min_unique: int = 2,
    min_count: int = 10,
) -> pd.DataFrame:
    nunique = cdr123_df.groupby("clone_family")["full_seq"].nunique()
    counts = cdr123_df.groupby("clone_family")["full_seq"].size()
    keep = nunique[nunique >= min_unique].index.intersection(counts[counts >= min_count].index)
    filtered = cdr123_df[cdr123_df["clone_family"].isin(keep)].copy()
    filtered = filtered.drop_duplicates(["full_seq", "clone_family"])
    filtered["sequence_id"] = filtered.groupby("clone_family").cumcount() + 1
    return filtered


def compute_lineage_spatial_distances(
    cdr123_df: pd.DataFrame,
    tree_dir: str | Path,
    *,
    top_n: int = 500,
) -> pd.DataFrame:
    tree_dir = Path(tree_dir)
    families = cdr123_df["clone_family"].value_counts().head(top_n).index
    rows: list[dict[str, Any]] = []

    for family in families:
        tree_json = tree_dir / f"{family}.tree.json"
        if not tree_json.exists():
            continue
        with open(tree_json, encoding="utf-8") as handle:
            tree = json_graph.node_link_graph(json.load(handle))
        node_pos = {node: tree.nodes[node].get("pos", (0.0, 0.0))[1] for node in tree.nodes()}
        sub = cdr123_df[cdr123_df["clone_family"] == family].copy()
        sub["node_name"] = "SEQ" + sub["sequence_id"].astype(int).astype(str)
        sub = sub[sub["node_name"].isin(node_pos)].copy()
        if sub.empty:
            continue
        sub["node_pos"] = sub["node_name"].map(node_pos)
        coords = sub[["pxl_col_in_fullres", "pxl_row_in_fullres"]].to_numpy(dtype=float)
        if len(coords) < 2:
            continue
        dist_mat = squareform(pdist(coords))
        sub = sub.reset_index(drop=True)
        sub["pairwise_dist"] = [dist_mat[i].mean() for i in range(len(sub))]
        for position in sorted(sub["node_pos"].unique()):
            ref = sub[sub["node_pos"] == 1]
            at_pos = sub[sub["node_pos"] == position]
            if ref.empty or at_pos.empty:
                continue
            ref_coords = ref[["pxl_col_in_fullres", "pxl_row_in_fullres"]].to_numpy(dtype=float)
            pos_coords = at_pos[["pxl_col_in_fullres", "pxl_row_in_fullres"]].to_numpy(dtype=float)
            dists = np.linalg.norm(pos_coords[:, None, :] - ref_coords[None, :, :], axis=2).mean(axis=1)
            rows.append(
                {
                    "clone_family": family,
                    "node_pos": position,
                    "mean_distance": float(np.mean(dists)),
                    "n_sequences": len(at_pos),
                }
            )
    return pd.DataFrame(rows)


def assign_depth_tertiles(dist_lineage_df: pd.DataFrame) -> pd.DataFrame:
    out = dist_lineage_df.copy()
    max_pos = out.groupby("clone_family")["node_pos"].transform("max")
    out["group"] = pd.cut(
        out["node_pos"] / max_pos.replace(0, np.nan),
        bins=[0, 1 / 3, 2 / 3, 1.0],
        labels=["Low", "Medium", "High"],
        include_lowest=True,
    )
    return out
