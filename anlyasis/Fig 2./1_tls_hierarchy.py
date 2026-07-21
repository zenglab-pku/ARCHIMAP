"""Core analysis helpers for TLS hierarchy workflows.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
import scanpy as sc
from scipy.cluster.hierarchy import fcluster, leaves_list, linkage
from scipy.spatial.distance import cdist
from scipy.stats import fisher_exact
from shapely.geometry import MultiPolygon, Point, Polygon
from shapely.ops import unary_union


SAMPLE_LIST = [
    "libHD078C8",
    "libHD079C9",
    "libHD081C2",
    "libHD082B12",
    "libHD084C3",
    "libHD085B5",
]

CLUSTER_NAME_MAP = {
    0: "CAF-enriched",
    1: "Invasive Margin",
    2: "EMT Tumor Core",
    3: "Fibrogenic Stroma",
    4: "Necrotic Core",
    5: "Normal Mucosa",
    6: "Tumor Stroma",
    7: "Fibrosis Tumor Core",
    8: "TLSs",
    9: "Muscularis",
}

AGG_LABEL_COLORS = {
    "Tumor infiltrating": "indianred",
    "Tumor border": "plum",
    "Mucosal response": "khaki",
    "Lymphoid structure": "darkslateblue",
    "Fibroblasts": "darkseagreen",
}

MATURE_TLS_RULES = {
    "libHD078C8": "4",
    "libHD079C9": "1",
    "libHD085B5": "2",
}

EXTERNAL_DATA_ROOT = Path("/data200T")
DEFAULT_SPACERANGER_ROOT = EXTERNAL_DATA_ROOT / (
    "VisiumHD/hd_spacseq/haorui/new_spaceranger_out/chang_hd_out/spaceranger"
)


def load_spatial_metadata(
    sample: str,
    *,
    spaceranger_root: str | Path = DEFAULT_SPACERANGER_ROOT,
) -> dict[str, float]:
    """Return scale factor and spot diameter for a Visium HD sample."""
    json_path = (
        Path(spaceranger_root)
        / sample
        / "outs/binned_outputs/square_002um/spatial/scalefactors_json.json"
    )
    with open(json_path) as handle:
        meta = json.load(handle)
    return {
        "scale_factor": meta["tissue_hires_scalef"],
        "diameter": meta["spot_diameter_fullres"],
    }


def load_proportion_labels(
    sample: str,
    *,
    tables_dir: str | Path,
    receptor: str = "bcr",
) -> pd.DataFrame:
    """Load clone proportion labels for one sample."""
    path = Path(tables_dir) / f"{sample}.{receptor}.proportion_labels.tsv"
    df = pd.read_csv(path, sep="\t", index_col=0)
    if sample == "libHD078C8" and receptor == "bcr":
        df["agg_label"] = df["cluster_label"].map(
            {
                1: "Tumor infiltrating",
                2: "Tumor border",
                3: "Lymphoid structure",
                4: "Mucosal response",
            }
        )
    if sample == "libHD084C3" and "agg_label" in df.columns:
        df["agg_label"] = df["agg_label"].map(
            {
                "Lymphoid structure": "Tumor border",
                "Tumor infiltrating": "Tumor infiltrating",
            }
        )
    df["sample"] = sample
    return df


def merge_proportion_labels(
    samples: list[str],
    *,
    tables_dir: str | Path,
    receptor: str = "bcr",
) -> pd.DataFrame:
    """Concatenate proportion-label tables across samples."""
    frames = [
        load_proportion_labels(sample, tables_dir=tables_dir, receptor=receptor)
        for sample in samples
    ]
    merged = pd.concat(frames, axis=0)
    merged.fillna(0, inplace=True)
    return merged


def aggregate_um(
    adata: sc.AnnData,
    tbcr_df: pd.DataFrame,
    diameter: float,
    genes_to_include: list[str] | None = None,
) -> pd.DataFrame:
    """Merge T/BCR barcodes with spatial bins and optional gene expression."""
    genes_to_include = genes_to_include or []
    adata = adata.copy()
    tbcr_df = tbcr_df.copy()

    adata.obs["x_16um"] = adata.obs["pxl_col_in_fullres"] // diameter
    adata.obs["y_16um"] = adata.obs["pxl_row_in_fullres"] // diameter
    tbcr_df["x_16um"] = tbcr_df["pxl_col_in_fullres_shifted"] // diameter
    tbcr_df["y_16um"] = tbcr_df["pxl_row_in_fullres_shifted"] // diameter

    gene_df = pd.DataFrame(
        adata[:, genes_to_include].X.toarray(),
        index=adata.obs_names,
        columns=genes_to_include,
    )
    map_df = pd.concat([adata.obs, gene_df], axis=1).set_index(["x_16um", "y_16um"])
    merge_df = pd.merge(
        tbcr_df,
        map_df.reset_index(),
        on=["x_16um", "y_16um"],
        how="left",
    )
    merge_df.dropna(inplace=True)
    merge_df.set_index(merge_df.columns[0], inplace=True)
    return merge_df


def add_barcode_columns(
    merge_df: pd.DataFrame,
    diameter: float,
    *,
    row_col: str = "pxl_row_in_fullres_shifted",
    col_col: str = "pxl_col_in_fullres_shifted",
) -> pd.DataFrame:
    """Add 8um and 16um barcode identifiers to a merged T/BCR table."""
    merge_df = merge_df.copy()
    merge_df["8um_barcode"] = (
        (merge_df[row_col] // (diameter * 4)).astype(int).astype(str)
        + "_"
        + (merge_df[col_col] // (diameter * 4)).astype(int).astype(str)
    )
    merge_df["16um_barcode"] = (
        (merge_df[row_col] // (diameter * 8)).astype(int).astype(str)
        + "_"
        + (merge_df[col_col] // (diameter * 8)).astype(int).astype(str)
    )
    return merge_df


def compute_clone_cluster_proportions(
    merge_df: pd.DataFrame,
    *,
    tls_cluster: int = 8,
    min_clone_cells: int = 3,
    barcode_col: str = "8um_barcode",
) -> pd.DataFrame:
    """Return per-clone spatial-cluster proportions within TLS-associated clones."""
    clone_counts = merge_df[merge_df["cluster"] == tls_cluster]["clone"].value_counts()
    valid_clones = clone_counts[clone_counts >= min_clone_cells].index
    lymph_data = merge_df[merge_df["clone"].isin(valid_clones)].copy()
    proportion_df = (
        lymph_data.groupby(["clone", "cluster"])[barcode_col]
        .nunique()
        .reset_index()
        .pivot(index="clone", columns="cluster", values=barcode_col)
    )
    proportion_df = proportion_df.div(proportion_df.sum(axis=1), axis=0)
    return proportion_df


def hierarchy_cluster_and_label(
    proportion_df: pd.DataFrame,
    *,
    n_clusters: int = 4,
    annotation_labels: list[str] | None = None,
) -> tuple[pd.DataFrame, dict[int, str], list[str]]:
    """Cluster clones and assign infiltration labels via hierarchical clustering."""
    annotation_labels = annotation_labels or [
        "Tumor infiltrating",
        "Tumor border",
        "Lymphoid structure",
        "Mucosal response",
    ]
    values = proportion_df.fillna(0)
    z_matrix = linkage(values, method="average", metric="cosine")
    row_clusters = fcluster(z_matrix, t=n_clusters, criterion="maxclust")

    proportion_df_clustered = proportion_df.copy()
    proportion_df_clustered["cluster_label"] = row_clusters

    ordered_indices: list[str] = []
    for cluster_id in sorted(proportion_df_clustered["cluster_label"].unique()):
        subdf = proportion_df_clustered[
            proportion_df_clustered["cluster_label"] == cluster_id
        ].drop(columns=["cluster_label"])
        if len(subdf) == 1:
            ordered_indices.extend(subdf.index.tolist())
        else:
            z_sub = linkage(subdf.fillna(0), method="ward")
            ordered_indices.extend(subdf.index[leaves_list(z_sub)].tolist())
    ordered_indices = ordered_indices[::-1]

    cluster_labels = sorted(proportion_df_clustered["cluster_label"].unique())
    cluster_to_label = {
        cluster_id: annotation_labels[i]
        for i, cluster_id in enumerate(cluster_labels)
    }
    return proportion_df_clustered, cluster_to_label, ordered_indices


def build_tls_polygons(
    plot_data: pd.DataFrame,
    tls_bboxes: list[list[list[float]]],
    *,
    scale_factor: float,
    tls_cluster: int = 8,
    bins: int = 30,
    buffer: float = 10.0,
) -> gpd.GeoDataFrame:
    """Build TLS polygon geometries from ROI bounding boxes and cluster-8 cells."""
    tls_polys: list[Polygon | MultiPolygon] = []
    for tls_bbox in tls_bboxes:
        x_bounds, y_bounds = tls_bbox
        tls_data = plot_data[
            (plot_data["cluster"] == tls_cluster)
            & (
                plot_data["pxl_col_in_fullres_shifted"] * scale_factor
                > x_bounds[0]
            )
            & (
                plot_data["pxl_col_in_fullres_shifted"] * scale_factor
                < x_bounds[1]
            )
            & (
                plot_data["pxl_row_in_fullres_shifted"] * scale_factor
                > y_bounds[0]
            )
            & (
                plot_data["pxl_row_in_fullres_shifted"] * scale_factor
                < y_bounds[1]
            )
        ]
        x = tls_data["pxl_col_in_fullres_shifted"] * scale_factor
        y = tls_data["pxl_row_in_fullres_shifted"] * scale_factor
        hist, yedges, xedges = np.histogram2d(y, x, bins=bins)

        polys: list[Polygon] = []
        for row in range(len(hist)):
            for col in range(len(hist[0])):
                if hist[row][col] <= 0:
                    continue
                miny, maxy = xedges[col], xedges[col + 1]
                minx, maxx = yedges[row], yedges[row + 1]
                polys.append(
                    Polygon(
                        [
                            (miny, minx),
                            (miny, maxx),
                            (maxy, maxx),
                            (maxy, minx),
                        ]
                    ).buffer(buffer)
                )
        if not polys:
            continue
        merged = unary_union(polys)
        if isinstance(merged, MultiPolygon):
            merged = max(merged.geoms, key=lambda geom: geom.area)
        tls_polys.append(merged)

    return gpd.GeoDataFrame(
        {"TLS_id": [f"TLS_{i}" for i in range(1, len(tls_polys) + 1)]},
        geometry=tls_polys,
    )


def extract_tls_anndata(
    fdata: sc.AnnData,
    tls_polys: gpd.GeoDataFrame,
    *,
    scale_factor: float,
    tls_cluster: int = 8,
    genes: list[str] | None = None,
) -> sc.AnnData:
    """Subset AnnData to cells inside TLS polygons."""
    points = gpd.GeoDataFrame(
        fdata.obs,
        geometry=gpd.points_from_xy(
            fdata.obs["pxl_col_in_fullres"] * scale_factor,
            fdata.obs["pxl_row_in_fullres"] * scale_factor,
        ),
    )
    inside = np.zeros(len(points), dtype=bool)
    for _, row in tls_polys.iterrows():
        inside |= points.geometry.intersects(row.geometry).values
    subset = fdata[(fdata.obs["cluster"] == tls_cluster) & inside].copy()
    if genes:
        keep = [gene for gene in genes if gene in subset.var_names]
        subset = subset[:, keep].copy()
    return subset


def compute_clone_tls_proportions(
    plot_data: pd.DataFrame,
    tls_polys: gpd.GeoDataFrame,
    *,
    scale_factor: float,
    tls_cluster: int = 8,
    col_prefix: str = "TLS",
) -> pd.DataFrame:
    """Count clone abundance per TLS polygon and normalize by clone."""
    points = gpd.GeoDataFrame(
        plot_data,
        geometry=gpd.points_from_xy(
            plot_data["pxl_col_in_fullres_shifted"] * scale_factor,
            plot_data["pxl_row_in_fullres_shifted"] * scale_factor,
        ),
    )
    frames: list[pd.Series] = []
    for i, (_, tls_row) in enumerate(tls_polys.iterrows(), start=1):
        tls_data = plot_data[points.geometry.intersects(tls_row.geometry)]
        tls_data = tls_data[tls_data["cluster"] == tls_cluster]
        counts = tls_data["clone"].value_counts()
        counts.name = f"{col_prefix}_{i}"
        frames.append(counts)
    if not frames:
        return pd.DataFrame()
    clone_tls_df = pd.concat(frames, axis=1).fillna(0)
    return clone_tls_df.div(clone_tls_df.sum(axis=1), axis=0)


def compute_max_tls(
    clone_tls_count_df: pd.DataFrame,
    *,
    pval_threshold: float = 0.2,
    use_fisher: bool = True,
) -> tuple[pd.Series, pd.DataFrame]:
    """Assign each clone to its dominant TLS using counts and optional Fisher test."""
    count_df = clone_tls_count_df.copy()
    tls_mean = count_df.sum(axis=0)
    fisher_results: list[dict[str, Any]] = []

    for clone_id, row in count_df.iterrows():
        row_values = row.values.astype(int)
        row_proportions = row_values / tls_mean.replace(0, np.nan)
        if (row > 0).sum() > 1 and row.shape[0] > 1 and use_fisher:
            max_tls_idx = int(np.argmax(row_proportions))
            max_tls_count = int(row_values[max_tls_idx])
            other_tls_count = int(row_values.sum() - max_tls_count)
            other_clones = count_df.drop(clone_id)
            max_tls_other_clones = int(other_clones.iloc[:, max_tls_idx].sum())
            other_tls_other_clones = int(
                other_clones.sum(axis=1).sum() - max_tls_other_clones
            )
            table = np.array(
                [
                    [max_tls_count, max_tls_other_clones],
                    [other_tls_count, other_tls_other_clones],
                ]
            )
            try:
                _, pval = fisher_exact(table, alternative="greater")
            except Exception:
                pval = np.nan
            fisher_results.append({"clone": clone_id, "pval": pval})
        else:
            fisher_results.append({"clone": clone_id, "pval": 0.0})

    fisher_df = pd.DataFrame(fisher_results).set_index("clone")
    fisher_df["pval"] = fisher_df["pval"].fillna(0.0)

    max_tls_values: list[str] = []
    for clone_id in count_df.index:
        pval = fisher_df.loc[clone_id, "pval"] if clone_id in fisher_df.index else np.nan
        if pd.notnull(pval) and pval < pval_threshold:
            max_tls_values.append(count_df.loc[clone_id].idxmax())
        else:
            max_tls_values.append("Unknown")
    count_df["max_tls"] = max_tls_values
    return count_df["max_tls"], fisher_df


def compute_max_tls_from_proportions(
    clone_tls_proportion_df: pd.DataFrame,
) -> pd.Series:
    """Return the TLS with highest clone proportion for each clone."""
    return clone_tls_proportion_df.idxmax(axis=1)


def tls_maturity(row: pd.Series) -> str:
    """Label a TLS row as Mature or Immature based on sample-specific rules."""
    label = str(row["Label"]).strip()
    sample = row["Sample"]
    tls_num = None
    if label.startswith("TLS_") and "_" in label[4:]:
        parts = label.split("_")
        tls_num = parts[2] if len(parts) >= 3 else parts[1]
    mature_num = MATURE_TLS_RULES.get(sample)
    if mature_num is not None and tls_num == mature_num:
        return "Mature"
    return "Immature"


def build_largest_cluster_polygon(
    obs_df: pd.DataFrame,
    *,
    tumor_clusters: list[int] | None = None,
    buffer_radius: float = 200.0,
) -> Polygon | MultiPolygon | None:
    """Build the largest tumor-associated cluster polygon for one sample."""
    tumor_clusters = tumor_clusters or [4, 6, 7, 2]
    mask = obs_df["cluster"].isin(tumor_clusters)
    points = obs_df.loc[mask, ["pxl_col_in_fullres", "pxl_row_in_fullres"]].values
    if len(points) < 3:
        return None
    buffers = [Point(x, y).buffer(buffer_radius) for x, y in points]
    union_poly = unary_union(buffers)
    if isinstance(union_poly, Polygon):
        polygons = [union_poly]
    elif isinstance(union_poly, MultiPolygon):
        polygons = list(union_poly.geoms)
    else:
        return None
    return max(polygons, key=lambda geom: geom.area)


def compute_tls_distances(
    tls_polys: dict[str, gpd.GeoDataFrame],
    largest_cluster_poly: dict[str, Polygon | MultiPolygon | None],
    diameter_dict: dict[str, float],
    sample_list: list[str],
) -> pd.DataFrame:
    """Compute mean TLS-to-tumor distance in millimeters for each TLS region."""
    distances: list[float] = []
    labels: list[str] = []
    samples: list[str] = []
    for sample_idx, sample in enumerate(sample_list):
        sample_polys = tls_polys[sample]
        cluster_poly = largest_cluster_poly.get(sample)
        for tls_idx, (_, tls_row) in enumerate(sample_polys.iterrows()):
            tls_geom = tls_row.geometry
            if tls_geom is None or cluster_poly is None:
                mean_dist = np.nan
            else:
                geoms = list(tls_geom.geoms) if isinstance(tls_geom, MultiPolygon) else [tls_geom]
                all_distances: list[float] = []
                for poly in geoms:
                    coords = np.array(poly.exterior.coords)
                    if len(coords) > 100:
                        coords = coords[:: max(1, len(coords) // 100)]
                    for pt in coords:
                        all_distances.append(Point(pt).distance(cluster_poly))
                mean_dist = float(np.mean(all_distances)) if all_distances else np.nan
            distances.append(mean_dist / diameter_dict[sample] * 2 / 1000)
            labels.append(f"TLS_{sample_idx + 1}_{tls_idx + 1}    ")
            samples.append(sample)
    plot_df = pd.DataFrame(
        {"Distance": distances, "Label": labels, "Sample": samples}
    ).sort_values("Distance", ascending=False)
    plot_df["Maturity"] = plot_df.apply(tls_maturity, axis=1)
    return plot_df.reset_index(drop=True)


def collect_tls_clone_label_counts(
    plot_data_list: list[pd.DataFrame],
    tls_polys: dict[str, gpd.GeoDataFrame],
    sample_list: list[str],
    scale_factor_dict: dict[str, float],
    *,
    tls_cluster: int = 8,
    barcode_col: str = "8um_barcode",
) -> tuple[pd.DataFrame, list[str], list[str]]:
    """Aggregate clone-label counts for every TLS across samples."""
    all_tls_counts: list[pd.Series] = []
    tls_sample_labels: list[str] = []
    tls_names: list[str] = []
    for sample_idx, (sample_prefix, plot_data) in enumerate(
        zip(sample_list, plot_data_list)
    ):
        polygons = [Polygon(poly) for poly in tls_polys[sample_prefix].geometry.tolist()]
        x = plot_data["pxl_col_in_fullres_shifted"] * scale_factor_dict[sample_prefix]
        y = plot_data["pxl_row_in_fullres_shifted"] * scale_factor_dict[sample_prefix]
        points = [Point(xi, yi) for xi, yi in zip(x, y)]
        for i, poly in enumerate(polygons, start=1):
            inside = [pt.within(poly) for pt in points]
            tls_data = plot_data[(plot_data["cluster"] == tls_cluster) & inside]
            counts = tls_data.groupby("clone_label")[barcode_col].nunique()
            counts.name = f"TLS_{sample_idx + 1}_{i}"
            all_tls_counts.append(counts)
            tls_sample_labels.append(sample_prefix)
            tls_names.append(f"TLS_{sample_idx + 1}_{i}")
    all_tls_counts_df = pd.DataFrame(all_tls_counts).fillna(0).astype(int)
    all_tls_counts_df.index = tls_names
    return all_tls_counts_df, tls_sample_labels, tls_names


def prepare_labeled_plot_data(
    fdata: sc.AnnData,
    bcr_df: pd.DataFrame,
    proportion_df: pd.DataFrame,
    diameter: float,
    *,
    genes_to_include: list[str] | None = None,
) -> pd.DataFrame:
    """Merge BCR cells with infiltration labels for downstream TLS analysis."""
    merge_df = aggregate_um(
        fdata,
        bcr_df,
        diameter=diameter * 8,
        genes_to_include=genes_to_include or [],
    )
    merge_df = add_barcode_columns(merge_df, diameter)
    cluster_to_label = {
        cluster_id: label
        for cluster_id, label in zip(
            proportion_df["cluster_label"].unique(),
            ["Tumor infiltrating", "Tumor border", "Lymphoid structure", "Mucosal response"],
        )
    }
    merge_df["clone_label"] = merge_df["clone"].map(
        proportion_df["cluster_label"].map(cluster_to_label)
    )
    return merge_df.dropna().copy()


def spatial_corr(
    coords: np.ndarray,
    counts1: np.ndarray,
    counts2: np.ndarray,
    l: float,
    cut_off: float,
) -> float:
    """Compute spatial correlation between two count vectors."""
    bandwidth = 2 * l**2
    weight_matrix = cdist(coords, coords, metric="euclidean")
    weight_matrix /= bandwidth
    np.exp(-weight_matrix, out=weight_matrix)
    norm_factor = len(counts1) / np.sum(weight_matrix)
    weight_matrix *= norm_factor
    weight_matrix[weight_matrix < cut_off] = 0
    c1_mean = np.mean(counts1)
    c2_mean = np.mean(counts2)
    c1_stat = np.sqrt(np.sum((counts1 - c1_mean) ** 2))
    c2_stat = np.sqrt(np.sum((counts2 - c2_mean) ** 2))
    r_stat = np.einsum(
        "ij,i,j->", weight_matrix, counts1 - c1_mean, counts2 - c2_mean
    )
    if c1_stat == 0 or c2_stat == 0:
        return 0.0
    return float(r_stat / (c1_stat * c2_stat))


def lr_corr(
    fdata: sc.AnnData,
    interest_genes: tuple[str, str],
    *,
    l: float = 1e1,
    cut_off: float = 0.0,
) -> float:
    """Compute ligand-receptor spatial correlation for one gene pair."""
    c1_vec = fdata[:, interest_genes[0]].X.toarray().flatten()
    c2_vec = fdata[:, interest_genes[1]].X.toarray().flatten()
    coords = fdata.obs[["pxl_col_in_fullres", "pxl_row_in_fullres"]].values
    return spatial_corr(coords, c1_vec, c2_vec, l=l, cut_off=cut_off)
