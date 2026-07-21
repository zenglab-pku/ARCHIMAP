"""Core analysis helpers for TLS DEG and phenotype workflows.
"""

from __future__ import annotations

from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
import scanpy as sc
from scipy.spatial.distance import cdist
from scipy.stats import fisher_exact, ttest_ind


SAMPLE_LIST = [
    "libHD078C8",
    "libHD079C9",
    "libHD081C2",
    "libHD082B12",
    "libHD084C3",
    "libHD085B5",
]

MATURE_TLS_RULES = {
    "libHD078C8": "TLS_4",
    "libHD079C9": "TLS_1",
    "libHD085B5": "TLS_2",
}

B_MARKERS = {
    "Naive B": ["IL4R", "TCL1A", "FCER2", "FCMR", "SELL", "CD72"],
    "Memory B": ["CD27", "LY86", "BLK", "LTB", "BANK1", "CCR7", "CHMP1B", "NFKBID"],
    "Activated B": ["CD69", "CD83", "NR4A2", "FCRL5", "ITGAX", "TBX21", "CXCR3", "CCR1", "HCK"],
    "GC B": [
        "SUGCT", "BCL6", "SSBP2", "STAG3", "RGS13", "LCK", "MYO1E", "LAT2",
        "RRAS2", "MARCKSL1", "SERPINA9", "LMO2", "CD22", "AICDA", "IL21R",
    ],
    "Proliferative B": ["VPREB3", "PSMA7", "CRIP1", "TUBB", "TUBA1B"],
    "Plasma B": [
        "DERL3", "FKBP11", "PRDX4", "TMED2", "DPP7", "FIS1", "PSME2", "PRDM1",
        "MCL1", "MZB1", "XBP1", "VIM", "SSR4", "JCHAIN", "JUN", "CD38", "SDC1",
    ],
    "Stressed B": ["FOS", "DNAJB1", "DUSP1", "ZFAND2A", "HSPA1B", "HSPA1A", "HSPB1", "HSPA6"],
}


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
    """Add 8um and 16um barcode identifiers."""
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


def score_b_cell_markers(adata: sc.AnnData, markers: dict[str, list[str]] | None = None) -> sc.AnnData:
    """Score B-cell subtype signatures on AnnData."""
    markers = markers or B_MARKERS
    for subtype, gene_list in markers.items():
        present = [gene for gene in gene_list if gene in adata.var_names]
        if present:
            sc.tl.score_genes(adata, gene_list=present, score_name=subtype)
    return adata


def compute_clone_tls_counts(
    plot_data: pd.DataFrame,
    tls_polys: gpd.GeoDataFrame,
    *,
    scale_factor: float,
    x_col: str = "pxl_col_in_fullres_shifted",
    y_col: str = "pxl_row_in_fullres_shifted",
) -> pd.DataFrame:
    """Count clone cells per TLS polygon."""
    points = gpd.GeoDataFrame(
        plot_data,
        geometry=gpd.points_from_xy(
            plot_data[x_col] * scale_factor,
            plot_data[y_col] * scale_factor,
        ),
    )
    frames: list[pd.Series] = []
    for i, (_, tls_row) in enumerate(tls_polys.iterrows(), start=1):
        tls_data = plot_data[points.geometry.intersects(tls_row.geometry)]
        counts = tls_data["clone"].value_counts()
        counts.name = f"TLS_{i}"
        frames.append(counts)
    count_df = pd.concat(frames, axis=1).fillna(0)
    return count_df


def compute_max_tls(
    clone_tls_count_df: pd.DataFrame,
    *,
    pval_threshold: float = 0.2,
) -> tuple[pd.Series, pd.DataFrame]:
    """Assign dominant TLS per clone using Fisher exact test."""
    count_df = clone_tls_count_df.copy()
    tls_mean = count_df.sum(axis=0)
    fisher_results: list[dict[str, Any]] = []
    for clone_id, row in count_df.iterrows():
        row_values = row.values.astype(int)
        row_proportions = row_values / tls_mean.replace(0, np.nan)
        if (row > 0).sum() > 1 and row.shape[0] > 1:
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


def extract_max_tls_anndata(
    fdata: sc.AnnData,
    plot_data: pd.DataFrame,
    max_tls: pd.Series,
    *,
    tumor_clusters: list[int] | None = None,
    mature_tls: str | None = None,
    barcode_col: str = "16um_barcode",
) -> dict[str, sc.AnnData]:
    """Build per-TLS AnnData objects from max-TLS assigned clones."""
    tumor_clusters = tumor_clusters or [4, 6, 7]
    max_data_dict: dict[str, sc.AnnData] = {}
    for tls in max_tls.unique():
        if tls == "Unknown":
            continue
        bins = plot_data[plot_data["clone"].isin(max_tls[max_tls == tls].index)][
            barcode_col
        ].unique()
        subset = fdata[fdata.obs[barcode_col].isin(bins) & fdata.obs["cluster"].isin(tumor_clusters)].copy()
        subset.obs["TLS"] = "Mature" if mature_tls and tls == mature_tls else "Immature"
        subset.obs["TLS_id"] = tls
        max_data_dict[tls] = subset
    return max_data_dict


def run_rank_genes(
    adata: sc.AnnData,
    groupby: str,
    *,
    method: str = "t-test",
    exclude_prefixes: tuple[str, ...] = ("MT-", "IGH", "IGL"),
    target_sum: float = 1e4,
) -> sc.AnnData:
    """Normalize, filter, and run differential expression."""
    keep = ~adata.var_names.str.startswith(exclude_prefixes)
    adata = adata[:, keep].copy()
    sc.pp.normalize_total(adata, target_sum=target_sum, inplace=True)
    sc.tl.rank_genes_groups(adata, groupby=groupby, method=method, use_rep="X")
    return adata


def extract_deg_table(
    adata: sc.AnnData,
    group: str,
    *,
    pval_cutoff: float = 0.05,
) -> pd.DataFrame:
    """Return filtered DEG table for one comparison group."""
    deg_df = sc.get.rank_genes_groups_df(adata, group=[group])
    return deg_df[deg_df["pvals_adj"] < pval_cutoff].copy()


def volcano_plot_data(
    adata: sc.AnnData,
    group: str,
    *,
    lfc_clip: tuple[float, float] = (-20, 10),
    pval_clip: float = 1e-100,
) -> pd.DataFrame:
    """Extract volcano-plot arrays from rank_genes_groups results."""
    result = adata.uns["rank_genes_groups"]
    genes = result["names"][group]
    logfoldchanges = result["logfoldchanges"][group].clip(*lfc_clip)
    pvals_adj = result["pvals_adj"][group].clip(pval_clip, 1)
    return pd.DataFrame(
        {
            "gene": genes,
            "logfoldchange": logfoldchanges,
            "pvals_adj": pvals_adj,
        }
    )


def spatial_corr(
    coords: np.ndarray,
    counts1: np.ndarray,
    counts2: np.ndarray,
    l: float,
    cut_off: float,
) -> float:
    """Compute spatial correlation between two count vectors."""
    bandwidth = 2 * l**2
    weight_matrix = cdist(coords, coords, metric="sqeuclidean")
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


def tcr_bcr_corr(
    bcr_df: pd.DataFrame,
    tcr_df: pd.DataFrame,
    spatial_map: pd.DataFrame,
    tcr_name: str,
    bcr_name: str,
    *,
    l: float = 1e1,
    cut_off: float = 0.0,
) -> float:
    """Compute spatial correlation between one BCR and one TCR clone."""
    b_df = bcr_df.loc[bcr_df["clone"] == bcr_name]
    t_df = tcr_df.loc[tcr_df["clone"] == tcr_name]
    c1_vec = b_df.groupby("barcode_16um")["umi"].nunique()
    c2_vec = t_df.groupby("barcode_16um")["umi"].nunique()
    all_barcodes = spatial_map.index
    counts1 = c1_vec.reindex(all_barcodes, fill_value=0).values
    counts2 = c2_vec.reindex(all_barcodes, fill_value=0).values
    coords = spatial_map.loc[all_barcodes, ["pxl_col_in_fullres", "pxl_row_in_fullres"]].values
    return spatial_corr(coords, counts1, counts2, l=l, cut_off=cut_off)


def compute_lr_matrix(
    fdata: sc.AnnData,
    lr_network: pd.DataFrame,
    *,
    l: float = 1e1,
    cut_off: float = 0.0,
) -> pd.DataFrame:
    """Compute spatial correlation for all ligand-receptor pairs."""
    results: list[dict[str, Any]] = []
    for _, row in lr_network.iterrows():
        ligand, receptor = row["ligand"], row["receptor"]
        if ligand not in fdata.var_names or receptor not in fdata.var_names:
            continue
        score = lr_corr(fdata, (ligand, receptor), l=l, cut_off=cut_off)
        results.append({"ligand": ligand, "receptor": receptor, "score": score})
    return pd.DataFrame(results)


def split_mature_immature_clones(
    max_tls: pd.Series,
    sample: str,
) -> tuple[pd.Index, pd.Index]:
    """Return mature and immature clone indices for one sample."""
    mature_tls = MATURE_TLS_RULES.get(sample)
    if mature_tls is None:
        return pd.Index([]), max_tls.index
    mature_mask = max_tls == mature_tls
    return max_tls[mature_mask].index, max_tls[~mature_mask].index


def build_phenotype_plot_df(
    plot_data: pd.DataFrame,
    max_tls: pd.Series,
    sample: str,
    phenotype_cols: list[str],
) -> pd.DataFrame:
    """Melt B-cell phenotype scores for mature vs immature clone groups."""
    mature_clones, immature_clones = split_mature_immature_clones(max_tls, sample)
    frames: list[pd.DataFrame] = []
    if len(mature_clones) > 0:
        tmp = (
            plot_data[plot_data["clone"].isin(mature_clones)]
            .groupby("clone_label")[phenotype_cols]
            .mean()
            .reset_index()
            .melt(id_vars="clone_label", var_name="variable", value_name="value")
        )
        tmp["sample"] = sample
        tmp["TLS"] = "Mature"
        frames.append(tmp)
    if len(immature_clones) > 0:
        tmp = (
            plot_data[plot_data["clone"].isin(immature_clones)]
            .groupby("clone_label")[phenotype_cols]
            .mean()
            .reset_index()
            .melt(id_vars="clone_label", var_name="variable", value_name="value")
        )
        tmp["sample"] = sample
        tmp["TLS"] = "Immature"
        frames.append(tmp)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def compute_cell_type_stats(
    plot_df: pd.DataFrame,
    *,
    index_col: str = "index",
) -> tuple[pd.DataFrame, dict[str, float | None]]:
    """Normalize cell-type fractions and compute mature vs immature t-tests."""
    plot_df_norm = plot_df.copy()
    plot_df_norm["value"] = plot_df_norm.groupby("variable")["value"].transform(
        lambda values: values / values.sum()
    )
    plot_df_norm = plot_df_norm[plot_df_norm[index_col] != "Others"]
    mean_vals = plot_df_norm.groupby([index_col, "TLS"])["value"].mean().unstack()
    pvals: dict[str, float | None] = {}
    for idx in mean_vals.index:
        mature_vals = plot_df_norm[
            (plot_df_norm[index_col] == idx) & (plot_df_norm["TLS"] == "Mature")
        ]["value"]
        immature_vals = plot_df_norm[
            (plot_df_norm[index_col] == idx) & (plot_df_norm["TLS"] == "Immature")
        ]["value"]
        if len(mature_vals) > 1 and len(immature_vals) > 1:
            _, pvals[idx] = ttest_ind(mature_vals, immature_vals)
        else:
            pvals[idx] = None
    return plot_df_norm, pvals


def pval_to_star(pval: float | None) -> str:
    """Convert p-value to significance stars."""
    if pval is None:
        return ""
    if pval < 0.0001:
        return "****"
    if pval < 0.001:
        return "***"
    if pval < 0.01:
        return "**"
    if pval < 0.05:
        return "*"
    return ""


def get_sig_label(pval: float) -> str:
    """Convert p-value to short significance label."""
    if pval < 0.001:
        return "***"
    if pval < 0.01:
        return "**"
    if pval < 0.05:
        return "*"
    return "ns"
