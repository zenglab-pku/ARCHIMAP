"""Core analysis helpers for microbiome–ligand–receptor workflows.
"""

from __future__ import annotations

import concurrent.futures
import multiprocessing
import warnings
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import scanpy as sc
from scipy.spatial.distance import cdist
from scipy.stats import pearsonr, ttest_ind, wilcoxon
from tqdm import tqdm


T_MARKERS: dict[str, list[str]] = {
    "Follicular helper T": [
        "BTLA", "CD200", "CXCL13", "CXCR3", "CXCR5", "ICOS", "IL21", "PDCD1", "POU2AF1", "CCR6",
    ],
    "Helper 17 T": ["CCR4", "CCR6", "IL17A", "IL17F", "IL22", "IL6", "RORC"],
    "Helper 1 T": [
        "CCR4", "CCR6", "CSF2", "CXCR5", "IFNG", "IL2", "IL23A", "IL3", "TBX21", "TNF",
    ],
    "Helper 2 T": [
        "CCR4", "CCR6", "CXCR3", "EEF2", "EIF2S1", "EIF4G1", "EIF6", "GATA3",
        "IFIT2", "IFIT3", "IL4", "TAF1B",
    ],
    "CD4+ Regulatory T": [
        "CD4", "ARID5B", "CD6", "CORO1B", "CTLA4", "FANK1", "FOXP3", "GBP2", "ICA1", "IL2RA", "RTKN2",
    ],
    "CD4+ Naive T": [
        "CD4", "AQP3", "CD27", "CD28", "CD40LG", "FHIT", "LDHB", "LEF1", "LTB", "MAL",
        "PIK3IP1", "S1PR1", "SARAF", "SELL", "TCF7",
    ],
    "CD8+ Cytotoxic T": [
        "CD8A", "CD8B2", "CX3CR1", "FGFBP2", "GNLY", "GZMB", "LGALS1", "PRF1", "PTGDS", "SPON2", "ZNF683",
    ],
    "CD8+ Memory T": [
        "CD8A", "CD8B2", "ANXA1", "C1orf162", "CCL5", "CD38", "CTSW", "DUSP2", "FGFBP2", "GATA3",
        "GNLY", "GZMH", "HOPX", "INPP4B", "ITGB1", "KLRD1", "KRT1", "LDHB", "LTB", "LYAR",
        "NELL2", "SCML4", "SELL", "YBX3",
    ],
    "CD8+ Naive T": ["CD8A", "CD8B2", "TCF7", "LEF1", "CCR7", "SELL", "MAL", "GPR183", "IL7R"],
    "CD8+ Effector Memory T": [
        "CD8A", "CD8B2", "CCL5", "CD207", "CX3CR1", "GNLY", "GZMB", "GZMH", "HOPX",
        "IFIT3", "KLRD1", "PRF1", "PROK2", "PRPF31",
    ],
    "CD8+ Exhausted T": ["CD8A", "CD8B2", "LAG3", "HAVCR2", "CTLA4", "TIGIT", "PDCD1"],
}

B_MARKERS: dict[str, list[str]] = {
    "Naive B": ["IL4R", "TCL1A", "FCER2", "FCMR", "SELL", "CD72"],
    "Memory B": ["CD27", "LY86", "BLK", "LTB", "BANK1", "CCR7", "CHMP1B", "NFKBID"],
    "Activated B": ["CD69", "CD83", "NR4A2", "FCRL5", "ITGAX", "TBX21", "CXCR3", "CCR1", "HCK"],
    "GC B": [
        "SUGCT", "BCL6", "SSBP2", "STAG3", "RGS13", "LCK", "MYO1E", "LAT2", "RRAS2",
        "MARCKSL1", "SERPINA9", "LMO2", "CD22", "AICDA", "IL21R",
    ],
    "Proliferative B": ["VPREB3", "PSMA7", "CRIP1", "TUBB", "TUBA1B"],
    "Plasma B": [
        "DERL3", "FKBP11", "PRDX4", "TMED2", "DPP7", "FIS1", "PSME2", "PRDM1", "MCL1",
        "MZB1", "XBP1", "VIM", "SSR4", "JCHAIN", "JUN", "CD38", "SDC1",
    ],
    "Stressed B": ["FOS", "DNAJB1", "DUSP1", "ZFAND2A", "HSPA1B", "HSPA1A", "HSPB1", "HSPA6"],
}

INTERACTION_ORDER: list[str] = [
    "Interact with Positive",
    "Interact with Negative",
    "Interact with Others",
    "Not interact with Microbiome",
]

INTERACTION_PALETTE: dict[str, str] = {
    "Interact with Positive": "#4daf4a",
    "Interact with Negative": "#e41a1c",
    "Interact with Others": "#377eb8",
    "Not interact with Microbiome": "#cccccc",
}


def ensure_dir(path: str | Path) -> Path:
    """Create a directory (including parents) if missing."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def load_mdata(path: str | Path) -> sc.AnnData:
    """Load clustered spatial transcriptomics AnnData."""
    return sc.read_h5ad(path)


def load_micro_data(path: str | Path) -> sc.AnnData:
    """Load microbiome spatial AnnData."""
    return sc.read_h5ad(path)


def score_marker_sets(adata: sc.AnnData, marker_dict: dict[str, list[str]]) -> sc.AnnData:
    """Sum expression of marker genes per cell-type signature."""
    adata = adata.copy()
    for cell_type, markers in marker_dict.items():
        genes = np.intersect1d(markers, adata.var_names)
        adata.obs[cell_type] = adata[:, genes].X.toarray().sum(axis=1).flatten()
    return adata


def add_micro_barcode(adata: sc.AnnData) -> sc.AnnData:
    """Build a microbiome barcode key from sample and Visium bin id."""
    adata = adata.copy()
    adata.obs["micro_barcode"] = (
        adata.obs["sample"].astype(str)
        + "_"
        + adata.obs_names.str.split("-").str[:2].str.join("-")
    )
    return adata


def load_microbe_groups(coef_file: str | Path) -> tuple[list[str], list[str]]:
    """Return positively and negatively associated taxa from regression coefficients."""
    coef_df = pd.read_csv(coef_file, index_col=0)
    pos_micros = coef_df.loc[coef_df["coef"] > 0, "taxon"].tolist()
    neg_micros = coef_df.loc[coef_df["coef"] < 0, "taxon"].tolist()
    return pos_micros, neg_micros


def assign_cell_masks(adata: sc.AnnData) -> sc.AnnData:
    """Flag T and B cell bins using canonical lineage markers."""
    adata = adata.copy()
    adata.obs["t_mask"] = adata[:, ["CD4", "CD8B2", "CD8A"]].X.toarray().sum(axis=1).flatten() > 0
    adata.obs["b_mask"] = adata[:, ["CD79A", "CD79B", "MS4A1"]].X.toarray().sum(axis=1).flatten() > 0
    return adata


def assign_microbiome_interactions(
    adata: sc.AnnData,
    micro_data: sc.AnnData,
    pos_micros: Iterable[str],
    neg_micros: Iterable[str],
) -> sc.AnnData:
    """Label spatial bins by microbiome overlap and positive/negative taxa."""
    adata = adata.copy()
    pos_micros = list(pos_micros)
    neg_micros = list(neg_micros)

    in_micro = adata.obs["micro_barcode"].isin(micro_data.obs_names)
    pos_micro = adata.obs["micro_barcode"].isin(
        micro_data[micro_data[:, pos_micros].X.toarray().sum(axis=1).flatten() > 0].obs_names
    )
    neg_micro = adata.obs["micro_barcode"].isin(
        micro_data[micro_data[:, neg_micros].X.toarray().sum(axis=1).flatten() > 0].obs_names
    )

    adata.obs["in_micro"] = in_micro.map({True: "Interact with Microbiome", False: "Not interact with Microbiome"})
    adata.obs["pos_micro"] = pos_micro.map({True: "Positive interaction", False: "Null interaction"})
    adata.obs["neg_micro"] = neg_micro.map({True: "Negative interaction", False: "Null interaction"})
    return adata


def resolve_interaction_group(row: pd.Series, *, cell_mask_col: str, not_cell_label: str) -> str:
    """Map microbiome interaction labels to a four-level group for one lineage."""
    if not row[cell_mask_col]:
        return not_cell_label
    if row["in_micro"] == "Not interact with Microbiome":
        return "Not interact with Microbiome"
    if row["in_micro"] == "Interact with Microbiome":
        if row["pos_micro"] == "Positive interaction":
            return "Interact with Positive"
        if row["neg_micro"] == "Negative interaction":
            return "Interact with Negative"
        return "Interact with Others"
    return "Other"


def add_interaction_group(adata: sc.AnnData, *, cell_mask_col: str, not_cell_label: str) -> sc.AnnData:
    """Add ``interaction_group`` column for T or B cells."""
    adata = adata.copy()
    adata.obs["interaction_group"] = adata.obs.apply(
        resolve_interaction_group,
        axis=1,
        cell_mask_col=cell_mask_col,
        not_cell_label=not_cell_label,
    )
    return adata


def aggregate_interaction_means(
    adata: sc.AnnData,
    signature: str,
    *,
    cluster_col: str = "cluster_name",
) -> pd.DataFrame:
    """Mean signature score per sample, cluster, and interaction group."""
    return (
        adata.obs.groupby(["sample_id", cluster_col, "interaction_group"])[signature]
        .mean()
        .reset_index()
    )


def load_lr_network(path: str | Path, var_names: Iterable[str]) -> pd.DataFrame:
    """Load Nichenet LR pairs restricted to genes present in the assay."""
    var_names = set(var_names)
    lr_network = pd.read_csv(path, index_col=0)
    return lr_network[lr_network["from"].isin(var_names) & lr_network["to"].isin(var_names)].copy()


def _calc_lr_corr(
    index: int,
    expr_matrix: np.ndarray,
    all_genes: np.ndarray,
    lr_network: pd.DataFrame,
) -> tuple[int, float]:
    """Pearson correlation for one ligand–receptor pair."""
    ligand, receptor = lr_network.iloc[index][["from", "to"]]
    idx1 = all_genes.tolist().index(ligand)
    idx2 = all_genes.tolist().index(receptor)
    try:
        return index, float(pearsonr(expr_matrix[:, idx1], expr_matrix[:, idx2])[0])
    except Exception:
        return index, np.nan


def compute_lr_correlations(
    adata: sc.AnnData,
    lr_network: pd.DataFrame,
    *,
    sample_col: str = "sample_id",
    cluster_col: str = "cluster_name",
    max_workers: int = 8,
) -> pd.DataFrame:
    """Compute ligand–receptor Pearson correlations per sample and cluster."""
    all_genes = np.union1d(lr_network["from"].unique(), lr_network["to"].unique())
    sample_clusters = [
        (sample_id, cluster_name)
        for sample_id in adata.obs[sample_col].unique()
        for cluster_name in adata.obs.loc[adata.obs[sample_col] == sample_id, cluster_col].unique()
    ]
    columns = [f"{sample_id},{cluster_name}" for sample_id, cluster_name in sample_clusters]
    lr_df = pd.concat(
        [
            lr_network[["from", "to"]].reset_index(drop=True),
            pd.DataFrame(columns=columns),
        ],
        axis=1,
    )

    for sample_id, cluster_name in sample_clusters:
        subset = adata[(adata.obs[sample_col] == sample_id) & (adata.obs[cluster_col] == cluster_name)].copy()
        expr_matrix = subset[:, all_genes].X.toarray()
        col_name = f"{sample_id},{cluster_name}"
        results: list[tuple[int, float]] = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {
                executor.submit(_calc_lr_corr, i, expr_matrix, all_genes, lr_network): i
                for i in range(len(lr_network))
            }
            for future in tqdm(
                concurrent.futures.as_completed(futures),
                total=len(lr_network),
                desc=f"{sample_id} {cluster_name}",
            ):
                results.append(future.result())
        for index, corr in results:
            lr_df.loc[index, col_name] = corr
    return lr_df


def prepare_filtered_lr_df(lr_df: pd.DataFrame) -> pd.DataFrame:
    """Index LR table by pair and drop self-interactions."""
    out = lr_df.copy()
    out["pair"] = out["from"] + "~" + out["to"]
    out = out.set_index("pair")
    out = out.drop(columns=["from", "to"])
    return out[~out.index.str.split("~").map(lambda parts: parts[0] == parts[1])]


def group_lr_by_sample(filtered_df: pd.DataFrame) -> pd.DataFrame:
    """Average LR correlations across clusters within each sample."""
    return filtered_df.groupby(filtered_df.columns.str.split(",").str[0], axis=1).mean()


def run_wilcoxon_lr_tests(
    filtered_df: pd.DataFrame,
    mean_df_grouped: pd.DataFrame,
    clusters: Iterable[str],
) -> pd.DataFrame:
    """Wilcoxon tests comparing cluster LR distributions to sample means."""
    clusters = list(clusters)
    pval_df = pd.DataFrame(index=filtered_df.index, columns=clusters)
    for cluster in tqdm(clusters, desc="Wilcoxon LR tests"):
        cluster_cols = filtered_df.columns[filtered_df.columns.str.contains(cluster)]
        for pair in filtered_df.index:
            cluster_vals = filtered_df.loc[pair, cluster_cols].astype(float).values
            if pair not in mean_df_grouped.index:
                pval_df.loc[pair, cluster] = np.nan
                continue
            ref = mean_df_grouped.loc[pair, :].dropna().values
            x = cluster_vals[np.isfinite(cluster_vals)]
            y = ref
            if len(x) > 1 and len(y) > 1:
                try:
                    _, pval = wilcoxon(x[: min(len(x), len(y))], y[: min(len(x), len(y))])
                except Exception:
                    pval = np.nan
            else:
                pval = np.nan
            pval_df.loc[pair, cluster] = pval
    return pval_df


def run_response_lr_comparison(
    filtered_df: pd.DataFrame,
    clusters: Iterable[str],
    *,
    non_response_keyword: str = "non",
    eps: float = 1e-10,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Compare responder vs non-responder LR correlations per cluster."""
    clusters = list(clusters)
    pval_df = pd.DataFrame(index=filtered_df.index, columns=clusters)
    l2fc_df = pd.DataFrame(index=filtered_df.index, columns=clusters)
    mean_df = pd.DataFrame(index=filtered_df.index, columns=clusters)

    for cluster in clusters:
        cluster_df = filtered_df.loc[:, filtered_df.columns.str.contains(cluster)]
        for pair in tqdm(cluster_df.index, desc=f"Response test {cluster}"):
            group1 = cluster_df.loc[pair, cluster_df.columns.str.contains(non_response_keyword)].astype(float).values.flatten()
            group2 = cluster_df.loc[pair, ~cluster_df.columns.str.contains(non_response_keyword)].astype(float).values.flatten()
            if np.sum(~np.isnan(group1)) > 1 and np.sum(~np.isnan(group2)) > 1:
                try:
                    pval_df.loc[pair, cluster] = ttest_ind(group1, group2, nan_policy="omit")[1]
                except Exception:
                    pval_df.loc[pair, cluster] = np.nan
                try:
                    mean1 = np.nanmean(group1)
                    mean2 = np.nanmean(group2)
                    l2fc_df.loc[pair, cluster] = np.log2((mean2 + eps) / (mean1 + eps))
                except Exception:
                    l2fc_df.loc[pair, cluster] = np.nan
                mean_df.loc[pair, cluster] = np.nanmean(group1)
            else:
                pval_df.loc[pair, cluster] = np.nan
                l2fc_df.loc[pair, cluster] = np.nan
                mean_df.loc[pair, cluster] = np.nan
    return pval_df, l2fc_df, mean_df


def build_lr_plot_table(
    pval_df: pd.DataFrame,
    l2fc_df: pd.DataFrame,
    mean_df: pd.DataFrame,
) -> pd.DataFrame:
    """Stack per-cluster LR statistics into one long table for plotting."""
    stacked: list[pd.DataFrame] = []
    for cluster_idx, cluster in enumerate(pval_df.columns):
        frame = pd.DataFrame(
            {
                "pair": pval_df.index,
                "cluster": cluster,
                "l2fc": l2fc_df[cluster].astype(float),
                "pval": pval_df[cluster].astype(float),
                "mean": mean_df[cluster].astype(float),
                "cluster_y": cluster_idx,
            }
        )
        stacked.append(frame)
    plot_df = pd.concat(stacked, axis=0).reset_index(drop=True)
    plot_df = plot_df.dropna(subset=["l2fc", "pval", "mean"])
    plot_df["clipped_mean"] = plot_df["mean"].clip(0, 1)
    plot_df["minus_log10_pval"] = -np.log10(plot_df["pval"])
    return plot_df


def spatial_corr(
    coords: np.ndarray,
    counts1: np.ndarray,
    counts2: np.ndarray,
    *,
    l: float,
    cut_off: float,
) -> float:
    """Distance-weighted spatial correlation between two expression vectors."""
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
    if c1_stat == 0 or c2_stat == 0:
        return np.nan
    r_stat = np.einsum("ij,i,j->", weight_matrix, counts1 - c1_mean, counts2 - c2_mean)
    return float(r_stat / (c1_stat * c2_stat))


def lr_corr(
    adata: sc.AnnData,
    interest_genes: tuple[str, str],
    *,
    l: float = 1e1,
    cut_off: float = 0.0,
) -> float:
    """Spatial correlation for one ligand–receptor pair in an AnnData subset."""
    c1_vec = adata[:, interest_genes[0]].X.toarray().flatten()
    c2_vec = adata[:, interest_genes[1]].X.toarray().flatten()
    coords = adata.obs[["pxl_col_in_fullres", "pxl_row_in_fullres"]].values
    return spatial_corr(coords, c1_vec, c2_vec, l=l, cut_off=cut_off)


def compute_spatial_lr_correlations(
    adata: sc.AnnData,
    lr_network: pd.DataFrame,
    *,
    sample_col: str = "sample_id",
    cluster_name: str = "Microbial Response Malignant",
    l: float = 1e3,
    cut_off: float = 0.0,
    max_workers: int | None = None,
) -> pd.DataFrame:
    """Parallel spatial LR correlations for one cluster across samples."""
    warnings.filterwarnings("ignore")
    max_workers = max_workers or min(30, multiprocessing.cpu_count())
    pairs = list(zip(lr_network["from"], lr_network["to"]))
    rows: list[pd.DataFrame] = []

    for sample_id in adata.obs[sample_col].unique():
        subset = adata[(adata.obs[sample_col] == sample_id) & (adata.obs["cluster_name"] == cluster_name)]

        def _compute(pair: tuple[str, str], _subset=subset) -> tuple[str, str, float]:
            ligand, receptor = pair
            return ligand, receptor, lr_corr(_subset, (ligand, receptor), l=l, cut_off=cut_off)

        with multiprocessing.Pool(processes=max_workers) as pool:
            results = list(tqdm(pool.imap(_compute, pairs), total=len(pairs), desc=f"Spatial LR {sample_id}"))
        sample_df = pd.DataFrame(results, columns=["ligand", "receptor", "corr"]).fillna(0)
        sample_df["sample_id"] = sample_id
        rows.append(sample_df)
    return pd.concat(rows, axis=0, ignore_index=True)


def borda_rank_pairs(
    filtered_df: pd.DataFrame,
    cluster_keyword: str,
    *,
    top_n: int = 30,
) -> pd.DataFrame:
    """Rank LR pairs in one cluster by summed Borda ranks across samples."""
    cluster_df = filtered_df.loc[:, filtered_df.columns.str.contains(cluster_keyword)].copy()
    for col in cluster_df.columns:
        cluster_df[f"{col}_rank"] = cluster_df[col].rank(method="min")
    rank_cols = cluster_df.columns[cluster_df.columns.str.endswith("_rank")]
    cluster_df["borda"] = cluster_df.loc[:, rank_cols].sum(axis=1)
    cluster_df["borda_rank"] = cluster_df["borda"].rank(method="min")
    return cluster_df.sort_values("borda_rank").head(top_n)
