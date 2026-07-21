"""Core analysis helpers for microbiome BCR/TCR phenotype workflows.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import gseapy as gp
import numpy as np
import pandas as pd
import scanpy as sc
from scipy.stats import chi2_contingency, mannwhitneyu
from tqdm import tqdm


IGH_EXCLUDE_GENES = [
    "IGHG1",
    "IGHG3",
    "IGHD",
    "IGHM",
    "IGHE",
    "IGHA1",
    "IGHA2",
    "IGLC1",
]

FIBRO_CLUSTER_COLS = ["myofibro", "progenitor", "inflammatory", "unknown"]

ZHANG_FIBRO_CLUSTERS = {
    "Myofibro": ["c16", "c19", "c04", "c11"],
    "Progenitor-like": ["c03", "c05"],
    "Inflammatory": ["c07", "c12", "c13", "c14"],
}


@dataclass
class CloneGroupSpec:
    """One comparison arm for clone-based DEG."""

    label: str
    expand_values: list[str] | None = None
    expand_type_values: list[str] | None = None
    timepoint: str | None = None
    response: str | None = None


@dataclass
class NicheDegConfig:
    """Configuration for niche-resolved clone DEG."""

    name: str
    receptor: str
    niches: list[str]
    groups: list[CloneGroupSpec]
    cluster_name: str | None = None
    cluster_contains: str | None = None
    ref_group: str | None = None
    exclude_ig_genes: bool = False
    deg_method: str = "t-test_overestim_var"
    output_stem: str | None = None


@dataclass
class KeptOthersDegConfig:
    """Configuration for Kept vs Others (or Lost/Kept) fibroblast DEG."""

    name: str
    receptor: str
    niches: list[str]
    groups: list[CloneGroupSpec]
    comparison_mode: str  # "pairwise" | "kept_vs_others"
    cluster_contains: str = "Fibroblasts"
    ref_group: str = "Kept"
    deg_method: str = "t-test"
    output_stem: str | None = None


@dataclass
class StackedBarResult:
    """Stacked fibroblast bar chart inputs and statistics."""

    counts: pd.DataFrame
    values: pd.DataFrame
    groups: list[str]
    group_indices: list[tuple[str, int, int]]
    x_positions: list[float]
    xticklabels: list[str]
    p_values: list[tuple[tuple[str, str], float]]


def ensure_dir(path: str | Path) -> Path:
    """Create a directory if missing and return its path."""
    out = Path(path)
    out.mkdir(parents=True, exist_ok=True)
    return out


def load_json_dict(path: str | Path) -> dict[str, Any]:
    """Load a JSON object from disk."""
    with open(path) as handle:
        return json.load(handle)


def load_merged_adata(h5ad_path: str | Path) -> sc.AnnData:
    """Load the merged clustered AnnData object."""
    return sc.read_h5ad(h5ad_path)


def load_receptor_tables(
    data_dir: str | Path,
    receptor: str,
) -> dict[str, pd.DataFrame]:
    """Load BCR or TCR tables used across phenotype notebooks."""
    data_dir = Path(data_dir)
    prefix = "bcr" if receptor == "bcr" else "tcr"
    receptor_df = pd.read_csv(data_dir / f"pd1_merged.{prefix}.tsv", sep="\t", index_col=0)
    expand_df = pd.read_csv(
        data_dir / f"pd1_merged.{prefix}.expansion.tsv", sep="\t", index_col=0
    )
    cluster_df = pd.read_csv(
        data_dir / f"pd1_merged.{prefix}.cluster_label.redo.tsv", sep="\t", index_col=0
    )
    receptor_df = add_clone_id(receptor_df)
    expand_df = add_clone_id(expand_df)
    expand_df.set_index("clone_id", inplace=True)
    if receptor == "tcr":
        profile_df = pd.read_csv(
            data_dir / "pd1_merged.tcr.expansion.assigned.tsv", sep="\t", index_col=0
        )
        expand_type_map = (
            profile_df[["tcr_id", "expand_type"]]
            .set_index("tcr_id")["expand_type"]
            .to_dict()
        )
        expand_df["expand_type"] = expand_df.index.map(expand_type_map)
    expand_df["niche"] = expand_df.index.map(cluster_df["niche"])
    return {
        "receptor_df": receptor_df,
        "expand_df": expand_df,
        "cluster_df": cluster_df,
    }


def add_clone_id(df: pd.DataFrame) -> pd.DataFrame:
    """Append a ``sample_id,clone`` identifier column."""
    out = df.copy()
    out["clone_id"] = out["sample_id"].astype(str) + "," + out["clone"].astype(str)
    return out


def parse_sample_id(sample_id: str) -> tuple[int, int, str]:
    """Sort key for PD1 sample identifiers."""
    match = re.match(r"(P\d+)_([^_]*)_(.*)", str(sample_id))
    if not match:
        return (2, 2, str(sample_id))
    _patient, prepost, response = match.groups()
    is_non_response = "non-response" in response.lower()
    is_post = prepost.lower() == "after"
    return (int(is_non_response), int(is_post), _patient)


def sample_id_to_group(sample_id: str) -> str:
    """Map a sample_id to a response/timepoint group label."""
    sid = str(sample_id)
    if "before_response" in sid:
        return "before_response"
    if "after_response" in sid:
        return "after_response"
    if "before_non-response" in sid:
        return "before_non-response"
    if "after_non-response" in sid:
        return "after_non-response"
    return "other"


def add_timepoint_response_labels(df: pd.DataFrame) -> pd.DataFrame:
    """Add ``timepoint`` and ``response`` columns from ``sample_id``."""
    out = df.copy()
    out["response"] = out["sample_id"].map(
        lambda sid: (
            "non-response"
            if "non-response" in str(sid).lower()
            else ("response" if "response" in str(sid).lower() else pd.NA)
        )
    )
    out["timepoint"] = out["sample_id"].map(
        lambda sid: (
            "before"
            if "_before_" in str(sid)
            else ("after" if "_after_" in str(sid) else pd.NA)
        )
    )
    return out


def filter_expand_clones(
    expand_df: pd.DataFrame,
    cluster_df: pd.DataFrame,
    *,
    niches: list[str],
    spec: CloneGroupSpec,
) -> list[str]:
    """Return clone_ids matching one clone-group specification."""
    plot_clones = cluster_df[cluster_df["niche"].isin(niches)].index.tolist()
    mask = expand_df.index.isin(plot_clones)
    if spec.expand_values is not None:
        mask &= expand_df["expand"].isin(spec.expand_values)
    if spec.expand_type_values is not None:
        mask &= expand_df["expand_type"].isin(spec.expand_type_values)
    if spec.timepoint is not None:
        mask &= expand_df.index.str.split("_").str[1] == spec.timepoint
    if spec.response is not None:
        response_series = expand_df["sample_id"].str.split("_").str[2]
        if spec.response in {"response", "non-response"}:
            mask &= response_series == spec.response
        else:
            mask &= response_series.str.split(",").str[0] == spec.response
    return expand_df.loc[mask].index.tolist()


def build_clone_plot_df(
    receptor_df: pd.DataFrame,
    group_clone_map: dict[str, list[str]],
) -> pd.DataFrame:
    """Build a long-form receptor table with clone group labels."""
    frames: list[pd.DataFrame] = []
    for group, clone_ids in group_clone_map.items():
        sub = receptor_df[receptor_df["clone_id"].isin(clone_ids)].copy()
        sub["group"] = group
        frames.append(sub)
    if not frames:
        return pd.DataFrame(columns=list(receptor_df.columns) + ["group"])
    return pd.concat(frames, ignore_index=True)


def add_barcode_16um(
    df: pd.DataFrame,
    diameter_dict: dict[str, float],
    *,
    sample_col: str = "sample",
    row_col: str = "pxl_row_in_fullres_shifted",
    col_col: str = "pxl_col_in_fullres_shifted",
) -> pd.DataFrame:
    """Add 16 µm bin identifiers using per-sample spot diameter."""
    out = df.copy()
    values: list[str] = []
    for sample, sub_idx in out.groupby(sample_col).groups.items():
        diameter = diameter_dict[sample]
        rows = (out.loc[sub_idx, row_col] // (diameter * 2)).astype(int).astype(str)
        cols = (out.loc[sub_idx, col_col] // (diameter * 2)).astype(int).astype(str)
        values.extend((rows + "_" + cols).tolist())
    out["barcode_16um"] = values
    return out


def add_obs_barcode_16um(
    adata: sc.AnnData,
    diameter_dict: dict[str, float],
    *,
    sample_col: str = "sample",
    row_col: str = "pxl_row_in_fullres",
    col_col: str = "pxl_col_in_fullres",
) -> sc.AnnData:
    """Add 16 µm bin identifiers to AnnData observations."""
    adata = adata.copy()
    barcodes: list[str] = []
    for sample in adata.obs[sample_col].unique():
        mask = adata.obs[sample_col] == sample
        diameter = diameter_dict[sample]
        rows = (adata.obs.loc[mask, row_col] // (diameter * 2)).astype(int).astype(str)
        cols = (adata.obs.loc[mask, col_col] // (diameter * 2)).astype(int).astype(str)
        barcodes.extend((rows + "_" + cols).tolist())
    adata.obs["barcode_16um"] = barcodes
    return adata


def subset_adata_by_clone_barcodes(
    mdata: sc.AnnData,
    plot_df: pd.DataFrame,
    diameter_dict: dict[str, float],
    *,
    cluster_name: str | None = None,
    cluster_contains: str | None = None,
    groups: Iterable[str],
    show_progress: bool = True,
) -> sc.AnnData:
    """Subset AnnData to niche bins overlapping clone groups."""
    plot_data: list[sc.AnnData] = []
    sample_iter = plot_df["sample"].unique()
    if show_progress:
        sample_iter = tqdm(sample_iter)
    for sample in sample_iter:
        sample_mask = mdata.obs["sample"] == sample
        sample_data = mdata[sample_mask].copy()
        if cluster_name is not None:
            sample_data = sample_data[sample_data.obs["cluster_name"] == cluster_name].copy()
        elif cluster_contains is not None:
            sample_data = sample_data[
                sample_data.obs["cluster_name"].str.contains(cluster_contains, na=False)
            ].copy()
        sample_data = add_obs_barcode_16um(sample_data, diameter_dict)
        for group in groups:
            sample_df = plot_df[(plot_df["sample"] == sample) & (plot_df["group"] == group)].copy()
            if sample_df.empty:
                continue
            sample_df = add_barcode_16um(sample_df, diameter_dict)
            sample_data_group = sample_data.copy()
            sample_data_group.obs["group"] = group
            keep = sample_data_group.obs["barcode_16um"].isin(sample_df["barcode_16um"]).values
            plot_data.append(sample_data_group[keep])
    if not plot_data:
        raise ValueError("No overlapping spatial bins found for the requested groups.")
    return sc.concat(plot_data)


def subset_adata_kept_vs_others(
    mdata: sc.AnnData,
    plot_df: pd.DataFrame,
    diameter_dict: dict[str, float],
    *,
    kept_group: str,
    cluster_contains: str = "Fibroblasts",
    show_progress: bool = True,
) -> sc.AnnData:
    """Subset fibroblast bins into kept clone bins and all other fibro bins."""
    plot_data: list[sc.AnnData] = []
    sample_iter = plot_df["sample"].unique()
    if show_progress:
        sample_iter = tqdm(sample_iter)
    for sample in sample_iter:
        sample_df = plot_df[plot_df["sample"] == sample].copy()
        sample_data = mdata[
            (mdata.obs["sample"] == sample)
            & (mdata.obs["cluster_name"].str.contains(cluster_contains, na=False))
        ].copy()
        sample_data = add_obs_barcode_16um(sample_data, diameter_dict)
        sample_df = add_barcode_16um(sample_df, diameter_dict)
        kept_barcodes = sample_df.loc[sample_df["group"] == kept_group, "barcode_16um"]
        sample_data.obs["group"] = kept_group
        plot_data.append(sample_data[sample_data.obs["barcode_16um"].isin(kept_barcodes).values])
        others = sample_data.copy()
        others.obs["group"] = "Others"
        plot_data.append(others[~others.obs["barcode_16um"].isin(kept_barcodes).values])
    return sc.concat(plot_data)


def run_rank_genes(
    adata: sc.AnnData,
    *,
    groupby: str = "group",
    method: str = "t-test_overestim_var",
    exclude_genes: list[str] | None = None,
) -> sc.AnnData:
    """Run scanpy DEG testing with optional gene exclusion."""
    adata = adata.copy()
    if exclude_genes:
        keep = ~adata.var_names.isin(exclude_genes)
        adata = adata[:, keep].copy()
    sc.tl.rank_genes_groups(adata, groupby=groupby, method=method)
    return adata


def deg_result_to_dataframe(adata: sc.AnnData, ref_group: str) -> pd.DataFrame:
    """Convert rank_genes_groups output for one reference group to a table."""
    result = adata.uns["rank_genes_groups"]
    return pd.DataFrame(
        {
            "gene": result["names"][ref_group],
            "logfc": result["logfoldchanges"][ref_group],
            "padj": result["pvals_adj"][ref_group],
            "pvalue": result["pvals"][ref_group],
            "score": result["scores"][ref_group],
        }
    )


def run_niche_deg(
    mdata: sc.AnnData,
    tables: dict[str, pd.DataFrame],
    diameter_dict: dict[str, float],
    config: NicheDegConfig,
) -> tuple[sc.AnnData, pd.DataFrame]:
    """Run clone-group DEG inside a spatial niche."""
    expand_df = tables["expand_df"]
    cluster_df = tables["cluster_df"]
    receptor_df = tables["receptor_df"]
    group_clone_map = {
        spec.label: filter_expand_clones(expand_df, cluster_df, niches=config.niches, spec=spec)
        for spec in config.groups
    }
    plot_df = build_clone_plot_df(receptor_df, group_clone_map)
    adata = subset_adata_by_clone_barcodes(
        mdata,
        plot_df,
        diameter_dict,
        cluster_name=config.cluster_name,
        cluster_contains=config.cluster_contains,
        groups=[spec.label for spec in config.groups],
    )
    exclude = IGH_EXCLUDE_GENES if config.exclude_ig_genes else None
    adata = run_rank_genes(adata, method=config.deg_method, exclude_genes=exclude)
    ref_group = config.ref_group or config.groups[-1].label
    deg_df = deg_result_to_dataframe(adata, ref_group)
    return adata, deg_df


def run_kept_others_deg(
    mdata: sc.AnnData,
    tables: dict[str, pd.DataFrame],
    diameter_dict: dict[str, float],
    config: KeptOthersDegConfig,
) -> tuple[sc.AnnData, pd.DataFrame, pd.DataFrame]:
    """Run fibroblast Kept/Lost DEG with optional Others contrast."""
    expand_df = tables["expand_df"]
    cluster_df = tables["cluster_df"]
    receptor_df = tables["receptor_df"]
    group_clone_map = {
        spec.label: filter_expand_clones(expand_df, cluster_df, niches=config.niches, spec=spec)
        for spec in config.groups
    }
    plot_df = build_clone_plot_df(receptor_df, group_clone_map)
    if config.comparison_mode == "kept_vs_others":
        adata = subset_adata_kept_vs_others(
            mdata,
            plot_df,
            diameter_dict,
            kept_group=config.ref_group,
            cluster_contains=config.cluster_contains,
        )
    else:
        adata = subset_adata_by_clone_barcodes(
            mdata,
            plot_df,
            diameter_dict,
            cluster_contains=config.cluster_contains,
            groups=[spec.label for spec in config.groups],
        )
    adata = run_rank_genes(adata, method=config.deg_method)
    deg_df = deg_result_to_dataframe(adata, config.ref_group)
    return adata, deg_df, plot_df


def run_go_enrichment(
    deg_df: pd.DataFrame,
    *,
    direction: str,
    gene_set: str = "GO_Biological_Process_2023",
    top_n: int = 50,
    min_genes_in_term: int = 3,
    organism: str = "Human",
) -> pd.DataFrame:
    """Run Enrichr GO enrichment on top up- or down-regulated genes."""
    if direction == "up":
        genes = (
            deg_df[deg_df["logfc"] > 0]
            .sort_values("padj")
            .head(top_n)["gene"]
            .tolist()
        )
    else:
        genes = (
            deg_df[deg_df["logfc"] < 0]
            .sort_values("padj")
            .head(top_n)["gene"]
            .tolist()
        )
    if not genes:
        return pd.DataFrame(columns=["Term", "Genes", "p_vals", "odds_ratio"])
    enr = gp.enrichr(
        gene_list=genes,
        gene_sets=[gene_set],
        organism=organism,
        outdir=None,
        no_plot=True,
    )
    rows: list[dict[str, Any]] = []
    for _, row in enr.results.iterrows():
        gene_list = [g for g in str(row["Genes"]).split(";") if g]
        if len(gene_list) <= min_genes_in_term:
            continue
        rows.append(
            {
                "Term": row["Term"],
                "Genes": gene_list,
                "p_vals": row.get("Adjusted P-value", np.nan),
                "odds_ratio": row.get("Odds Ratio", np.nan),
            }
        )
    return pd.DataFrame(rows)


def build_fibro_markers(zhang_deg_path: str | Path) -> dict[str, list[str]]:
    """Build de-duplicated Zhang fibroblast marker gene lists."""
    zhang_df = pd.read_csv(zhang_deg_path, sep="\t")
    markers = {
        label: list(set(zhang_df[zhang_df["cluster"].isin(clusters)]["gene"].tolist()))
        for label, clusters in ZHANG_FIBRO_CLUSTERS.items()
    }
    shared = set()
    keys = list(markers)
    for i, left in enumerate(keys):
        for right in keys[i + 1 :]:
            shared |= set(markers[left]) & set(markers[right])
    for label in markers:
        markers[label] = sorted(set(markers[label]) - shared)
    return markers


def score_fibro_clusters(mdata: sc.AnnData, fibro_markers: dict[str, list[str]]) -> sc.AnnData:
    """Score and assign Zhang fibroblast subtypes on merged AnnData."""
    adata = mdata.copy()
    sc.tl.score_genes(adata, gene_list=fibro_markers["Myofibro"], score_name="myofibro_score")
    sc.tl.score_genes(
        adata, gene_list=fibro_markers["Progenitor-like"], score_name="progenitor_like_score"
    )
    sc.tl.score_genes(
        adata, gene_list=fibro_markers["Inflammatory"], score_name="inflammatory_score"
    )
    score_cols = ["myofibro_score", "progenitor_like_score", "inflammatory_score"]
    adata.obs["fibro_cluster"] = "unknown"
    adata.obs["fibro_max"] = adata.obs[score_cols].max(axis=1)
    positive = adata.obs["fibro_max"] > 0
    adata.obs.loc[positive, "fibro_cluster"] = (
        adata.obs.loc[positive, score_cols].idxmax(axis=1).str.split("_").str[0]
    )
    return adata


def compute_fibro_counts(
    mdata: sc.AnnData,
    *,
    fibro_only: bool = False,
) -> pd.DataFrame:
    """Count fibroblast subtypes per sample_id."""
    obs = mdata.obs
    if fibro_only:
        obs = obs[obs["cluster_name"].str.contains("Fibroblasts", na=False)]
    counts = obs.groupby(["sample_id", "fibro_cluster"]).size().unstack(fill_value=0)
    for col in FIBRO_CLUSTER_COLS:
        if col not in counts.columns:
            counts[col] = 0
    return counts[FIBRO_CLUSTER_COLS]


def sort_counts_by_sample_id(counts: pd.DataFrame) -> pd.DataFrame:
    """Sort fibroblast count table by PD1 sample ordering."""
    order = sorted(counts.index, key=parse_sample_id)
    return counts.loc[order]


def build_group_layout(
    sample_ids: list[str],
    *,
    gap_width: float = 1.0,
) -> tuple[list[str], list[tuple[str, int, int]], list[float], list[str]]:
    """Build grouped x positions with gaps between response/timepoint blocks."""
    groups = [sample_id_to_group(sid) for sid in sample_ids]
    group_indices: list[tuple[str, int, int]] = []
    current_group = groups[0]
    start = 0
    for idx, group in enumerate(groups):
        if group != current_group:
            group_indices.append((current_group, start, idx))
            start = idx
            current_group = group
    group_indices.append((current_group, start, len(groups)))
    x_positions: list[float] = []
    labels: list[str] = []
    pos = 0.0
    for grp_idx, (grp, start_idx, end_idx) in enumerate(group_indices):
        for sample_idx in range(start_idx, end_idx):
            x_positions.append(pos)
            labels.append(sample_ids[sample_idx])
            pos += 1.0
        if grp_idx != len(group_indices) - 1:
            pos += gap_width
    return groups, group_indices, x_positions, labels


def prepare_stacked_bar_data(
    counts: pd.DataFrame,
    mdata: sc.AnnData,
    *,
    mode: str,
    gap_width: float = 1.0,
    test_pairs: list[tuple[str, str]] | None = None,
) -> StackedBarResult:
    """Prepare stacked fibroblast bar chart values and Mann-Whitney tests."""
    counts_sorted = sort_counts_by_sample_id(counts)
    if mode == "normalized_total":
        denom = mdata.obs.groupby("sample_id").size().reindex(counts_sorted.index).fillna(0)
        values = counts_sorted.div(denom, axis=0).fillna(0)
    elif mode == "proportion":
        values = counts_sorted.div(counts_sorted.sum(axis=1), axis=0).fillna(0)
    else:
        values = counts_sorted.astype(float)
    groups, group_indices, x_positions, labels = build_group_layout(
        counts_sorted.index.tolist(), gap_width=gap_width
    )
    test_pairs = test_pairs or [
        ("before_response", "before_non-response"),
        ("after_response", "after_non-response"),
    ]
    p_values: list[tuple[tuple[str, str], float]] = []
    for group_a, group_b in test_pairs:
        idx_a = [i for i, g in enumerate(groups) if g == group_a]
        idx_b = [i for i, g in enumerate(groups) if g == group_b]
        a_vals = values.iloc[idx_a]["myofibro"] if idx_a else pd.Series(dtype=float)
        b_vals = values.iloc[idx_b]["myofibro"] if idx_b else pd.Series(dtype=float)
        if len(a_vals) and len(b_vals):
            try:
                _, pval = mannwhitneyu(a_vals, b_vals, alternative="two-sided")
            except Exception:
                pval = np.nan
        else:
            pval = np.nan
        p_values.append(((group_a, group_b), pval))
    return StackedBarResult(
        counts=counts_sorted,
        values=values,
        groups=groups,
        group_indices=group_indices,
        x_positions=x_positions,
        xticklabels=labels,
        p_values=p_values,
    )


def annotate_plot_df_with_fibro(
    plot_df: pd.DataFrame,
    mdata: sc.AnnData,
) -> pd.DataFrame:
    """Map fibroblast subtype and niche labels onto clone barcodes."""
    out = plot_df.copy()
    obs = mdata.obs.copy()
    obs["barcode_16um"] = (
        obs["sample"].astype(str) + "_" + obs.index.to_series().str.split("-").str[0]
    )
    mapping = obs.set_index("barcode_16um")
    out["barcode_16um"] = (
        out["sample"].astype(str) + "_" + out["barcode"].astype(str).str.split("-").str[0]
    )
    out["fibro_cluster"] = out["barcode_16um"].map(mapping["fibro_cluster"])
    out["cluster_name"] = out["barcode_16um"].map(mapping["cluster_name"])
    return out


def join_prepost_tables(
    before_df: pd.DataFrame,
    after_df: pd.DataFrame,
    *,
    before_gene_col: str = "gene",
    after_gene_col: str = "gene",
    suffixes: tuple[str, str] = ("_before", "_after"),
) -> pd.DataFrame:
    """Outer-join before/after DEG tables on gene index."""
    left = before_df.copy()
    right = after_df.copy()
    if before_gene_col in left.columns:
        left = left.set_index(before_gene_col)
    if after_gene_col in right.columns:
        right = right.set_index(after_gene_col)
    return left.join(right, how="outer", lsuffix=suffixes[0], rsuffix=suffixes[1])


def classify_deg_group_logfc(
    row: pd.Series,
    *,
    logfc_before_col: str,
    logfc_after_col: str,
    padj_before_col: str,
    padj_after_col: str,
    padj_threshold: float = 0.05,
    logfc_threshold: float = 2.0,
) -> str:
    """Classify a gene by concordant pre/post logFC significance."""
    sig_before = row[padj_before_col] < padj_threshold
    sig_after = row[padj_after_col] < padj_threshold
    up_before = sig_before and row[logfc_before_col] > logfc_threshold
    down_before = sig_before and row[logfc_before_col] < -logfc_threshold
    up_after = sig_after and row[logfc_after_col] > logfc_threshold
    down_after = sig_after and row[logfc_after_col] < -logfc_threshold
    if up_before and up_after:
        return "both sig up"
    if down_before and down_after:
        return "both sig down"
    if up_before and not sig_after:
        return "only sig up in before"
    if up_after and not sig_before:
        return "only sig up in after"
    if down_before and not sig_after:
        return "only sig down in before"
    if down_after and not sig_before:
        return "only sig down in after"
    return "neither"


def classify_deg_group_score(
    row: pd.Series,
    plot_df: pd.DataFrame,
    *,
    score_before_col: str,
    score_after_col: str,
    padj_before_col: str,
    padj_after_col: str,
    padj_threshold: float = 0.01,
) -> str:
    """Classify a gene by concordant pre/post score quantiles."""
    sig_before = row[padj_before_col] < padj_threshold
    sig_after = row[padj_after_col] < padj_threshold
    up_before = sig_before and row[score_before_col] > plot_df[score_before_col].quantile(0.95)
    down_before = sig_before and row[score_before_col] < plot_df[score_before_col].quantile(0.05)
    up_after = sig_after and row[score_after_col] > plot_df[score_after_col].quantile(0.95)
    down_after = sig_after and row[score_after_col] < plot_df[score_after_col].quantile(0.05)
    if up_before and up_after:
        return "both sig up"
    if down_before and down_after:
        return "both sig down"
    if up_before and not sig_after:
        return "only sig up in before"
    if up_after and not sig_before:
        return "only sig up in after"
    if down_before and not sig_after:
        return "only sig down in before"
    if down_after and not sig_before:
        return "only sig down in after"
    return "neither"


def annotate_prepost_deg_groups(
    plot_df: pd.DataFrame,
    *,
    mode: str = "logfc",
    logfc_before_col: str = "logfc_before",
    logfc_after_col: str = "logfc_after",
    padj_before_col: str = "padj_before",
    padj_after_col: str = "padj_after",
    score_before_col: str = "score_before",
    score_after_col: str = "score_after",
) -> pd.DataFrame:
    """Add ``deg_group`` labels to a joined pre/post DEG table."""
    out = plot_df.copy()
    if mode == "logfc":
        out["deg_group"] = out.apply(
            classify_deg_group_logfc,
            axis=1,
            logfc_before_col=logfc_before_col,
            logfc_after_col=logfc_after_col,
            padj_before_col=padj_before_col,
            padj_after_col=padj_after_col,
        )
    else:
        out["deg_group"] = out.apply(
            classify_deg_group_score,
            axis=1,
            plot_df=out,
            score_before_col=score_before_col,
            score_after_col=score_after_col,
            padj_before_col=padj_before_col,
            padj_after_col=padj_after_col,
        )
    return out


def build_fibro_myofibro_crosstab(
    plot_df: pd.DataFrame,
    *,
    timepoint: str | None = None,
) -> tuple[pd.DataFrame, np.ndarray, float, float, int]:
    """Build Kept/Lost by myofibro/others contingency and chi-square stats."""
    df = add_timepoint_response_labels(plot_df)
    df = df.dropna(subset=["cluster_name"])
    df = df[df["cluster_name"].str.contains("Fibroblasts", na=False)].copy()
    if timepoint is not None:
        df = df[df["timepoint"] == timepoint]
    df["fibro_recat"] = np.where(df["fibro_cluster"] == "myofibro", "myofibro", "others")
    crosstab = (
        df.groupby(["group", "fibro_recat"])
        .size()
        .unstack(fill_value=0)
        .reindex(index=["Kept", "Lost"], columns=["myofibro", "others"], fill_value=0)
    )
    heatmap = np.zeros((2, 2))
    for i, fibro in enumerate(["myofibro", "others"]):
        col_sum = crosstab[fibro].sum() if fibro in crosstab.columns else 0
        for j, group in enumerate(["Kept", "Lost"]):
            val = crosstab.loc[group, fibro] if group in crosstab.index else 0
            heatmap[i, j] = val
        if col_sum > 0:
            heatmap[i, :] = heatmap[i, :] / col_sum
    chi2_table = (
        df.groupby(["fibro_recat", "group"])
        .size()
        .unstack(fill_value=0)
        .reindex(index=["myofibro", "others"], columns=["Kept", "Lost"], fill_value=0)
    )
    if chi2_table.values.sum() > 0:
        chi2, pval, dof, _ = chi2_contingency(chi2_table.values)
    else:
        chi2, pval, dof = np.nan, np.nan, np.nan
    return crosstab, heatmap, chi2, pval, int(dof) if not np.isnan(dof) else 0


def save_deg_outputs(
    deg_df: pd.DataFrame,
    output_csv: str | Path,
    *,
    run_go: bool = False,
    go_prefix: str | Path | None = None,
    gene_set: str = "GO_Biological_Process_2023",
) -> None:
    """Write DEG table and optional GO enrichment outputs."""
    output_csv = Path(output_csv)
    ensure_dir(output_csv.parent)
    deg_df.to_csv(output_csv, index=False)
    if not run_go or go_prefix is None:
        return
    go_prefix = Path(go_prefix)
    for direction in ("up", "down"):
        go_df = run_go_enrichment(deg_df, direction=direction, gene_set=gene_set)
        go_df.to_csv(go_prefix.with_name(f"{go_prefix.name}_go_{direction}.csv"), index=False)
