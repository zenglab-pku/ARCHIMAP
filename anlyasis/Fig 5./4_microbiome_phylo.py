"""Core analysis helpers for microbiome phylogeny and FAPROTAX workflows.
"""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import scanpy as sc
from tqdm import tqdm


@dataclass
class GenusEnrichmentSets:
    """Tumor and non-tumor genus labels from chi-square testing."""

    tumor: set[str]
    non_tumor: set[str]
    sig_tumor: set[str]
    sig_non_tumor: set[str]


@dataclass
class PhyloDistanceResult:
    """Pairwise phylogenetic distance matrix and matched genus paths."""

    dist_df: pd.DataFrame
    genus_list: list[str]
    genus_to_taxpath: dict[str, str]


def ensure_dir(path: str | Path) -> Path:
    """Create a directory (including parents) if missing."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def get_genus_from_tax_path(tax_path: str) -> str | None:
    """Return the deepest non-empty taxonomic level from a SILVA path."""
    items = [part for part in str(tax_path).split(";") if part.strip()]
    return items[-1] if items else None


def load_taxonomy_indexed(taxonomy_file: str | Path) -> pd.DataFrame:
    """Load SILVA taxonomy with genus labels indexed by full tax path."""
    tax_df = pd.read_csv(taxonomy_file, sep="\t", index_col=0, header=None)
    tax_df["genus"] = tax_df.index.map(get_genus_from_tax_path)
    tax_df["tax_path"] = tax_df.index
    return tax_df


def load_taxonomy_table(taxonomy_file: str | Path) -> pd.DataFrame:
    """Load SILVA taxonomy with Name, tax id, and type columns."""
    tax_df = pd.read_csv(taxonomy_file, sep="\t", header=None, index_col=None).iloc[:, [0, 1, 2]]
    tax_df.columns = ["Name", "tax", "type"]
    tax_df["micro"] = tax_df["Name"].str.split(";").str[-2]
    return tax_df


def load_merged_micro_cluster(path: str | Path) -> pd.DataFrame:
    """Load cluster-merged microbiome reads with spatial coordinates."""
    return pd.read_csv(path, sep="\t", index_col=0)


def load_chi2_results(path: str | Path) -> pd.DataFrame:
    """Load tumor vs non-tumor chi-square enrichment results."""
    return pd.read_csv(path, sep="\t", index_col=0)


def filter_abundant_genera(
    micro_df: pd.DataFrame,
    *,
    count_col: str = "micro",
    min_count: int = 100,
) -> list[str]:
    """Return genera exceeding an abundance threshold."""
    counts = micro_df[count_col].value_counts()
    return counts[counts > min_count].index.tolist()


def build_genus_taxpath_map(
    tax_df: pd.DataFrame,
    genera: Iterable[str],
) -> dict[str, str]:
    """Map genus names to unique SILVA tax paths."""
    genera = set(genera)
    matched = (
        tax_df[tax_df["genus"].isin(genera)][["genus", "tax_path"]]
        .drop_duplicates("genus")
        .set_index("genus")
    )
    return matched["tax_path"].to_dict()


def phylodist(path1: str, path2: str) -> float:
    """Compute LCA depth distance between two semicolon-delimited tax paths."""
    levels1 = [part for part in path1.split(";") if part.strip()]
    levels2 = [part for part in path2.split(";") if part.strip()]
    shared = 0
    for left, right in zip(levels1, levels2):
        if left == right:
            shared += 1
        else:
            break
    return float((len(levels1) - shared) + (len(levels2) - shared))


def compute_phylo_distance_matrix(
    genus_list: list[str],
    genus_to_taxpath: dict[str, str],
    *,
    show_progress: bool = True,
) -> pd.DataFrame:
    """Build a symmetric genus-by-genus phylogenetic distance matrix."""
    n = len(genus_list)
    dist_mat = np.zeros((n, n), dtype=float)
    index_iter = tqdm(range(n), desc="Phylo distances") if show_progress else range(n)
    for i in index_iter:
        for j in range(i, n):
            g1, g2 = genus_list[i], genus_list[j]
            if g1 in genus_to_taxpath and g2 in genus_to_taxpath:
                distance = phylodist(genus_to_taxpath[g1], genus_to_taxpath[g2])
            else:
                distance = np.nan
            dist_mat[i, j] = dist_mat[j, i] = distance
    return pd.DataFrame(dist_mat, index=genus_list, columns=genus_list)


def run_phylo_distance_analysis(
    micro_cluster_file: str | Path,
    taxonomy_file: str | Path,
    *,
    min_count: int = 100,
    show_progress: bool = True,
) -> PhyloDistanceResult:
    """Compute abundant-genus phylogenetic distances from merged microbiome reads."""
    micro_df = load_merged_micro_cluster(micro_cluster_file)
    tax_df = load_taxonomy_indexed(taxonomy_file)
    abundant_genera = filter_abundant_genera(micro_df, min_count=min_count)
    genus_to_taxpath = build_genus_taxpath_map(tax_df, abundant_genera)
    genus_list = [genus for genus in abundant_genera if genus in genus_to_taxpath]
    dist_df = compute_phylo_distance_matrix(
        genus_list,
        genus_to_taxpath,
        show_progress=show_progress,
    )
    return PhyloDistanceResult(dist_df=dist_df, genus_list=genus_list, genus_to_taxpath=genus_to_taxpath)


def save_phylo_distance_matrix(dist_df: pd.DataFrame, output_file: str | Path) -> None:
    """Write a genus distance matrix to TSV."""
    output_file = Path(output_file)
    ensure_dir(output_file.parent)
    dist_df.to_csv(output_file, sep="\t")


def build_genus_enrichment_sets(
    chi2_df: pd.DataFrame,
    *,
    sig_pvalue: float = 1e-30,
) -> GenusEnrichmentSets:
    """Split chi-square genera into tumor and non-tumor enrichment sets."""
    tumor = set(chi2_df.loc[chi2_df["l2fc"] > 0, "genus"])
    non_tumor = set(chi2_df.loc[chi2_df["l2fc"] < 0, "genus"])
    sig_tumor = set(chi2_df.loc[(chi2_df["l2fc"] > 0) & (chi2_df["p_value"] < sig_pvalue), "genus"])
    sig_non_tumor = set(chi2_df.loc[(chi2_df["l2fc"] < 0) & (chi2_df["p_value"] < sig_pvalue), "genus"])
    return GenusEnrichmentSets(
        tumor=tumor,
        non_tumor=non_tumor,
        sig_tumor=sig_tumor,
        sig_non_tumor=sig_non_tumor,
    )


def classify_genus_enrichment(genus: str, enrichment: GenusEnrichmentSets) -> str:
    """Assign one genus to a chi-square enrichment category."""
    if genus in enrichment.sig_tumor:
        return "sig_tumor"
    if genus in enrichment.tumor:
        return "tumor"
    if genus in enrichment.sig_non_tumor:
        return "sig_non_tumor"
    if genus in enrichment.non_tumor:
        return "non_tumor"
    return "other"


def subset_distance_matrix(dist_df: pd.DataFrame, genera: Iterable[str]) -> pd.DataFrame:
    """Restrict a distance matrix to one genus list, preserving order."""
    genera = [genus for genus in genera if genus in dist_df.index]
    return dist_df.loc[genera, genera]


def load_micro_data(path: str | Path) -> sc.AnnData:
    """Load microbiome spatial AnnData."""
    return sc.read_h5ad(path)


def prepare_micro_data(
    micro_data: sc.AnnData,
    *,
    top_n: int = 200,
    malignant_keyword: str = "Malignant",
    macrophage_keyword: str = "Macrophages",
) -> tuple[sc.AnnData, pd.DataFrame]:
    """QC, tumor-region labeling, and top-genera count table for FAPROTAX."""
    adata = micro_data.copy()
    sc.pp.calculate_qc_metrics(adata, log1p=False, percent_top=None, inplace=True)
    tumor_mask = adata.obs["cluster_name"].str.contains(malignant_keyword, na=False) | adata.obs[
        "cluster_name"
    ].str.contains(macrophage_keyword, na=False)
    adata.obs["tumor_region"] = tumor_mask.map({True: "Tumor", False: "Non-Tumor"})

    top_genera = adata.var.total_counts.sort_values(ascending=False).head(top_n).index.tolist()
    subset = adata[:, top_genera].copy()
    count_df = pd.DataFrame(subset.X, index=subset.obs_names, columns=subset.var_names)
    meta_df = subset.obs[["tumor_region", "sample_id"]].copy()
    count_df = pd.concat([count_df, meta_df], axis=1)
    count_df["patient"] = count_df["sample_id"].str.split("_").str[0]
    return subset, count_df


def build_region_count_table(count_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate genus counts by sample and tumor region for FAPROTAX input."""
    return (
        count_df.assign(region=lambda df: df["sample_id"].astype(str) + "," + df["tumor_region"])
        .drop(columns=["patient", "sample_id", "tumor_region"])
        .groupby("region")
        .sum()
        .T
    )


def attach_taxonomy_to_wide(
    wide_df: pd.DataFrame,
    tax_df: pd.DataFrame,
) -> pd.DataFrame:
    """Map genus rows to SILVA taxonomy strings for FAPROTAX."""
    out = wide_df.copy()
    taxonomy_map = tax_df.drop_duplicates(subset=["micro"]).set_index("micro")["Name"]
    out["taxonomy"] = out.index.map(taxonomy_map).str.replace(";", "; ")
    return out


def write_faprotax_input(wide_df: pd.DataFrame, output_file: str | Path) -> None:
    """Write the FAPROTAX count table with taxonomy as the row index."""
    output_file = Path(output_file)
    ensure_dir(output_file.parent)
    wide_df.set_index("taxonomy").to_csv(output_file, sep="\t")


def run_faprotax_collapse(
    *,
    input_file: str | Path,
    output_file: str | Path,
    groups_file: str | Path,
    report_file: str | Path,
    collapse_script: str | Path,
    conda_env: str = "scanpy",
    taxonomy_col: str = "taxonomy",
    comment_char: str = "#",
) -> None:
    """Run FAPROTAX collapse_table.py inside a conda/mamba environment."""
    cmd = [
        "mamba",
        "run",
        "-n",
        conda_env,
        "python",
        str(collapse_script),
        "-i",
        str(input_file),
        "-o",
        str(output_file),
        "-g",
        str(groups_file),
        "-d",
        taxonomy_col,
        "-c",
        comment_char,
        "-r",
        str(report_file),
        "-n",
        "columns_after_collapsing",
        "-v",
        "-f",
    ]
    subprocess.run(cmd, check=True)


def prepare_spatial_scatter_df(
    micro_df: pd.DataFrame,
    enrichment: GenusEnrichmentSets,
    *,
    genera: Iterable[str] | None = None,
    x_col: str = "pxl_col_in_fullres",
    y_col: str = "pxl_row_in_fullres",
    genus_col: str = "micro",
) -> pd.DataFrame:
    """Build spatial scatter input for chi-square enriched genera."""
    plot_df = micro_df.copy()
    if genera is not None:
        plot_df = plot_df[plot_df[genus_col].isin(set(genera))]
    plot_df = plot_df.rename(columns={x_col: "x", y_col: "y", genus_col: "genus"})
    plot_df["enrichment"] = plot_df["genus"].map(lambda genus: classify_genus_enrichment(genus, enrichment))
    plot_df = plot_df[plot_df["enrichment"] != "other"].copy()
    plot_df["hue"] = plot_df["enrichment"]
    return plot_df[["x", "y", "genus", "enrichment", "hue"]]
