"""Core analysis helpers for microbiome abundance workflows (Fig 5).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Literal

import numpy as np
import pandas as pd
import scanpy as sc
from scipy.stats import chi2_contingency, mannwhitneyu, ttest_ind
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.preprocessing import LabelEncoder
from tqdm import tqdm


DEFAULT_SAMPLE_MAP: dict[str, str] = {
    "libHD057C9": "P01_before_response",
    "libHD113B11": "P01_after_response",
    "libHD124C4-1": "P02_before_response",
    "libHD124C4-2": "P03_before_response",
    "libHD114B12": "P02_after_response",
    "libHD116B10": "P03_after_response",
    "libHD120B12": "P04_before_response",
    "libHD115B9": "P04_after_response",
    "libHD121C2": "P05_before_response",
    "libHD125C5": "P05_after_response",
    "libHD123C9-1": "P06_before_non-response",
    "libHD123C9-2": "P07_before_non-response",
    "libHD129C6": "P06_after_non-response",
    "libHD117B11": "P07_after_non-response",
    "libHD122C3-1": "P08_before_non-response",
    "libHD122C3-2": "P09_before_non-response",
    "libHD118B12": "P08_after_non-response",
    "libHD130C7": "P09_after_non-response",
    "libHD119B11": "P10_before_non-response",
    "libHD126C8": "P10_after_non-response",
}

BEFORE_LIBRARY_SAMPLES = [
    "libHD057C9",
    "libHD124C4",
    "libHD124C4",
    "libHD120B12",
    "libHD119B11",
    "libHD121C2",
    "libHD123C9",
    "libHD123C9",
    "libHD122C3",
    "libHD122C3",
]
AFTER_LIBRARY_SAMPLES = [
    "libHD113B11",
    "libHD114B12",
    "libHD116B10",
    "libHD115B9",
    "libHD126C8",
    "libHD125C5",
    "libHD129C6",
    "libHD117B11",
    "libHD118B12",
    "libHD130C7",
]

CLUSTER_NAME_ALIASES = {
    "Pro-inflammatory Fibroblasts": "Fibrogenic Malignant",
    "Immune Infiltrated Fibroblasts": "Fibrogenic Malignant",
    "Smooth Muscle": "Muscularis",
    "Immune Infiltrated Smooth Muscle": "Muscularis",
}

NicheScope = Literal["all", "malignant", "normal", "cluster"]
TimeScope = Literal["before", "after", "all", "response", "non-response"]


@dataclass
class LdaResult:
    """Outputs from response-vs-non-response LDA on genus counts."""

    group_name: str
    scope: str
    lda_df: pd.DataFrame
    coef_df: pd.DataFrame
    sig_coef_df: pd.DataFrame
    rel_abund_df: pd.DataFrame
    lda_projection_pvalue: float | None = None


@dataclass
class VolcanoResult:
    """Niche enrichment statistics for one coef-sign and timepoint."""

    coef_sign: str
    timepoint: str
    table: pd.DataFrame


@dataclass
class TaxaSignBarResult:
    """Summary statistics for +/- LDA taxa barplots."""

    cluster_name: str
    summary: pd.DataFrame
    plot_df: pd.DataFrame
    pvalues: dict[str, float]


@dataclass
class FusobacteriumResult:
    """Fusobacterium proportion comparison across response groups."""

    counts: pd.DataFrame
    ttest_pvalues: dict[str, float | None]


def ensure_dir(path: str | Path) -> Path:
    """Create a directory (including parents) if missing."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def load_json_dict(path: str | Path) -> dict[str, Any]:
    """Load a JSON object from disk."""
    with open(path) as handle:
        return json.load(handle)


def load_taxonomy_table(taxonomy_file: str | Path) -> pd.DataFrame:
    """Load SILVA taxonomy names keyed by tax id."""
    tax_df = pd.read_csv(taxonomy_file, sep="\t", header=None, usecols=[0, 1, 2])
    tax_df.columns = ["Name", "tax", "type"]
    return tax_df.set_index("tax")


def point_side(x: float, y: float, *, x1: float = 2000, y1: float = 500, x2: float = 5200, y2: float = 5100) -> str:
    """Return whether a point lies left/right of a reference line."""
    cross = (x2 - x1) * (y - y1) - (y2 - y1) * (x - x1)
    if cross > 0:
        return "left"
    if cross < 0:
        return "right"
    return "on"


def map_sample_id(
    sample_id: str,
    pxl_col: float,
    pxl_row: float,
    scale_factor: float,
    sample_map: dict[str, str] | None = None,
) -> str:
    """Resolve a library id to a patient/timepoint sample id using spatial coords."""
    sample_map = sample_map or DEFAULT_SAMPLE_MAP
    col = pxl_col * scale_factor
    row = pxl_row * scale_factor
    if sample_id == "libHD124C4":
        key = "libHD124C4-1" if col < 2800 else "libHD124C4-2"
        return sample_map[key]
    if sample_id == "libHD123C9":
        key = "libHD123C9-1" if col < 3500 else "libHD123C9-2"
        return sample_map[key]
    if sample_id == "libHD122C3":
        key = "libHD122C3-1" if point_side(col, row) == "left" else "libHD122C3-2"
        return sample_map[key]
    return sample_map[sample_id]


def _read_micro_spatial(sample: str, microbiome_dir: str | Path) -> pd.DataFrame:
    """Load mapped microbiome reads for one library, optionally merging a _1 file."""
    microbiome_dir = Path(microbiome_dir)
    micro_df = pd.read_csv(microbiome_dir / f"{sample}.micro.spatial.tsv", sep="\t", index_col=0)
    micro_df = micro_df[~micro_df.barcode.isna()]
    micro_df = micro_df[micro_df.is_mapped == "C"]
    alt_path = microbiome_dir / f"{sample}_1.micro.spatial.tsv"
    if alt_path.exists():
        micro_df_1 = pd.read_csv(alt_path, sep="\t", index_col=0)
        micro_df_1 = micro_df_1[~micro_df_1.barcode.isna()]
        micro_df_1 = micro_df_1[micro_df_1.is_mapped == "C"]
        micro_df = pd.concat([micro_df, micro_df_1], axis=0)
    return micro_df.drop_duplicates(subset=["barcode", "umi", "tax"])


def build_genus_dataframe(
    *,
    taxonomy_file: str | Path,
    microbiome_dir: str | Path,
    before_samples: Iterable[str] = BEFORE_LIBRARY_SAMPLES,
    after_samples: Iterable[str] = AFTER_LIBRARY_SAMPLES,
    sample_map: dict[str, str] | None = None,
    scale_factor_dict: dict[str, float] | None = None,
) -> pd.DataFrame:
    """Load genus-level microbiome reads across all PD-1 libraries."""
    tax_df = load_taxonomy_table(taxonomy_file)
    name_lookup = tax_df["Name"].to_dict()
    type_lookup = tax_df["type"].to_dict()
    genus_df = pd.DataFrame()
    for sample in list(before_samples) + list(after_samples):
        micro_df = _read_micro_spatial(sample, microbiome_dir)
        tax_id_series = micro_df["tax"].str.rstrip(")").str.split(" ").str[-1].astype(int)
        spatial_df = micro_df.copy()
        spatial_df["Name"] = tax_id_series.map(name_lookup)
        spatial_df["type"] = tax_id_series.map(type_lookup)
        spatial_df = spatial_df[
            (spatial_df["type"] == "genus") & ~spatial_df["Name"].str.contains("uncultured", na=False)
        ].copy()
        spatial_df["sample"] = sample
        genus_df = pd.concat([genus_df, spatial_df], axis=0)

    genus_df = genus_df.drop_duplicates(subset=["barcode", "umi", "sample", "tax"])
    genus_df = genus_df[genus_df["in_tissue"] > 0].copy()
    if scale_factor_dict is not None:
        genus_df["sample_id"] = genus_df.apply(
            lambda row: map_sample_id(
                row["sample"],
                row["pxl_col_in_fullres"],
                row["pxl_row_in_fullres"],
                scale_factor_dict[row["sample"]],
                sample_map=sample_map,
            ),
            axis=1,
        )
    genus_df["micro"] = genus_df["Name"].str.split(";").str[-2]
    return genus_df


def save_merged_micro_table(genus_df: pd.DataFrame, output_file: str | Path) -> None:
    """Write the slim merged microbiome table used downstream."""
    cols = [
        "barcode",
        "umi",
        "pxl_row_in_fullres",
        "pxl_col_in_fullres",
        "sample",
        "sample_id",
        "micro",
    ]
    ensure_dir(Path(output_file).parent)
    genus_df[cols].to_csv(output_file, sep="\t", index=False)


def parse_sample_name(sample_id: str) -> tuple[str, str, str]:
    """Split ``P01_before_response`` into patient, timepoint, and response."""
    patient, timepoint, response = sample_id.split("_")
    return patient, timepoint, response


def sort_sample_columns(columns: Iterable[str]) -> list[str]:
    """Order sample ids by patient, timepoint, then response status."""

    def sort_key(sample_id: str) -> tuple[int, int, int]:
        patient, timepoint, response = parse_sample_name(sample_id)
        return (
            int(patient[1:]),
            0 if timepoint == "before" else 1,
            0 if response == "response" else 1,
        )

    return sorted(columns, key=sort_key)


def build_sample_count_matrix(
    genus_df: pd.DataFrame,
    *,
    sample_ids: Iterable[str] | None = None,
    top_n: int | None = None,
) -> pd.DataFrame:
    """Build a taxa-by-sample raw count matrix."""
    sample_ids = list(sample_ids or genus_df["sample_id"].unique())
    counts: dict[str, dict[str, int]] = {}
    for sample_id in sample_ids:
        sub_df = genus_df[genus_df["sample_id"] == sample_id]
        series = sub_df.groupby("micro").size().sort_values(ascending=False)
        if top_n is not None:
            series = series.head(top_n)
        counts[sample_id] = series.to_dict()
    return pd.DataFrame(counts).fillna(0)


def build_relative_abundance_plot_df(
    sample_count_df: pd.DataFrame,
    *,
    top_n: int = 19,
    include_others: bool = True,
) -> pd.DataFrame:
    """Return a taxa-by-sample relative abundance table with optional Others row."""
    top_taxa = sample_count_df.sum(axis=1).sort_values(ascending=False).head(top_n).index.tolist()
    rel_abund_df = sample_count_df.div(sample_count_df.sum(axis=0), axis=1)
    plot_df = rel_abund_df.loc[top_taxa].copy()
    if include_others:
        plot_df.loc["Others"] = 1 - plot_df.sum(axis=0)
    return plot_df[sort_sample_columns(plot_df.columns)]


def summarize_sample_microbiome(genus_df: pd.DataFrame) -> pd.DataFrame:
    """Summarize genus richness and UMI counts per resolved sample id."""
    all_sample_ids = genus_df["sample_id"].unique()
    group_df = (
        genus_df.groupby("sample_id")
        .agg(barcode=("barcode", "nunique"), umi=("umi", "count"), micro=("micro", "nunique"))
        .reindex(all_sample_ids, fill_value=0)
        .reset_index()
    )
    parts = group_df["sample_id"].str.split("_", expand=True)
    group_df["timepoint"] = parts[1]
    group_df["response"] = parts[2]
    return group_df


def aggregate_um(
    adata: sc.AnnData,
    micro_df: pd.DataFrame,
    diameter: float,
    *,
    genes_to_include: list[str] | None = None,
) -> pd.DataFrame:
    """Bin microbiome reads to 16 µm grid coordinates and join cluster labels."""
    genes_to_include = genes_to_include or []
    adata = adata.copy()
    micro_df = micro_df.copy()
    adata.obs["x_16um"] = (adata.obs["pxl_col_in_fullres"] // diameter).astype(int)
    adata.obs["y_16um"] = (adata.obs["pxl_row_in_fullres"] // diameter).astype(int)
    micro_df["x_16um"] = (micro_df["pxl_col_in_fullres"] // diameter).astype(int)
    micro_df["y_16um"] = (micro_df["pxl_row_in_fullres"] // diameter).astype(int)

    map_df = pd.concat(
        [
            adata.obs,
            pd.DataFrame(
                adata[:, genes_to_include].X.toarray(),
                index=adata.obs_names,
                columns=genes_to_include,
            ),
        ],
        axis=1,
    )
    merge_df = pd.merge(micro_df, map_df, on=["x_16um", "y_16um"], how="inner")
    merge_df.dropna(inplace=True)
    if not merge_df.empty:
        merge_df.set_index(merge_df.columns[0], inplace=True)
    return merge_df


def normalize_cluster_name(cluster_name: str) -> str:
    """Apply notebook cluster aliases for fibroblast and muscle niches."""
    return CLUSTER_NAME_ALIASES.get(cluster_name, cluster_name)


def build_library_to_sample_table(sample_map: dict[str, str] | None = None) -> pd.DataFrame:
    """Return a lookup table from library prefix to resolved sample id."""
    sample_map = sample_map or DEFAULT_SAMPLE_MAP
    rows = [{"sample": lib, "sample_id": sid} for lib, sid in sample_map.items()]
    return pd.DataFrame(rows).set_index("sample_id")


def merge_micro_with_clusters(
    genus_df: pd.DataFrame,
    h5ad_path: str | Path,
    *,
    diameter_dict: dict[str, float],
    sample_map: dict[str, str] | None = None,
) -> pd.DataFrame:
    """Join microbiome reads with spatial cluster labels via 16 µm aggregation."""
    sample_map = sample_map or DEFAULT_SAMPLE_MAP
    lib_lookup = {v: k.split("-")[0] for k, v in sample_map.items()}
    mdata = sc.read_h5ad(h5ad_path)
    merged = pd.DataFrame()
    for sample_id in tqdm(genus_df["sample_id"].unique(), desc="Merge clusters"):
        lib_prefix = lib_lookup.get(sample_id, sample_id.split("_")[0])
        diameter = diameter_dict.get(lib_prefix, diameter_dict.get(sample_id.split("_")[0], 8)) * 2
        sample_data = aggregate_um(
            mdata[mdata.obs["sample_id"] == sample_id].copy(),
            genus_df[genus_df["sample_id"] == sample_id].copy(),
            diameter,
        )
        if sample_data.empty:
            continue
        sample_data["sample_id"] = sample_id
        sample_data["cluster_name"] = sample_data["cluster_name"].map(normalize_cluster_name)
        merged = pd.concat([merged, sample_data], axis=0)
    return merged


def _apply_niche_scope(df: pd.DataFrame, scope: NicheScope, cluster_name: str | None = None) -> pd.DataFrame:
    """Filter cluster-merged microbiome reads by niche scope."""
    if scope == "all":
        return df
    if scope == "malignant":
        mask = df["cluster_name"].str.contains("Malignant") | df["cluster_name"].str.contains("Macrophages")
        return df[mask]
    if scope == "normal":
        mask = ~(df["cluster_name"].str.contains("Malignant") | df["cluster_name"].str.contains("Macrophages"))
        return df[mask]
    if scope == "cluster":
        if not cluster_name:
            raise ValueError("cluster_name is required when scope='cluster'")
        return df[df["cluster_name"] == cluster_name]
    raise ValueError(f"Unknown niche scope: {scope}")


def build_cluster_micro_counts(
    bcr_data: pd.DataFrame,
    *,
    scope: NicheScope = "all",
    cluster_name: str | None = None,
) -> pd.DataFrame:
    """Build a genus count matrix from cluster-merged microbiome reads."""
    counts: dict[str, dict[str, int]] = {}
    for sample_id in bcr_data["sample_id"].unique():
        sub_df = _apply_niche_scope(
            bcr_data[bcr_data["sample_id"] == sample_id],
            scope,
            cluster_name=cluster_name,
        )
        counts[sample_id] = sub_df.groupby("micro").size().to_dict()
    return pd.DataFrame(counts).fillna(0)


def filter_taxa_by_total(
    count_df: pd.DataFrame,
    *,
    min_total: float | None = None,
    top_n: int | None = None,
) -> list[str]:
    """Select taxa passing an abundance cutoff and/or top-N filter."""
    totals = count_df.sum(axis=1).sort_values(ascending=False)
    if min_total is not None:
        totals = totals[totals > min_total]
    taxa = totals.index.tolist()
    if top_n is not None:
        taxa = taxa[:top_n]
    return taxa


def _select_lda_columns(count_df: pd.DataFrame, time_scope: TimeScope) -> list[str]:
    """Choose sample columns for an LDA comparison."""
    if time_scope == "all":
        return list(count_df.columns)
    if time_scope in {"before", "after"}:
        return [col for col in count_df.columns if parse_sample_name(col)[1] == time_scope]
    if time_scope == "response":
        return [col for col in count_df.columns if parse_sample_name(col)[2] == "response"]
    if time_scope == "non-response":
        return [col for col in count_df.columns if parse_sample_name(col)[2] == "non-response"]
    raise ValueError(f"Unknown time scope: {time_scope}")


def run_lda_discrimination(
    count_df: pd.DataFrame,
    *,
    scope: NicheScope,
    time_scope: TimeScope,
    group_name: str,
    taxa: Iterable[str] | None = None,
    coef_scale: Literal["raw", "abundance"] = "abundance",
    pval_cutoff: float = 1.0,
    top_coef_n: int = 20,
    taxon_pval_test: Literal["mannwhitneyu", "ttest"] = "mannwhitneyu",
) -> LdaResult:
    """Run response-vs-non-response LDA on relative genus abundance."""
    group_cols = _select_lda_columns(count_df, time_scope)
    rel_abund_df = count_df[group_cols].copy()
    if taxa is not None:
        rel_abund_df = rel_abund_df.loc[list(taxa)]
    rel_abund_df = rel_abund_df.div(rel_abund_df.sum(axis=0), axis=1).fillna(0)

    sample_labels = [parse_sample_name(col)[2] for col in rel_abund_df.columns]
    le = LabelEncoder()
    y = le.fit_transform(sample_labels)
    X = rel_abund_df.T.values
    lda = LinearDiscriminantAnalysis(n_components=1)
    x_lda = lda.fit_transform(X, y)

    lda_df = pd.DataFrame({"LDA1": x_lda.ravel(), "response": le.inverse_transform(y)})
    projection_pvalue = None
    groups = lda_df["response"].unique()
    if len(groups) == 2:
        vals0 = lda_df.loc[lda_df["response"] == groups[0], "LDA1"]
        vals1 = lda_df.loc[lda_df["response"] == groups[1], "LDA1"]
        _, projection_pvalue = ttest_ind(vals0, vals1, equal_var=False)

    taxa_pvals = []
    for taxon in rel_abund_df.index:
        vals = rel_abund_df.loc[taxon]
        group_response = vals[np.array(sample_labels) == "response"]
        group_nonresponse = vals[np.array(sample_labels) == "non-response"]
        if taxon_pval_test == "mannwhitneyu":
            _, pval = mannwhitneyu(group_response, group_nonresponse, alternative="two-sided")
        else:
            _, pval = ttest_ind(group_response, group_nonresponse, equal_var=False)
        taxa_pvals.append(pval)

    coef_values = lda.coef_[0]
    if coef_scale == "abundance":
        coef_values = coef_values * rel_abund_df.sum(axis=1).values

    coef_df = pd.DataFrame({"taxon": rel_abund_df.index, "coef": coef_values, "pval": taxa_pvals})
    coef_df["abs_coef"] = coef_df["coef"].abs()
    sig_coef_df = coef_df[coef_df["pval"] < pval_cutoff].sort_values("abs_coef", ascending=False).head(top_coef_n)

    return LdaResult(
        group_name=group_name,
        scope=scope,
        lda_df=lda_df,
        coef_df=coef_df,
        sig_coef_df=sig_coef_df,
        rel_abund_df=rel_abund_df,
        lda_projection_pvalue=projection_pvalue,
    )


def run_pca_on_samples(count_df: pd.DataFrame, *, n_components: int = 10) -> pd.DataFrame:
    """Run PCA on sample-wise relative abundance profiles."""
    rel_abund = count_df.div(count_df.sum(axis=0), axis=1).fillna(0).T
    pca = PCA(n_components=n_components)
    scores = pca.fit_transform(rel_abund.values)
    pc_cols = [f"PC{i + 1}" for i in range(n_components)]
    plot_df = pd.DataFrame(scores, columns=pc_cols, index=rel_abund.index)
    plot_df["response"] = plot_df.index.str.split("_").str[2]
    plot_df["timepoint"] = plot_df.index.str.split("_").str[1]
    plot_df["category"] = (
        plot_df["response"].map({"response": "Response", "non-response": "Non-response"})
        + "_"
        + plot_df["timepoint"].str.capitalize()
    )
    return plot_df


def build_sample_meta(sample_ids: Iterable[str]) -> pd.DataFrame:
    """Attach patient/timepoint/response metadata to sample ids."""
    rows = []
    for sample_id in sample_ids:
        parts = sample_id.split("_")
        if len(parts) != 3:
            continue
        patient, timepoint, response = parts
        rows.append(
            {
                "sample_id": sample_id,
                "Patient": patient,
                "Timepoint": timepoint.capitalize(),
                "Group": response,
            }
        )
    return pd.DataFrame(rows).set_index("sample_id")


def assign_taxon_coef_sign(bcr_data: pd.DataFrame, sig_coef_df: pd.DataFrame) -> pd.DataFrame:
    """Tag reads with Positive/Negative labels from LDA coefficients."""
    taxon_sign = sig_coef_df.set_index("taxon")["coef"].apply(lambda x: "Positive" if x > 0 else "Negative").to_dict()
    df = bcr_data[bcr_data["micro"].isin(sig_coef_df["taxon"].unique())].copy()
    df["coef_sign"] = df["micro"].map(taxon_sign)
    return df


def build_niche_proportion_table(
    tagged_df: pd.DataFrame,
    *,
    normalize_rows: bool = False,
) -> pd.DataFrame:
    """Count microbiome reads by sample, coef sign, and cluster."""
    proportion_df = (
        tagged_df.groupby(["sample_id", "coef_sign", "cluster_name"]).size().unstack().fillna(0).unstack()
    )
    if normalize_rows:
        proportion_df = proportion_df.div(proportion_df.sum(axis=1), axis=0).fillna(0)
    return proportion_df


def run_niche_volcano(
    proportion_df: pd.DataFrame,
    sample_meta: pd.DataFrame,
    *,
    timepoint: str,
    coef_sign: str,
    pseudo: float = 1e-6,
    test: Literal["mannwhitneyu", "chi2"] = "mannwhitneyu",
) -> VolcanoResult:
    """Compare response vs non-response niche enrichment for one coef-sign arm."""
    response_ids = sample_meta[sample_meta["Group"] == "response"].index
    nonresponse_ids = sample_meta[sample_meta["Group"] == "non-response"].index
    response_rows = [idx for idx in proportion_df.index if idx in response_ids and idx.split("_")[1] == timepoint]
    nonresponse_rows = [
        idx for idx in proportion_df.index if idx in nonresponse_ids and idx.split("_")[1] == timepoint
    ]
    resp_df = proportion_df.loc[response_rows].xs(coef_sign, axis=1, level=1)
    nonresp_df = proportion_df.loc[nonresponse_rows].xs(coef_sign, axis=1, level=1)

    rows = []
    for cluster in resp_df.columns:
        resp_in = resp_df[cluster].sum()
        resp_out = resp_df.drop(columns=[cluster]).sum().sum()
        nonresp_in = nonresp_df[cluster].sum()
        nonresp_out = nonresp_df.drop(columns=[cluster]).sum().sum()
        p_resp = (resp_in + pseudo) / (resp_in + resp_out + pseudo * 2)
        p_nonresp = (nonresp_in + pseudo) / (nonresp_in + nonresp_out + pseudo * 2)
        l2fc = np.log2(p_resp / p_nonresp)
        if test == "chi2":
            table = np.array([[resp_in, resp_out], [nonresp_in, nonresp_out]])
            _, pval, _, _ = chi2_contingency(table)
        else:
            _, pval = mannwhitneyu(resp_df[cluster].values, nonresp_df[cluster].values)
        rows.append({"Cluster": cluster, "L2FC": l2fc, "-log10(p)": -np.log10(pval + 1e-300)})
    return VolcanoResult(coef_sign=coef_sign, timepoint=timepoint, table=pd.DataFrame(rows))


def run_taxa_sign_barplot_stats(
    proportion_df: pd.DataFrame,
    *,
    cluster_name: str,
) -> TaxaSignBarResult:
    """Summarize +/- LDA taxa counts in one cluster for response comparison."""
    cluster_counts = proportion_df[cluster_name][["Negative", "Positive"]].reset_index()
    cluster_counts["Group"] = cluster_counts["sample_id"].apply(
        lambda sid: "Non-response" if "non-response" in sid else "Response"
    )
    plot_df = cluster_counts.melt(
        id_vars=["sample_id", "Group"],
        value_vars=["Negative", "Positive"],
        var_name="TaxaSign",
        value_name="RawCount",
    )
    summary = plot_df.groupby(["Group", "TaxaSign"])["RawCount"].agg(["mean", "sem"]).reset_index()
    pvalues: dict[str, float] = {}
    for taxa_sign in ["Negative", "Positive"]:
        group_resp = cluster_counts.loc[cluster_counts["Group"] == "Response", taxa_sign]
        group_nonresp = cluster_counts.loc[cluster_counts["Group"] == "Non-response", taxa_sign]
        _, pvalues[taxa_sign] = ttest_ind(group_resp, group_nonresp, equal_var=False)
    return TaxaSignBarResult(
        cluster_name=cluster_name,
        summary=summary,
        plot_df=plot_df,
        pvalues=pvalues,
    )


def summarize_cluster_umi_per_sample(bcr_data: pd.DataFrame) -> pd.DataFrame:
    """Compute log10 UMI counts per sample within each cluster."""
    umi_df = (
        bcr_data.assign(cluster_name=lambda df: df["cluster_name"].map(normalize_cluster_name))
        .groupby(["cluster_name", "sample_id"])["umi"]
        .nunique()
        .map(lambda x: np.log10(x + 1))
        .reset_index(name="umi")
    )
    order = umi_df.groupby("cluster_name")["umi"].median().sort_values(ascending=False).index
    umi_df["cluster_name"] = pd.Categorical(umi_df["cluster_name"], categories=order, ordered=True)
    return umi_df.sort_values(["cluster_name", "umi"])


def summarize_total_umi_per_cluster(bcr_data: pd.DataFrame) -> pd.Series:
    """Return total unique UMIs per cluster across all samples."""
    return bcr_data.groupby("cluster_name")["umi"].nunique().sort_values(ascending=False)


def run_fusobacterium_proportion_test(
    bcr_data: pd.DataFrame,
    *,
    cluster_name: str = "IL1B Macrophages",
    taxon: str = "Fusobacterium",
) -> FusobacteriumResult:
    """Compare Fusobacterium proportion between response groups by timepoint."""
    df = bcr_data[bcr_data["cluster_name"] == cluster_name].copy()
    coxiella_df = df[df["micro"] == taxon].copy()
    coxiella_df["Response"] = coxiella_df["sample_id"].apply(
        lambda sid: "Non-response" if "non-response" in sid else "Response"
    )
    coxiella_df["Timepoint"] = coxiella_df["sample_id"].apply(
        lambda sid: "Before" if "before" in sid else "After"
    )
    all_samples = df[["sample_id"]].drop_duplicates().copy()
    all_samples["Response"] = all_samples["sample_id"].apply(
        lambda sid: "Non-response" if "non-response" in sid else "Response"
    )
    all_samples["Timepoint"] = all_samples["sample_id"].apply(
        lambda sid: "Before" if "before" in sid else "After"
    )
    coxiella_counts = (
        coxiella_df.groupby(["sample_id", "Response", "Timepoint"]).size().reset_index(name="Taxon_count")
    )
    all_counts = df.groupby(["sample_id", "Response", "Timepoint"]).size().reset_index(name="All_count")
    merged = all_samples.merge(coxiella_counts, on=["sample_id", "Response", "Timepoint"], how="left")
    merged["Taxon_count"] = merged["Taxon_count"].fillna(0)
    merged = merged.merge(all_counts, on=["sample_id", "Response", "Timepoint"], how="left")
    merged["All_count"] = merged["All_count"].fillna(0)
    merged["Taxon_proportion"] = merged.apply(
        lambda row: row["Taxon_count"] / row["All_count"] if row["All_count"] > 0 else 0.0,
        axis=1,
    )
    pvalues: dict[str, float | None] = {}
    for timepoint in ["Before", "After"]:
        group = merged[merged["Timepoint"] == timepoint]
        resp = group.loc[group["Response"] == "Response", "Taxon_proportion"]
        nonresp = group.loc[group["Response"] == "Non-response", "Taxon_proportion"]
        if len(resp) > 1 and len(nonresp) > 1:
            _, pvalues[timepoint] = ttest_ind(resp, nonresp, equal_var=False)
        else:
            pvalues[timepoint] = None
    return FusobacteriumResult(counts=merged, ttest_pvalues=pvalues)


def build_micro_cluster_matrix(
    genus_df: pd.DataFrame,
    h5ad_path: str | Path,
    *,
    min_total: float = 1e4,
) -> pd.DataFrame:
    """Build a taxa-by-cluster UMI matrix for clustermap plotting."""
    merged = attach_cluster_labels_from_h5ad(genus_df, h5ad_path)
    cnt_df = merged.groupby(["micro", "cluster_name"])["umi"].nunique().unstack().fillna(0)
    return cnt_df.loc[cnt_df.sum(axis=1) > min_total]


def attach_cluster_labels_from_h5ad(
    genus_df: pd.DataFrame,
    h5ad_path: str | Path,
) -> pd.DataFrame:
    """Join cluster labels onto genus reads using 16 µm barcode ids."""
    mdata = sc.read_h5ad(h5ad_path)
    if "barcode_16um" not in mdata.obs.columns:
        mdata.obs["barcode_16um"] = mdata.obs_names.str.split("-").str[:2].str.join("-")
    mapping_df = mdata.obs[["barcode_16um", "cluster_name", "sample_id"]].set_index(["barcode_16um", "sample_id"])
    out = genus_df.copy()
    if "barcode_16um" not in out.columns:
        out["barcode_16um"] = out["barcode"].astype(str).str.split("-").str[:2].str.join("-")
    return out.merge(mapping_df["cluster_name"], left_on=["barcode_16um", "sample_id"], right_index=True, how="left")
