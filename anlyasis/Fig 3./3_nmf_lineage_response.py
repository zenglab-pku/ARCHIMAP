"""Core analysis for Fig3 NMF, BCR lineage, and TCR response (no plotting)."""

from __future__ import annotations

import json
import pickle
import warnings
from pathlib import Path
from typing import Any, Iterable, Literal, Sequence

import numpy as np
import pandas as pd
import scanpy as sc
from Bio.Seq import Seq
from Bio.pairwise2 import align
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import squareform
from scipy.stats import chi2_contingency
from sklearn.cluster import AgglomerativeClustering
from sklearn.decomposition import NMF

warnings.filterwarnings("ignore")

ResponseGroup = Literal["response", "non-response"]
Timepoint = Literal["before", "after"]
SharedExpand = Literal["Shared", "Pre", "Post", "Pre-Only"]
DepletedExpand = Literal["Pre-Only"]
NewlyExpand = Literal["Post-Only"]

PROGRAM_NAMES: list[str] = [f"Program {i}" for i in range(1, 6)]
TIMEPOINT_ORDER: list[str] = ["before", "after"]
RESPONSE_ORDER: list[str] = ["response", "non-response"]
SHARED_EXPAND: list[str] = ["Shared", "Pre", "Post", "Pre-Only"]
LINEAGE_EXPAND: list[str] = ["Shared", "Post", "Pre"]
LINEAGE_NICHES: list[str] = ["B Cell Aggregates", "Mucosal Epithelial"]


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


def ensure_dir(path: str | Path) -> Path:
    """Create directory if missing and return resolved path."""
    resolved = Path(path).expanduser().resolve()
    resolved.mkdir(parents=True, exist_ok=True)
    return resolved


def load_json_dict(path: str | Path) -> dict[str, Any]:
    """Load a JSON dictionary from disk."""
    with open(path) as handle:
        return json.load(handle)


def parse_sample_id(sample_id: str) -> dict[str, str]:
    """Parse ``P01_before_response`` style identifiers."""
    parts = str(sample_id).split("_")
    if len(parts) >= 3:
        return {"patient_id": parts[0], "timepoint": parts[1], "response": parts[2]}
    return {"patient_id": sample_id, "timepoint": "unknown", "response": "unknown"}


def parse_timepoint(sample_id: str) -> str:
    """Return before/after from sample_id."""
    return parse_sample_id(sample_id)["timepoint"]


def parse_response(sample_id: str) -> str:
    """Return response/non-response from sample_id."""
    return parse_sample_id(sample_id)["response"]


def p_to_stars(p: float) -> str:
    """Map chi-square p-value to significance stars."""
    if pd.isna(p):
        return "NA"
    if p < 1e-3:
        return "***"
    if p < 1e-2:
        return "**"
    if p < 5e-2:
        return "*"
    return "ns"


def assign_barcode_16um(
    df: pd.DataFrame,
    diameter_dict: dict[str, float],
    *,
    row_col: str,
    col_col: str,
    sample_col: str = "sample",
    out_col: str = "barcode_16um",
) -> pd.DataFrame:
    """Assign 16 µm bin barcodes from full-resolution pixel coordinates."""
    out = df.copy()
    out[out_col] = pd.NA
    for sample in out[sample_col].unique():
        mask = out[sample_col] == sample
        diameter = diameter_dict[sample] * 2
        rows = (out.loc[mask, row_col] // diameter).astype(int).astype(str)
        cols = (out.loc[mask, col_col] // diameter).astype(int).astype(str)
        out.loc[mask, out_col] = rows + "_" + cols
    return out


def map_cluster_to_niche(cluster_name: str) -> str:
    """Collapse fibroblast and smooth-muscle cluster labels to niche names."""
    mapping = {
        "Immune Infiltrated Fibroblasts": "Fibroblasts",
        "Pro-inflammatory Fibroblasts": "Fibroblasts",
        "Smooth Muscle": "Muscularis",
        "Immune Infiltrated Smooth Muscle": "Muscularis",
    }
    return mapping.get(cluster_name, cluster_name)


# ---------------------------------------------------------------------------
# NMF (G_nmf_t_cell_bins)
# ---------------------------------------------------------------------------


def prepare_t_cell_hvg_data(
    h5_path: str | Path,
    tcr_path: str | Path,
    diameter_dict: dict[str, float],
    *,
    n_top_genes: int = 5000,
    batch_key: str = "sample",
) -> sc.AnnData:
    """Subset T-cell bins with TCR overlap and select HVGs."""
    mdata = sc.read_h5ad(h5_path)
    sc.pp.log1p(mdata)

    mdata.obs = assign_barcode_16um(
        mdata.obs,
        diameter_dict,
        row_col="pxl_row_in_fullres",
        col_col="pxl_col_in_fullres",
        sample_col="sample",
    )

    tcr_df = pd.read_csv(tcr_path, sep="\t", index_col=0)
    tcr_df = assign_barcode_16um(
        tcr_df,
        diameter_dict,
        row_col="pxl_row_in_fullres_shifted",
        col_col="pxl_col_in_fullres_shifted",
        sample_col="sample",
    )

    mdata_index = mdata.obs["sample"].astype(str) + "_" + mdata.obs["barcode_16um"].astype(str)
    tcr_index = tcr_df["sample"].astype(str) + "_" + tcr_df["barcode_16um"].astype(str)
    mask = mdata_index.isin(tcr_index)
    t_data = mdata[mask].copy()

    sc.pp.highly_variable_genes(t_data, n_top_genes=n_top_genes, batch_key=batch_key, inplace=True)
    return t_data[:, t_data.var.highly_variable].copy()


def run_nmf_decomposition(
    hvg_data: sc.AnnData,
    *,
    n_components: int,
    random_state: int = 0,
    max_iter: int = 500,
) -> tuple[np.ndarray, np.ndarray, NMF]:
    """Fit NMF and return W, H, and fitted model."""
    model = NMF(n_components=n_components, init="random", random_state=random_state, max_iter=max_iter)
    x = hvg_data.X.toarray() if hasattr(hvg_data.X, "toarray") else np.asarray(hvg_data.X)
    w = model.fit_transform(x)
    h = model.components_
    return w, h, model


def compute_h_correlation_matrix(h: np.ndarray) -> np.ndarray:
    """Pearson correlation between NMF component loading vectors."""
    n = h.shape[0]
    corr = np.eye(n, dtype=float)
    for i in range(n):
        for j in range(i + 1, n):
            r = np.corrcoef(h[i], h[j])[0, 1]
            corr[i, j] = r
            corr[j, i] = r
    return corr


def fit_consensus_clustering(
    corr_matrix: np.ndarray,
    *,
    min_clusters: int = 2,
    max_clusters: int = 14,
    n_resamples: int = 100,
    resample_frac: float = 0.5,
):
    """Run consensus clustering on component correlation matrix."""
    from consensusclustering import ConsensusClustering

    cluster_obj = AgglomerativeClustering(n_clusters=10, metric="cosine", linkage="average")
    consensus = ConsensusClustering(
        cluster_obj,
        min_clusters=min_clusters,
        max_clusters=max_clusters,
        n_resamples=n_resamples,
        resample_frac=resample_frac,
        k_param="n_clusters",
    )
    consensus.fit(corr_matrix)
    return consensus


def get_dendrogram_order(corr_matrix: np.ndarray) -> list[int]:
    """Return component order from average-linkage clustering of correlations."""
    dist = 1.0 - corr_matrix
    np.fill_diagonal(dist, 0.0)
    condensed = squareform(dist, checks=False)
    z = linkage(condensed, method="average")
    return list(leaves_list(z))


def build_program_cluster_order(order: Sequence[int]) -> list[list[int]]:
    """Map dendrogram positions to five NMF program component groups."""
    groups = [
        list(order[i] for i in range(2, 8)),
        list(order[i] for i in range(8, 13)),
        list(order[i] for i in range(26, 33)),
        list(order[i] for i in range(33, 40)),
        [4, 32, 13, 17],
    ]
    return groups


def build_program_scores_df(
    w: np.ndarray,
    hvg_data: sc.AnnData,
    cluster_order: Sequence[Sequence[int]],
) -> pd.DataFrame:
    """Aggregate NMF components into five program scores per bin."""
    w_df = pd.DataFrame(w, index=hvg_data.obs_names)
    for i, cluster in enumerate(cluster_order):
        w_df[f"Program {i + 1}"] = w_df[list(cluster)].mean(axis=1)
    w_df["cluster_name"] = hvg_data.obs["cluster_name"].values
    w_df["barcode_16um"] = hvg_data.obs["barcode_16um"].values
    w_df["sample_id"] = hvg_data.obs["sample_id"].values
    w_df["timepoint"] = w_df["sample_id"].map(parse_timepoint)
    w_df["response"] = w_df["sample_id"].map(parse_response)
    w_df["niche"] = w_df["cluster_name"].map(map_cluster_to_niche).astype("category")
    program_cols = [f"Program {i}" for i in range(1, 6)]
    w_df["program_top"] = w_df[program_cols].idxmax(axis=1)
    return w_df


def run_program_umap(
    w_df: pd.DataFrame,
    *,
    n_neighbors: int = 30,
    min_dist: float = 0.3,
    random_state: int = 0,
) -> np.ndarray:
    """Embed five program scores with UMAP."""
    import umap

    program_cols = [f"Program {i}" for i in range(1, 6)]
    reducer = umap.UMAP(
        n_components=2,
        random_state=random_state,
        n_neighbors=n_neighbors,
        min_dist=min_dist,
    )
    return reducer.fit_transform(w_df[program_cols].values)


def top_genes_per_program(
    h: np.ndarray,
    hvg_data: sc.AnnData,
    cluster_order: Sequence[Sequence[int]],
    *,
    n_genes: int = 5000,
) -> list[list[str]]:
    """Return ranked gene names for each program group."""
    gene_names = hvg_data.var_names.to_numpy()
    result: list[list[str]] = []
    for group in cluster_order:
        idx = np.argsort(h[list(group)].mean(axis=0))[::-1][:n_genes]
        result.append(gene_names[idx].tolist())
    return result


def matched_shared_tcr_bins(
    tcr_expand_path: str | Path,
    tcr_path: str | Path,
    *,
    expand_values: Iterable[str] = ("Shared", "Pre", "Post", "Pre-Only"),
) -> pd.DataFrame:
    """Return sample_id/barcode_16um for bins overlapping shared TCR clones."""
    tcr_expand_df = pd.read_csv(tcr_expand_path, sep="\t", index_col=0)
    tcr_df = pd.read_csv(tcr_path, sep="\t", index_col=0)
    expand_df = tcr_expand_df[tcr_expand_df["expand"].isin(list(expand_values))]
    shared_ids = set(expand_df["sample_id"] + "_" + expand_df["clone"])
    tcr_df = tcr_df.copy()
    tcr_df["sample_clone"] = tcr_df["sample_id"] + "_" + tcr_df["clone"]
    matched = tcr_df[tcr_df["sample_clone"].isin(shared_ids)].copy()
    result = matched[["sample_id", "barcode_16um"]].drop_duplicates().copy()
    result["timepoint"] = result["sample_id"].map(parse_timepoint)
    result["response"] = result["sample_id"].map(parse_response)
    return result


def response_bin_indices(
    w_df: pd.DataFrame,
    matched_bins: pd.DataFrame,
    *,
    timepoint: str,
    response: str,
) -> np.ndarray:
    """Return row indices in w_df for matched bins at a timepoint/response."""
    w_ids = w_df["sample_id"].astype(str) + "_" + w_df["barcode_16um"].astype(str)
    target_ids = set(
        matched_bins.loc[
            (matched_bins["timepoint"] == timepoint) & (matched_bins["response"] == response),
            "sample_id",
        ].astype(str)
        + "_"
        + matched_bins.loc[
            (matched_bins["timepoint"] == timepoint) & (matched_bins["response"] == response),
            "barcode_16um",
        ].astype(str)
    )
    return np.where(w_ids.isin(target_ids))[0]


def program_distribution_props(
    w_df: pd.DataFrame,
    *,
    response: str,
) -> pd.DataFrame:
    """Normalized program counts before vs after for one response group."""
    sub = w_df[w_df["response"] == response].copy()
    counts = (
        sub.groupby(["program_top", "timepoint"])
        .size()
        .unstack(fill_value=0)
    )
    return counts.divide(counts.sum(axis=0), axis=1)


def niche_distribution_props(
    w_df: pd.DataFrame,
    *,
    response: str,
) -> pd.DataFrame:
    """Normalized niche counts before vs after for one response group."""
    sub = w_df[w_df["response"] == response].copy()
    counts = (
        sub.groupby(["niche", "timepoint"])
        .size()
        .unstack(fill_value=0)
    )
    props = counts.divide(counts.sum(axis=0), axis=1)
    order = props.sum(axis=1).sort_values(ascending=False).index.tolist()
    return props.loc[order, TIMEPOINT_ORDER]


def program_niche_heatmap_table(w_df: pd.DataFrame) -> pd.DataFrame:
    """Program-by-niche proportion table."""
    table = w_df.groupby("niche")["program_top"].value_counts().unstack(fill_value=0)
    return table.div(table.sum(axis=1), axis=0)


def prepare_program_spatial_scatter(
    hvg_data: sc.AnnData,
    w_df: pd.DataFrame,
    *,
    sample_id: str,
    value_col: str,
    scale_factor_dict: dict[str, float],
) -> pd.DataFrame:
    """Prepare scaled x/y/value table for program spatial plotting."""
    sample_mask = w_df["sample_id"] == sample_id
    obs_names = w_df.index[sample_mask]
    sub = w_df.loc[sample_mask].copy()
    adata_sub = hvg_data[obs_names]
    lib = sample_id.split("_")[0]
    scale = scale_factor_dict.get(lib, 1.0)
    coords = adata_sub.obsm["spatial"]
    return pd.DataFrame(
        {
            "x": coords[:, 0] * scale,
            "y": coords[:, 1] * scale,
            "hue": sub[value_col].values,
        }
    )


# ---------------------------------------------------------------------------
# BCR lineage (H_lineage_pre_post)
# ---------------------------------------------------------------------------


def load_bcr_lineage_tables(
    bcr_path: str | Path,
    cdr1_path: str | Path,
    cdr2_path: str | Path,
    bcr_cluster_path: str | Path,
    bcr_expand_path: str | Path,
    ref_cdr_path: str | Path,
    diameter_dict: dict[str, float],
) -> dict[str, pd.DataFrame]:
    """Load and preprocess BCR, CDR1/CDR2, cluster, and expansion tables."""
    bcr_merge_df = pd.read_csv(bcr_path, sep="\t", index_col=0)
    cdr1_merge_df = pd.read_csv(cdr1_path, sep="\t", index_col=0)
    cdr2_merge_df = pd.read_csv(cdr2_path, sep="\t", index_col=0)
    bcr_cluster_df = pd.read_csv(bcr_cluster_path, sep="\t", index_col=0)
    bcr_expand_df = pd.read_csv(bcr_expand_path, sep="\t", index_col=0)
    ref_df = pd.read_csv(ref_cdr_path, index_col=0)

    bcr_merge_df = assign_barcode_16um(
        bcr_merge_df,
        diameter_dict,
        row_col="pxl_row_in_fullres_shifted",
        col_col="pxl_col_in_fullres_shifted",
        sample_col="sample",
    )
    cdr1_merge_df = assign_barcode_16um(
        cdr1_merge_df,
        diameter_dict,
        row_col="pxl_row_in_fullres",
        col_col="pxl_col_in_fullres",
        sample_col="sample",
    )
    cdr2_merge_df = assign_barcode_16um(
        cdr2_merge_df,
        diameter_dict,
        row_col="pxl_row_in_fullres",
        col_col="pxl_col_in_fullres",
        sample_col="sample",
    )

    for df in (cdr1_merge_df, cdr2_merge_df):
        df["CDR3_v"] = df["allVHitsWithScore"].str.split("*").str[0]

    cdr1_merge_df["CDR1_ref"] = cdr1_merge_df["CDR3_v"].map(ref_df["CDR1"])
    cdr2_merge_df["CDR2_ref"] = cdr2_merge_df["CDR3_v"].map(ref_df["CDR2"])

    cdr1_merge_df["CDR1_distance"] = cdr1_merge_df.apply(
        lambda row: len(row["CDR1_ref"])
        - align.globalms(
            Seq(row["nSeqImputedCDR1"]),
            Seq(row["CDR1_ref"]),
            1,
            0,
            0,
            0,
            score_only=True,
        ),
        axis=1,
    )
    cdr2_merge_df["CDR2_distance"] = cdr2_merge_df.apply(
        lambda row: len(row["CDR2_ref"])
        - align.globalms(
            Seq(row["nSeqImputedCDR2"]),
            Seq(row["CDR2_ref"]),
            1,
            0,
            0,
            0,
            score_only=True,
        ),
        axis=1,
    )

    cdr3_v_counts = (
        bcr_merge_df[bcr_merge_df["nSeqImputedCDR3"] != "region_not_covered"]
        .groupby(["sample_id", "clone"])["CDR3_v"]
        .value_counts()
        .reset_index(name="count")
    )
    idx = cdr3_v_counts.groupby(["sample_id", "clone"])["count"].idxmax()
    cdr3_v_map = (
        cdr3_v_counts.loc[idx]
        .set_index(["sample_id", "clone"])["CDR3_v"]
        .to_dict()
    )
    mask = bcr_merge_df["nSeqImputedCDR3"] == "region_not_covered"
    bcr_merge_df.loc[mask, "CDR3_v"] = bcr_merge_df[mask].apply(
        lambda row: cdr3_v_map.get((row["sample_id"], row["clone"]), row.get("CDR3_v")),
        axis=1,
    )

    merge_cols = ["sample_id", "barcode_16um", "CDR3_v"]
    cdr1_bcr_merge_df = pd.merge(bcr_merge_df, cdr1_merge_df, on=merge_cols, how="inner", suffixes=("_bcr", "_cdr1"))
    cdr2_bcr_merge_df = pd.merge(bcr_merge_df, cdr2_merge_df, on=merge_cols, how="inner", suffixes=("_bcr", "_cdr2"))

    bcr_expand_df = bcr_expand_df.copy()
    bcr_expand_df["clone_id"] = bcr_expand_df["sample_id"].astype(str) + "," + bcr_expand_df["clone"].astype(str)
    bcr_expand_df["niche"] = bcr_expand_df["clone_id"].map(bcr_cluster_df["niche"])
    bcr_expand_df["cluster_name"] = (
        bcr_expand_df["sample_id"].str.split("_").str[0] + "_" + bcr_expand_df["cluster_id"].astype(str)
    )

    return {
        "bcr_merge_df": bcr_merge_df,
        "cdr1_bcr_merge_df": cdr1_bcr_merge_df,
        "cdr2_bcr_merge_df": cdr2_bcr_merge_df,
        "bcr_expand_df": bcr_expand_df,
    }


def build_shared_lineage_df(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Attach CDR1/CDR2 distances to shared/pre/post BCR expansion clones."""
    bcr_expand_df = tables["bcr_expand_df"]
    shared_df = bcr_expand_df[bcr_expand_df["expand"].isin(LINEAGE_EXPAND)].copy()
    shared_df["cluster_name"] = shared_df["sample_id"].str.split("_").str[0] + "_" + shared_df["cluster_id"].astype(str)
    shared_df["timepoint"] = shared_df["sample_id"].map(parse_timepoint)

    cdr1_distance_df = (
        tables["cdr1_bcr_merge_df"].groupby(["sample_id", "clone"])["CDR1_distance"].max()
    )
    cdr2_distance_df = (
        tables["cdr2_bcr_merge_df"].groupby(["sample_id", "clone"])["CDR2_distance"].max()
    )
    shared_df["CDR1_distance"] = shared_df.apply(
        lambda row: cdr1_distance_df.get((row["sample_id"], row["clone"]), np.nan),
        axis=1,
    )
    shared_df["CDR2_distance"] = shared_df.apply(
        lambda row: cdr2_distance_df.get((row["sample_id"], row["clone"]), np.nan),
        axis=1,
    )
    return shared_df


def build_lineage_distance_pivot(shared_df: pd.DataFrame, bcr_expand_df: pd.DataFrame) -> pd.DataFrame:
    """Pivot mean CDR1+CDR2 germline distance by cluster and timepoint."""
    cdr1 = shared_df.groupby(["cluster_name", "timepoint"])["CDR1_distance"].mean().unstack()
    cdr2 = shared_df.groupby(["cluster_name", "timepoint"])["CDR2_distance"].mean().unstack()
    merged = pd.concat(
        [
            cdr1.rename(columns={"before": "CDR1_before", "after": "CDR1_after"}),
            cdr2.rename(columns={"before": "CDR2_before", "after": "CDR2_after"}),
        ],
        axis=1,
    ).fillna(0)
    distance_df = pd.DataFrame(
        {
            "before": merged.filter(regex="before").sum(axis=1),
            "after": merged.filter(regex="after").sum(axis=1),
        }
    )
    meta = bcr_expand_df.drop_duplicates("cluster_name").set_index("cluster_name")
    distance_df["expand"] = distance_df.index.map(meta["expand"])
    distance_df["response"] = distance_df.index.map(meta["sample_id"].map(parse_response))
    long_df = distance_df.reset_index().melt(
        id_vars=["cluster_name", "expand", "response"],
        value_vars=["before", "after"],
        var_name="timepoint",
        value_name="mean_CDR1_CDR2_distance",
    )
    return long_df.sort_values("cluster_name")


def lineage_panel_table(
    distance_df_pivot: pd.DataFrame,
    shared_df: pd.DataFrame,
    *,
    response: str,
    expand_values: Sequence[str],
    niches: Sequence[str],
) -> pd.DataFrame:
    """Filter lineage distance table for one response/expand/niche panel."""
    rows: list[pd.DataFrame] = []
    for niche in niches:
        niche_clusters = shared_df.loc[
            (shared_df["niche"] == niche) & (shared_df["timepoint"] == "after"),
            "cluster_name",
        ].unique()
        sub = distance_df_pivot[
            (distance_df_pivot["response"] == response)
            & (distance_df_pivot["expand"].isin(list(expand_values)))
            & (distance_df_pivot["cluster_name"].isin(niche_clusters))
        ].copy()
        sub["niche"] = niche
        rows.append(sub)
    return pd.concat(rows, axis=0) if rows else pd.DataFrame()


# ---------------------------------------------------------------------------
# TCR response (M_response_within_shared)
# ---------------------------------------------------------------------------


def load_tcr_response_tables(
    tcr_expand_path: str | Path,
    tcr_cluster_path: str | Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load TCR expansion and niche-label tables."""
    tcr_expand_df = pd.read_csv(tcr_expand_path, sep="\t", index_col=0)
    tcr_proportion_df = pd.read_csv(tcr_cluster_path, sep="\t", index_col=0)
    tcr_expand_df.index = tcr_expand_df["sample_id"] + "," + tcr_expand_df["clone"]
    return tcr_expand_df, tcr_proportion_df


def build_tcr_merged_df(
    tcr_expand_df: pd.DataFrame,
    tcr_proportion_df: pd.DataFrame,
) -> pd.DataFrame:
    """Merge TCR expansion labels with spatial niche assignments."""
    return pd.concat([tcr_proportion_df["niche"], tcr_expand_df], axis=1).dropna()


def _dedupe_cluster_count(sub_df: pd.DataFrame) -> int:
    """Count unique sample_id/cluster_id pairs."""
    return int(sub_df.drop_duplicates(subset=["sample_id", "cluster_id"]).shape[0])


def build_chi_contingency(
    sub_df: pd.DataFrame,
    *,
    niche: str | None = None,
    shared_values: Sequence[str] = ("Post", "Pre", "Shared"),
    depleted_values: Sequence[str] = ("Pre-Only",),
    count_mode: Literal["clone", "cell"] = "clone",
    compare_response: bool = False,
) -> tuple[np.ndarray, float]:
    """Build 2x2 contingency table and chi-square p-value."""
    df = sub_df.copy()
    if niche is not None and not compare_response:
        in_niche = df["niche"] == niche
    else:
        in_niche = pd.Series(True, index=df.index)

    def _count(mask: pd.Series, *, halve_shared: bool) -> float:
        part = df[mask]
        if count_mode == "cell":
            n = float(part.drop_duplicates(["sample_id", "cluster_id"])["before_count"].sum())
        else:
            n = float(_dedupe_cluster_count(part))
        return n / 2.0 if halve_shared else n

    if compare_response:
        rows = [
            [
                _count(df["expand"].isin(shared_values) & df["sample_id"].str.contains("non-response"), halve_shared=True),
                _count(df["expand"].isin(depleted_values) & df["sample_id"].str.contains("non-response"), halve_shared=False),
            ],
            [
                _count(df["expand"].isin(shared_values) & ~df["sample_id"].str.contains("non-response"), halve_shared=True),
                _count(df["expand"].isin(depleted_values) & ~df["sample_id"].str.contains("non-response"), halve_shared=False),
            ],
        ]
    else:
        rows = [
            [
                _count(df["expand"].isin(shared_values) & in_niche, halve_shared=True),
                _count(df["expand"].isin(depleted_values) & in_niche, halve_shared=False),
            ],
            [
                _count(df["expand"].isin(shared_values) & ~in_niche, halve_shared=True),
                _count(df["expand"].isin(depleted_values) & ~in_niche, halve_shared=False),
            ],
        ]

    counts = np.array(rows, dtype=float)
    if counts.sum() == 0:
        return counts, np.nan
    try:
        _, p, _, _ = chi2_contingency(counts)
    except ValueError:
        p = np.nan
    return counts, p


def summarize_niche_chi_tests(
    tcr_df: pd.DataFrame,
    *,
    shared_values: Sequence[str] = ("Post", "Pre", "Shared"),
    depleted_values: Sequence[str] = ("Pre-Only",),
    compare_response: bool = True,
) -> pd.DataFrame:
    """Summarize chi-square tests for every niche."""
    records: list[dict[str, Any]] = []
    for niche in sorted(tcr_df["niche"].dropna().unique()):
        sub = tcr_df[tcr_df["niche"] == niche]
        counts, p = build_chi_contingency(
            sub,
            niche=niche,
            shared_values=shared_values,
            depleted_values=depleted_values,
            compare_response=compare_response,
        )
        row_sums = counts.sum(axis=1, keepdims=True)
        props = np.divide(counts, row_sums, out=np.zeros_like(counts), where=row_sums > 0)
        records.append(
            {
                "niche": niche,
                "p": p,
                "neglog10p": -np.log10(p) if pd.notna(p) and p > 0 else 0.0,
                "stars": p_to_stars(p),
                "shared_nr": props[0, 0],
                "depleted_nr": props[0, 1],
                "shared_r": props[1, 0],
                "depleted_r": props[1, 1],
                "shared_nr_n": int(counts[0, 0]),
                "depleted_nr_n": int(counts[0, 1]),
                "shared_r_n": int(counts[1, 0]),
                "depleted_r_n": int(counts[1, 1]),
            }
        )
    return pd.DataFrame(records).sort_values(["p", "niche"], na_position="last").reset_index(drop=True)


def assign_tcr_expand_types(tcr_df: pd.DataFrame) -> pd.DataFrame:
    """Label clones as Kept/Lost/Time-specific based on niche retention."""
    assigned = tcr_df.assign(patient=lambda x: x["sample_id"].str.split("_").str[0]).reset_index()
    if "index" in assigned.columns:
        assigned = assigned.rename(columns={"index": "tcr_id"})
    else:
        assigned["tcr_id"] = assigned["sample_id"] + "," + assigned["clone"]

    expand_type = (
        assigned.groupby(["patient", "cluster_id"])["expand"]
        .apply(lambda s: "Timepoint-specific" if s.isin(["Pre-Only", "Post-Only"]).any() else "Shared")
        .rename("expand_type")
    )
    assigned = assigned.merge(expand_type.reset_index(), on=["patient", "cluster_id"], how="left")

    timepoint_niches = (
        assigned.groupby(["patient", "cluster_id", "timepoint"])["niche"]
        .apply(lambda s: set(s.dropna().unique()))
        .unstack()
    )

    def _kept_or_lost(row: pd.Series) -> str:
        if "before" not in timepoint_niches.columns or "after" not in timepoint_niches.columns:
            return "Lost"
        before = row.get("before", set())
        after = row.get("after", set())
        if not isinstance(before, set):
            before = set()
        if not isinstance(after, set):
            after = set()
        return "Kept" if len(before & after) > 0 else "Lost"

    kept_map = timepoint_niches.apply(_kept_or_lost, axis=1)
    assigned["expand_type"] = assigned.apply(
        lambda row: "Time-specific"
        if row["expand_type"] == "Timepoint-specific"
        else kept_map.get((row["patient"], row["cluster_id"]), "Lost"),
        axis=1,
    )
    assigned["timepoint"] = assigned["sample_id"].map(parse_timepoint)
    assigned["response"] = assigned["sample_id"].map(parse_response)
    return assigned


def prepare_spatial_scatter(
    tcr_df: pd.DataFrame,
    sample_prefix: str,
    scale_factor_dict: dict[str, float],
    *,
    hue_col: str = "expand",
    x_col: str = "pxl_col_in_fullres_shifted",
    y_col: str = "pxl_row_in_fullres_shifted",
) -> pd.DataFrame:
    """Prepare scaled x/y/hue table for TCR spatial scatter plotting."""
    sample_name = sample_prefix.split("-")[0]
    scale = scale_factor_dict[sample_name]
    sub = tcr_df[tcr_df["sample"] == sample_prefix].copy()
    sub["x"] = sub[x_col] * scale
    sub["y"] = sub[y_col] * scale
    sub["hue"] = sub[hue_col].astype(str)
    return sub[["x", "y", "hue"]]
