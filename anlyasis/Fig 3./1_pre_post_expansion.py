"""Core analysis for PD-1 pre/post clone expansion (no plotting).

"""

from __future__ import annotations

import json
from itertools import combinations
from pathlib import Path
from typing import Any, Iterable, Literal, Sequence

import networkx as nx
import numpy as np
import pandas as pd
import scanpy as sc
from scipy.cluster.hierarchy import fcluster, leaves_list, linkage
from scipy.stats import chi2_contingency, entropy, fisher_exact, mannwhitneyu, ttest_ind
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
import statsmodels.api as sm
from statsmodels.formula.api import ols
from statsmodels.stats.multicomp import pairwise_tukeyhsd

Receptor = Literal["bcr", "tcr"]
ExpandCategory = Literal["Pre-Only", "Pre", "Shared", "Post", "Post-Only"]

EXPAND_ORDER: list[str] = ["Pre-Only", "Pre", "Shared", "Post", "Post-Only"]
EXPAND_DETAILED_ORDER: list[str] = [
    "Pre-Only",
    "Pre/Shared/Post-Before",
    "Pre/Shared/Post-After",
    "Post-Only",
]
RESPONSE_ORDER: list[str] = ["response", "non-response"]
TIMEPOINT_ORDER: list[str] = ["before", "after"]


# ---------------------------------------------------------------------------
# Local utilities
# ---------------------------------------------------------------------------


def ensure_dir(path: str | Path) -> Path:
    """Create directory if missing and return resolved path."""
    resolved = Path(path).expanduser().resolve()
    resolved.mkdir(parents=True, exist_ok=True)
    return resolved


def parse_sample_id(sample_id: str) -> dict[str, str]:
    """Parse ``P01_before_response`` style identifiers."""
    parts = str(sample_id).split("_")
    if len(parts) >= 3:
        return {"patient_id": parts[0], "timepoint": parts[1], "response": parts[2]}
    return {"patient_id": sample_id, "timepoint": "unknown", "response": "unknown"}


def parse_timepoint(sample_id: str, *, display: bool = False) -> str:
    """Return before/after (or Pre/Post when ``display=True``)."""
    meta = parse_sample_id(sample_id)
    tp = meta["timepoint"]
    if not display:
        return tp
    return {"before": "Pre", "after": "Post"}.get(tp, tp)


def parse_response(sample_id: str, *, display: bool = False) -> str:
    """Return response/non-response (or title case when ``display=True``)."""
    meta = parse_sample_id(sample_id)
    resp = meta["response"]
    if not display:
        return resp
    return {"response": "Response", "non-response": "Non-response"}.get(resp, resp)


def parse_patient_id(sample_id: str) -> str:
    """Return patient prefix from sample_id."""
    return parse_sample_id(sample_id)["patient_id"]


def get_response_label(sample_id: str) -> str:
    """Return Response / Non-response / Unknown."""
    resp = parse_response(sample_id)
    if resp == "non-response":
        return "Non-response"
    if resp == "response":
        return "Response"
    return "Unknown"


def shannon_entropy(series: pd.Series, *, base: float = 2.0) -> float:
    """Shannon entropy of value counts in a series."""
    counts = series.value_counts()
    if counts.empty:
        return 0.0
    return float(entropy(counts, base=base))


def significance_stars(p_value: float) -> str:
    """Map p-value to significance symbol."""
    if p_value < 0.001:
        return "***"
    if p_value < 0.01:
        return "**"
    if p_value < 0.05:
        return "*"
    return "ns"


def load_json_dict(path: str | Path) -> dict[str, Any]:
    """Load a JSON dictionary from disk."""
    with open(path) as handle:
        return json.load(handle)


def build_sample_df(sample_map: dict[str, str]) -> pd.DataFrame:
    """Build libHD -> patient sample mapping table."""
    return (
        pd.DataFrame(sample_map, index=["sample_id"])
        .T.reset_index()
        .rename(columns={"index": "sample"})
        .set_index("sample_id")
    )


def annotate_expansion_metadata(df: pd.DataFrame) -> pd.DataFrame:
    """Add patient_id, timepoint, response columns from sample_id."""
    out = df.copy()
    parsed = out["sample_id"].map(parse_sample_id).apply(pd.Series)
    out["patient_id"] = parsed["patient_id"]
    out["timepoint"] = parsed["timepoint"]
    out["response"] = parsed["response"]
    return out


def attach_niche_labels(
    expand_df: pd.DataFrame,
    cluster_df: pd.DataFrame,
    *,
    clone_col: str = "clone",
) -> pd.DataFrame:
    """Map spatial niche labels onto expansion table."""
    out = expand_df.copy()
    out["clone_id"] = out["sample_id"].astype(str) + "," + out[clone_col].astype(str)
    niche_map = cluster_df["niche"] if "niche" in cluster_df.columns else cluster_df.iloc[:, 0]
    out["niche"] = out["clone_id"].map(niche_map)
    return out


# ---------------------------------------------------------------------------
# I/O
# ---------------------------------------------------------------------------


def load_merged_tbcr(data_dir: str | Path, receptor: Receptor) -> pd.DataFrame:
    """Load merged BCR/TCR table."""
    path = Path(data_dir) / f"pd1_merged.{receptor}.tsv"
    return pd.read_csv(path, sep="\t", index_col=0)


def load_expansion_table(data_dir: str | Path, receptor: Receptor) -> pd.DataFrame:
    """Load precomputed expansion table."""
    path = Path(data_dir) / f"pd1_merged.{receptor}.expansion.tsv"
    return pd.read_csv(path, sep="\t", index_col=0)


def load_cluster_labels(data_dir: str | Path, receptor: Receptor, *, redo: bool = True) -> pd.DataFrame:
    """Load clone cluster/niche label table."""
    suffix = ".cluster_label.redo.tsv" if redo else ".cluster_label.tsv"
    path = Path(data_dir) / f"pd1_merged.{receptor}{suffix}"
    return pd.read_csv(path, sep="\t", index_col=0)


def load_spatial_dicts(data_dir: str | Path) -> tuple[dict[str, float], dict[str, float]]:
    """Load diameter and scale-factor dictionaries."""
    base = Path(data_dir)
    diameter = load_json_dict(base / "diameter_dict.json")
    scale = load_json_dict(base / "scale_factor_dict.json")
    return diameter, scale


def load_h5ad(path: str | Path) -> sc.AnnData:
    """Load clustered spatial AnnData."""
    return sc.read_h5ad(path)


# ---------------------------------------------------------------------------
# Spatial aggregation
# ---------------------------------------------------------------------------


def aggregate_um(
    adata: sc.AnnData,
    tbcr_df: pd.DataFrame,
    diameter: float,
    genes_to_include: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Merge T/BCR barcodes with binned spatial coordinates and optional genes."""
    genes_to_include = list(genes_to_include or [])
    adata = adata.copy()
    tbcr_df = tbcr_df.copy()

    adata.obs["x_16um"] = (adata.obs["pxl_col_in_fullres"] // diameter).astype(int)
    adata.obs["y_16um"] = (adata.obs["pxl_row_in_fullres"] // diameter).astype(int)
    tbcr_df["x_16um"] = (tbcr_df["pxl_col_in_fullres_shifted"] // diameter).astype(int)
    tbcr_df["y_16um"] = (tbcr_df["pxl_row_in_fullres_shifted"] // diameter).astype(int)

    gene_df = pd.DataFrame(
        adata[:, genes_to_include].X.toarray(),
        index=adata.obs_names,
        columns=genes_to_include,
    )
    map_df = pd.concat([adata.obs, gene_df], axis=1)
    merge_df = pd.merge(tbcr_df, map_df, on=["x_16um", "y_16um"], how="left")
    merge_df = merge_df.dropna(subset=["cluster_name"])
    if len(merge_df.columns):
        merge_df = merge_df.set_index(merge_df.columns[0])
    return merge_df


def aggregate_tbcr_all_samples(
    mdata: sc.AnnData,
    tbcr_df: pd.DataFrame,
    sample_df: pd.DataFrame,
    diameter_dict: dict[str, float],
    *,
    genes_to_include: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Aggregate T/BCR records across all sample_ids."""
    frames: list[pd.DataFrame] = []
    lib_map = sample_df["sample"].to_dict()
    for sample_id in tbcr_df["sample_id"].unique():
        lib_prefix = lib_map[sample_id].split("-")[0]
        diameter = diameter_dict[lib_prefix] * 2
        sample_data = aggregate_um(
            mdata[mdata.obs["sample_id"] == sample_id].copy(),
            tbcr_df[tbcr_df["sample_id"] == sample_id].copy(),
            diameter,
            genes_to_include=genes_to_include,
        )
        sample_data["sample_id"] = sample_id
        frames.append(sample_data)
    if not frames:
        return pd.DataFrame()
    merged = pd.concat(frames, axis=0)
    if "sample_id" in merged.columns and "clone" in merged.columns:
        merged["clone_id"] = merged["sample_id"].astype(str) + "," + merged["clone"].astype(str)
    merged["timepoint"] = merged["sample_id"].map(lambda s: parse_timepoint(s))
    merged["response"] = merged["sample_id"].map(lambda s: parse_response(s))
    return merged


def prepare_spatial_scatter(
    merge_df: pd.DataFrame,
    sample_prefix: str,
    scale_factor_dict: dict[str, float],
    *,
    hue_col: str = "expand",
    x_col: str = "pxl_col_in_fullres_shifted",
    y_col: str = "pxl_row_in_fullres_shifted",
) -> pd.DataFrame:
    """Prepare scaled x/y/hue table for spatial scatter plotting."""
    sample_name = sample_prefix.split("-")[0]
    scale = scale_factor_dict[sample_name]
    sub = merge_df[merge_df["sample"] == sample_prefix].copy()
    sub["x"] = sub[x_col] * scale
    sub["y"] = sub[y_col] * scale
    sub["hue"] = sub[hue_col]
    return sub[["x", "y", "hue"]]


# ---------------------------------------------------------------------------
# Clone expansion classification
# ---------------------------------------------------------------------------


def _compare_seq_column(df: pd.DataFrame, receptor: Receptor) -> pd.Series:
    """Return sequence key used to match clones across timepoints."""
    if receptor == "bcr":
        return df["nSeqImputedCDR3"]
    return df["Jseq"].fillna("") + df["left_seq"].fillna("")


def build_clone_mapping(
    df_before: pd.DataFrame,
    df_after: pd.DataFrame,
    receptor: Receptor,
) -> pd.DataFrame:
    """Map shared CDR3/compare sequences between pre/post samples."""
    if receptor == "bcr":
        df_before = df_before[df_before["nSeqImputedCDR3"] != "region_not_covered"]
        df_after = df_after[df_after["nSeqImputedCDR3"] != "region_not_covered"]

    df_before = df_before.copy()
    df_after = df_after.copy()
    df_before["_compare_seq"] = _compare_seq_column(df_before, receptor)
    df_after["_compare_seq"] = _compare_seq_column(df_after, receptor)

    shared = set(df_before["_compare_seq"]) & set(df_after["_compare_seq"])
    rows: list[dict[str, Any]] = []
    for seq in shared:
        clone_before = df_before.loc[df_before["_compare_seq"] == seq, "clone"].iloc[0]
        clone_after = df_after.loc[df_after["_compare_seq"] == seq, "clone"].iloc[0]
        rows.append({"seq": seq, "clone_before": clone_before, "clone_after": clone_after})
    return pd.DataFrame(rows)


def cluster_shared_clones(
    clone_mapping: pd.DataFrame,
    sample_before: str,
    sample_after: str,
) -> pd.DataFrame:
    """Cluster shared clones via connected components on sequence graph."""
    if clone_mapping.empty:
        return pd.DataFrame(columns=["sample_id", "clone", "cluster_id"])

    graph = nx.Graph()
    for _, row in clone_mapping.iterrows():
        graph.add_edge(
            f"{sample_before}:{row['clone_before']}",
            f"{sample_after}:{row['clone_after']}",
        )

    cluster_rows: list[dict[str, str]] = []
    for idx, component in enumerate(nx.connected_components(graph)):
        cluster_id = f"cluster_{idx}"
        for node in component:
            sample_id, clone = node.split(":", 1)
            cluster_rows.append({"sample_id": sample_id, "clone": clone, "cluster_id": cluster_id})
    return pd.DataFrame(cluster_rows)


def compute_clone_umi_counts(
    df: pd.DataFrame,
    group_cols: Sequence[str],
    sample_col: str = "sample_id",
) -> pd.DataFrame:
    """Sum UMI counts per clone cluster and sample."""
    grouped = (
        df.groupby(list(group_cols) + ["barcode"])["umi"]
        .nunique()
        .reset_index()
        .groupby(list(group_cols))[["umi"]]
        .sum()
    )
    return grouped.unstack(sample_col)["umi"]


def classify_expansion_fisher(
    count_matrix: pd.DataFrame,
    sample_before: str,
    sample_after: str,
    *,
    pre_fraction: float,
    post_fraction: float,
    alpha: float = 0.05,
) -> pd.DataFrame:
    """Classify unified clones as Pre/Post/Shared using Fisher exact test."""
    records: list[dict[str, Any]] = []
    for cluster_id, row in count_matrix.iterrows():
        before_count = float(row.get(sample_before, 0) or 0)
        after_count = float(row.get(sample_after, 0) or 0)
        total = before_count + after_count
        expected_before = total * pre_fraction
        expected_after = total * post_fraction
        _, p_value = fisher_exact([[before_count, after_count], [expected_before, expected_after]])
        direction = "Pre" if before_count > expected_before else "Post"
        expand = direction if p_value < alpha else "Shared"
        records.append(
            {
                "cluster_id": cluster_id,
                "before_count": before_count,
                "after_count": after_count,
                "fisher_pval": p_value,
                "expand": expand,
            }
        )
    return pd.DataFrame(records).set_index("cluster_id")


def compute_expansion_for_pair(
    merge_df: pd.DataFrame,
    sample_before: str,
    sample_after: str,
    receptor: Receptor,
    *,
    pre_fraction: float,
    post_fraction: float,
    alpha: float = 0.05,
    sample_col: str = "sample_id",
) -> pd.DataFrame:
    """Compute expansion labels for one patient pre/post pair."""
    df_before = merge_df[merge_df[sample_col] == sample_before].copy()
    df_after = merge_df[merge_df[sample_col] == sample_after].copy()
    mapping = build_clone_mapping(df_before, df_after, receptor)

    if mapping.empty:
        pre_only = _singleton_expansion_rows(
            df_before, sample_before, "Pre-Only", sample_col=sample_col
        )
        post_only = _singleton_expansion_rows(
            df_after, sample_after, "Post-Only", sample_col=sample_col
        )
        return pd.concat([pre_only, post_only], ignore_index=True)

    shared_before = mapping["clone_before"].unique()
    shared_after = mapping["clone_after"].unique()
    cluster_df = cluster_shared_clones(mapping, sample_before, sample_after)

    merged = pd.concat(
        [
            df_before[df_before["clone"].isin(shared_before)].assign(**{sample_col: sample_before}),
            df_after[df_after["clone"].isin(shared_after)].assign(**{sample_col: sample_after}),
        ],
        ignore_index=True,
    )
    clone_map_before = cluster_df[cluster_df["sample_id"] == sample_before].set_index("clone")["cluster_id"]
    clone_map_after = cluster_df[cluster_df["sample_id"] == sample_after].set_index("clone")["cluster_id"]
    merged["unified_clone"] = merged["clone"].map(
        lambda c: clone_map_before.get(c, clone_map_after.get(c, c))
    )

    count_matrix = compute_clone_umi_counts(merged, ["unified_clone"], sample_col=sample_col)
    fisher_df = classify_expansion_fisher(
        count_matrix,
        sample_before,
        sample_after,
        pre_fraction=pre_fraction,
        post_fraction=post_fraction,
        alpha=alpha,
    )

    shared_rows = cluster_df.copy()
    shared_rows["expand"] = shared_rows["cluster_id"].map(fisher_df["expand"])
    shared_rows["before_count"] = shared_rows["cluster_id"].map(fisher_df["before_count"])
    shared_rows["after_count"] = shared_rows["cluster_id"].map(fisher_df["after_count"])

    pre_only = _singleton_expansion_rows(
        df_before[~df_before["clone"].isin(shared_before)],
        sample_before,
        "Pre-Only",
        sample_col=sample_col,
    )
    post_only = _singleton_expansion_rows(
        df_after[~df_after["clone"].isin(shared_after)],
        sample_after,
        "Post-Only",
        sample_col=sample_col,
    )
    return pd.concat([shared_rows, pre_only, post_only], ignore_index=True)


def _singleton_expansion_rows(
    df: pd.DataFrame,
    sample_id: str,
    label: str,
    *,
    sample_col: str,
) -> pd.DataFrame:
    """Build Pre-Only / Post-Only expansion rows."""
    if df.empty:
        return pd.DataFrame(
            columns=["expand", "sample_id", "clone", "cluster_id", "before_count", "after_count"]
        )
    counts = (
        df.groupby(["clone", "barcode"])["umi"]
        .nunique()
        .reset_index()
        .groupby("clone")["umi"]
        .sum()
    )
    clones = df["clone"].unique()
    umi_values = counts.reindex(clones, fill_value=0).tolist()
    if label == "Pre-Only":
        before, after = umi_values, [0] * len(clones)
    else:
        before, after = [0] * len(clones), umi_values
    return pd.DataFrame(
        {
            "expand": [label] * len(clones),
            "sample_id": sample_id,
            "clone": clones,
            "cluster_id": clones,
            "before_count": before,
            "after_count": after,
        }
    )


def compute_expansion_all_pairs(
    merge_df: pd.DataFrame,
    before_samples: Sequence[str],
    after_samples: Sequence[str],
    receptor: Receptor,
    *,
    pre_fraction: float | None = None,
    post_fraction: float | None = None,
    alpha: float = 0.05,
    sample_col: str = "sample_id",
) -> pd.DataFrame:
    """Run expansion classification for aligned pre/post sample lists."""
    if pre_fraction is None or post_fraction is None:
        if receptor == "bcr":
            pre_fraction, post_fraction = 0.39, 0.60
        else:
            pre_fraction, post_fraction = 0.41, 0.58

    frames: list[pd.DataFrame] = []
    for sample_before, sample_after in zip(before_samples, after_samples):
        frames.append(
            compute_expansion_for_pair(
                merge_df,
                sample_before,
                sample_after,
                receptor,
                pre_fraction=pre_fraction,
                post_fraction=post_fraction,
                alpha=alpha,
                sample_col=sample_col,
            )
        )
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def summarize_expansion_by_response(expand_df: pd.DataFrame) -> pd.DataFrame:
    """Fraction of clones per response group and expansion category."""
    df = annotate_expansion_metadata(expand_df)
    counts = df.groupby(["response", "expand"]).size().unstack(fill_value=0)
    return counts.div(counts.sum(axis=1), axis=0).reindex(columns=EXPAND_ORDER)


def pivot_expansion_heatmap(
    expand_df: pd.DataFrame,
    *,
    value: Literal["cell_count", "clone_count"] = "clone_count",
) -> pd.DataFrame:
    """Pivot expansion counts for patient x timepoint heatmaps."""
    df = annotate_expansion_metadata(expand_df)
    for col, order in [
        ("response", RESPONSE_ORDER),
        ("timepoint", TIMEPOINT_ORDER),
        ("expand", EXPAND_ORDER),
    ]:
        df[col] = pd.Categorical(df[col], categories=order, ordered=True)

    if value == "cell_count":
        grouped = (
            df.groupby(["expand", "patient_id", "response", "timepoint"])[["before_count", "after_count"]]
            .sum()
            .sum(axis=1)
            .reset_index(name="count")
        )
    else:
        grouped = (
            df.groupby(["expand", "patient_id", "response", "timepoint"])
            .size()
            .reset_index(name="count")
        )

    pivot = grouped.pivot_table(
        index="expand",
        columns=["response", "timepoint", "patient_id"],
        values="count",
        fill_value=0,
    )
    pivot = pivot.sort_index(axis=1, level=[0, 1, 2]).reindex(EXPAND_ORDER)
    return pivot.loc[:, pivot.sum(axis=0) > 0]


# ---------------------------------------------------------------------------
# Niche x expansion
# ---------------------------------------------------------------------------


def build_expand_detailed_groups(expand_df: pd.DataFrame) -> pd.DataFrame:
    """Collapse Pre/Shared/Post into timepoint-specific lanes."""
    out = annotate_expansion_metadata(expand_df)
    out["expand_grouped"] = out["expand"].replace(
        {"Pre": "Pre/Shared/Post", "Shared": "Pre/Shared/Post", "Post": "Pre/Shared/Post"}
    )
    out["expand_detailed"] = out["expand_grouped"]
    mask = out["expand_grouped"] == "Pre/Shared/Post"
    out.loc[mask & (out["timepoint"] == "before"), "expand_detailed"] = "Pre/Shared/Post-Before"
    out.loc[mask & (out["timepoint"] == "after"), "expand_detailed"] = "Pre/Shared/Post-After"
    return out


def compute_niche_distribution(
    expand_df: pd.DataFrame,
    *,
    normalize: bool = True,
    expand_order: Sequence[str] = EXPAND_DETAILED_ORDER,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Count clones per expand_detailed x niche; return raw and fraction tables."""
    df = build_expand_detailed_groups(expand_df)
    raw = (
        df.groupby(["expand_detailed", "niche"])
        .size()
        .unstack(fill_value=0)
        .reindex(expand_order)
    )
    if normalize and raw.shape[0]:
        frac = raw.div(raw.sum(axis=1), axis=0)
    else:
        frac = raw.copy()
    return raw, frac


def chi2_niche_lane_tests(
    raw_distribution: pd.DataFrame,
    lane_pairs: Sequence[tuple[str, str]],
) -> pd.DataFrame:
    """Chi-square tests comparing two expansion lanes per niche."""
    records: list[dict[str, Any]] = []
    for lane1, lane2 in lane_pairs:
        for niche in raw_distribution.columns:
            obs = [
                raw_distribution.loc[lane1, niche],
                raw_distribution.loc[lane2, niche],
            ]
            rest1 = raw_distribution.loc[lane1].sum() - obs[0]
            rest2 = raw_distribution.loc[lane2].sum() - obs[1]
            try:
                _, p_value, _, _ = chi2_contingency([[obs[0], rest1], [obs[1], rest2]])
            except ValueError:
                p_value = 1.0
            records.append(
                {
                    "lane1": lane1,
                    "lane2": lane2,
                    "niche": niche,
                    "p_value": p_value,
                    "stars": significance_stars(p_value),
                }
            )
    return pd.DataFrame(records)


# ---------------------------------------------------------------------------
# Niche transitions
# ---------------------------------------------------------------------------


def build_niche_transition_matrix(
    expand_df: pd.DataFrame,
    *,
    id_col: str = "cluster_id",
) -> pd.DataFrame:
    """Build before/after niche transition table keyed by patient clone."""
    if "niche" not in expand_df.columns:
        raise ValueError("expand_df must include a 'niche' column")
    df = annotate_expansion_metadata(expand_df)
    before = pd.DataFrame()
    after = pd.DataFrame()
    for patient, cluster_id, timepoint, niche in zip(
        df["patient_id"],
        df[id_col],
        df["timepoint"],
        df["niche"],
    ):
        key = f"{patient},{cluster_id}"
        if timepoint == "before":
            before = pd.concat([before, pd.DataFrame({"before": [niche]}, index=[key])])
        else:
            after = pd.concat([after, pd.DataFrame({"after": [niche]}, index=[key])])
    merged = pd.merge(before, after, left_index=True, right_index=True, how="outer")
    return merged.dropna(subset=["before", "after"])


def summarize_niche_counts_by_timepoint(
    expand_df: pd.DataFrame,
    *,
    expand_filter: Sequence[str] | None = None,
    response_filter: str | None = None,
) -> tuple[pd.Series, pd.Series]:
    """Return before/after niche count series for chord/Sankey plots."""
    df = expand_df.copy()
    if expand_filter is not None:
        df = df[df["expand"].isin(expand_filter)]
    if response_filter is not None:
        df = df[df["sample_id"].str.contains(response_filter)]
    df = annotate_expansion_metadata(df)
    before = df[df["timepoint"] == "before"].groupby("niche").size()
    after = df[df["timepoint"] == "after"].groupby("niche").size()
    return before, after


# ---------------------------------------------------------------------------
# Clone hierarchy
# ---------------------------------------------------------------------------


def normalize_cluster_names(series: pd.Series) -> pd.Series:
    """Collapse long cluster names to notebook display labels."""
    def _map(name: str) -> str:
        if "Fibroblast" in name:
            return "Fibroblasts"
        if "Muscularis" in name or "Smooth Muscle" in name:
            return "Muscularis"
        if "Mucosal" in name:
            return "Normal Mucosa"
        if "TLS" in name:
            return "TLS Like Aggregates"
        if "aggregates" in name:
            return "B Cell Aggregates"
        return name

    return series.map(_map)


def compute_clone_niche_proportions(tbcr_data: pd.DataFrame) -> pd.DataFrame:
    """Clone x niche proportion matrix."""
    proportions = (
        tbcr_data.groupby("clone_id")["cluster_name"]
        .value_counts()
        .unstack(fill_value=0)
    )
    return proportions.div(proportions.sum(axis=1), axis=0)


def cluster_clone_proportions(
    proportion_df: pd.DataFrame,
    *,
    max_rows: int = 3000,
    random_state: int = 0,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Hierarchically cluster clone proportion rows; optionally subsample."""
    plot_df = proportion_df
    if proportion_df.shape[0] > max_rows:
        rng = np.random.default_rng(random_state)
        idx = rng.choice(proportion_df.index, size=max_rows, replace=False)
        plot_df = proportion_df.loc[idx]
    linkage_matrix = linkage(plot_df.values, method="average", metric="braycurtis")
    order = leaves_list(linkage_matrix)
    return plot_df.iloc[order], linkage_matrix


def compute_tls_shannon_entropy(
    cluster_label_df: pd.DataFrame,
    *,
    niche: str = "TLS Like Aggregates",
) -> pd.DataFrame:
    """Compute per-clone Shannon entropy within a niche from proportion columns."""
    sub = cluster_label_df[cluster_label_df["niche"] == niche].copy()
    sub["timepoint"] = sub.index.str.split(",").str[0].map(lambda s: parse_timepoint(s))
    sub["response"] = sub.index.str.split(",").str[0].map(lambda s: parse_response(s))
    numeric_cols = sub.select_dtypes(include=[np.number]).columns
    sub["shannon_entropy"] = sub[numeric_cols].apply(lambda row: shannon_entropy(row[row > 0]), axis=1)
    return sub[["timepoint", "response", "shannon_entropy"]].reset_index(drop=True)


def pairwise_group_tests(
    df: pd.DataFrame,
    value_col: str,
    group_cols: Sequence[str] = ("timepoint", "response"),
) -> pd.DataFrame:
    """Pairwise t-tests across timepoint/response groups."""
    groups = df.groupby(list(group_cols))
    labels = [name for name, _ in groups]
    records: list[dict[str, Any]] = []
    for (t1, r1), (t2, r2) in combinations(labels, 2):
        vals1 = df[(df[group_cols[0]] == t1) & (df[group_cols[1]] == r1)][value_col]
        vals2 = df[(df[group_cols[0]] == t2) & (df[group_cols[1]] == r2)][value_col]
        _, p_value = ttest_ind(vals1, vals2, nan_policy="omit")
        records.append(
            {
                "group1": f"{t1}_{r1}",
                "group2": f"{t2}_{r2}",
                "p_value": p_value,
                "stars": significance_stars(p_value),
            }
        )
    return pd.DataFrame(records)


# ---------------------------------------------------------------------------
# Phenotype scoring
# ---------------------------------------------------------------------------


def score_tls_mature_genes(
    mdata: sc.AnnData,
    *,
    cluster_name: str = "TLS like aggregates",
    gene_list: Sequence[str],
    score_name: str = "mature_score",
) -> pd.DataFrame:
    """Score mature TLS gene signature per sample."""
    tls_data = mdata[mdata.obs["cluster_name"] == cluster_name].copy()
    present_genes = [g for g in gene_list if g in tls_data.var_names]
    sc.tl.score_genes(tls_data, present_genes, score_name=score_name)
    mean_score = tls_data.obs.groupby("sample_id")[score_name].mean().to_frame(score_name)
    mean_score["timepoint"] = mean_score.index.map(lambda s: parse_timepoint(s))
    mean_score["response"] = mean_score.index.map(lambda s: parse_response(s))
    return mean_score.reset_index()


def compute_b_phenotype_scores(
    bcr_data: pd.DataFrame,
    *,
    activated_markers: Sequence[str],
    naive_markers: Sequence[str],
    other_markers: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Compute activated/naive B scores and retain marker columns."""
    out = bcr_data.copy()
    out["Ba_score"] = out.loc[:, list(activated_markers)].sum(axis=1)
    out["Bn_score"] = out.loc[:, list(naive_markers)].sum(axis=1)
    if other_markers:
        for gene in other_markers:
            if gene in out.columns:
                out[gene] = out[gene]
    return out


def compute_t_phenotype_scores(
    tcr_data: pd.DataFrame,
    *,
    tpex_markers: Sequence[str],
    tex_markers: Sequence[str],
    other_markers: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Compute Tpex/Tex scores from marker sums."""
    out = tcr_data.copy()
    out["Tpex_score"] = out.loc[:, list(tpex_markers)].sum(axis=1)
    out["Tex_score"] = out.loc[:, list(tex_markers)].sum(axis=1)
    if other_markers:
        for gene in other_markers:
            if gene in out.columns:
                out[gene] = out[gene]
    return out


def compute_shannon_entropy_by_niche(
    tbcr_data: pd.DataFrame,
    *,
    niche_col: str = "cluster_name",
    clone_col: str = "clone",
) -> pd.DataFrame:
    """Sample x niche Shannon entropy matrix."""
    frames: list[pd.DataFrame] = []
    for niche in tbcr_data[niche_col].dropna().unique():
        entropy_df = (
            tbcr_data[tbcr_data[niche_col] == niche]
            .groupby("sample_id")[clone_col]
            .apply(shannon_entropy)
            .rename(niche)
        )
        frames.append(entropy_df)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, axis=1).fillna(0)


def fit_lda_response(shannon_df: pd.DataFrame) -> tuple[LinearDiscriminantAnalysis, pd.DataFrame, pd.Series]:
    """Fit LDA predicting response from niche entropy features."""
    labels = [get_response_label(idx) for idx in shannon_df.index]
    mask = [label in {"Response", "Non-response"} for label in labels]
    x = shannon_df.loc[mask].values
    y = [label for label, keep in zip(labels, mask) if keep]
    lda = LinearDiscriminantAnalysis().fit(x, y)
    coef = pd.Series(lda.coef_[0], index=shannon_df.columns, name="coefficient")
    return lda, pd.DataFrame({"sample_id": shannon_df.index[mask], "response": y}), coef


def run_two_way_anova(
    score_df: pd.DataFrame,
    score_col: str,
) -> pd.DataFrame:
    """Two-way ANOVA for score ~ timepoint * response."""
    model = ols(f"{score_col} ~ C(timepoint) * C(response)", data=score_df).fit()
    return sm.stats.anova_lm(model, typ=2)


def run_tukey_pairwise(score_df: pd.DataFrame, score_col: str, group_col: str = "group") -> Any:
    """Tukey HSD pairwise comparisons."""
    return pairwise_tukeyhsd(score_df[score_col], score_df[group_col])


def prepare_barplot_score_table(
    data: pd.DataFrame,
    score_col: str,
    *,
    sample_col: str = "sample_id",
) -> pd.DataFrame:
    """Attach display timepoint/response labels for phenotype barplots."""
    out = data[[score_col, sample_col]].copy()
    out["timepoint"] = out[sample_col].map(lambda s: parse_timepoint(s, display=True))
    out["response"] = out[sample_col].map(lambda s: parse_response(s, display=True))
    out["group"] = out["timepoint"] + "_" + out["response"]
    return out


def compare_mature_score_groups(
    mean_score: pd.DataFrame,
    score_col: str = "mature_score",
) -> pd.DataFrame:
    """Mann-Whitney tests between response groups within each timepoint."""
    grouped = mean_score.groupby(["timepoint", "response"])[score_col]
    records: list[dict[str, Any]] = []
    for (t1, r1), (t2, r2) in combinations(sorted(grouped.groups.keys()), 2):
        if t1 != t2:
            continue
        _, p_value = mannwhitneyu(
            grouped.get_group((t1, r1)),
            grouped.get_group((t2, r2)),
            alternative="less",
            nan_policy="omit",
        )
        records.append({"timepoint": t1, "group1": r1, "group2": r2, "p_value": p_value})
    return pd.DataFrame(records)

