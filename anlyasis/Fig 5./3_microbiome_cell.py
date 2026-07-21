"""Core analysis helpers for microbiome–cell niche Figure 5 workflows.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
import scanpy as sc
from scipy.stats import chi2_contingency, kruskal, mannwhitneyu, ttest_ind
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from statsmodels.formula.api import ols
from statsmodels.stats.anova import anova_lm


NICHE_COLLAPSE_MAP = {
    "Pro-inflammatory Fibroblasts": "Fibrogenic Malignant",
    "Immune Infiltrated Fibroblasts": "Fibrogenic Malignant",
    "Smooth Muscle": "Muscularis",
    "Immune Infiltrated Smooth Muscle": "Muscularis",
}

NICHE_STACK_PALETTE = {
    "Keratinization Malignant": "#6baed6",
    "Muscularis": "#3182bd",
    "Mucosal Epithelial": "#756bb1",
    "B cell aggregates": "#9ecae1",
    "TLS like aggregates": "#4292c6",
    "SPP1 Macrophages": "#08519c",
    "Stressed Malignant": "#2171b5",
    "IL1B Macrophages": "#08306b",
    "Fibrogenic Malignant": "#6baed6",
    "Microbial Response Malignant": "#2171b5",
}


@dataclass
class AnovaResult:
    """Two-way ANOVA on sample-level total microbiome counts."""

    table: pd.DataFrame
    p_timepoint: float | None
    p_response: float | None
    p_interaction: float | None


@dataclass
class Chi2GenusResult:
    """Chi-square enrichment of genera across two regions."""

    results: pd.DataFrame
    region1: str
    region2: str


@dataclass
class NicheDistributionResult:
    """Normalized niche-by-group matrix with chi-square p-values."""

    matrix: pd.DataFrame
    pvalues: pd.DataFrame


@dataclass
class MicrobeNicheEnrichment:
    """Per-niche fold change and significance for one microbe."""

    results: pd.DataFrame
    microbiome: str


def ensure_dir(path: str | Path) -> Path:
    """Create a directory when missing."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def dense_matrix(x: Any) -> np.ndarray:
    """Convert AnnData X to a dense numpy array."""
    if hasattr(x, "toarray"):
        return np.asarray(x.toarray())
    return np.asarray(x)


def parse_sample_metadata(obs: pd.DataFrame, *, sample_col: str = "sample_id") -> pd.DataFrame:
    """Add patient, timepoint, and response columns from sample_id."""
    out = obs.copy()
    parts = out[sample_col].astype(str).str.split("_", expand=True)
    out["patient"] = parts[0]
    out["timepoint"] = parts[1]
    out["response"] = parts[2]
    return out


def collapse_niche_names(series: pd.Series) -> pd.Series:
    """Merge related CellCharter niches for microbiome summaries."""
    return series.map(lambda name: NICHE_COLLAPSE_MAP.get(name, name))


def load_merged_adata(path: str | Path) -> sc.AnnData:
    """Load clustered VisiumHD AnnData."""
    return sc.read_h5ad(path)


def load_micro_data(path: str | Path) -> sc.AnnData:
    """Load pre-built microbiome AnnData aligned to cells."""
    return sc.read_h5ad(path)


def build_micro_adata_from_tsv(
    micro_tsv: str | Path,
    merged_h5: str | Path,
    *,
    output_h5ad: str | Path | None = None,
) -> sc.AnnData:
    """Pivot raw microbiome counts and align them to merged cell barcodes."""
    micro_df = pd.read_csv(micro_tsv, sep="\t", index_col=0)
    mdata = sc.read_h5ad(merged_h5)

    agg_df = micro_df.groupby(["sample", "barcode_16um", "micro"]).size().reset_index(name="count")
    pivot_df = agg_df.pivot_table(
        index=["sample", "barcode_16um"], columns="micro", values="count", fill_value=0
    )
    pivot_df.index = pivot_df.index.map(lambda idx: f"{idx[0]}_{idx[1]}")
    pivot_df.index.name = "barcode"

    micro_adata = sc.AnnData(
        X=pivot_df.values,
        obs=pd.DataFrame(index=pivot_df.index),
        var=pd.DataFrame(index=pivot_df.columns),
    )

    mdata_obs_names = mdata.obs["sample"].astype(str) + "_" + mdata.obs_names.map(
        lambda x: x.split("-")[0] + "-" + x.split("-")[1]
    )
    intersect_names = np.intersect1d(micro_adata.obs_names.tolist(), mdata_obs_names.tolist())
    micro_data = micro_adata[intersect_names].copy()
    mdata.obs_names = mdata_obs_names
    aligned = mdata[micro_data.obs_names]

    micro_data.obs["pxl_col_in_fullres"] = aligned.obs["pxl_col_in_fullres"].values
    micro_data.obs["pxl_row_in_fullres"] = aligned.obs["pxl_row_in_fullres"].values
    micro_data.obs["cluster_name"] = aligned.obs["cluster_name"].values
    micro_data.obs["sample_id"] = aligned.obs["sample_id"].values

    if output_h5ad is not None:
        micro_data.write_h5ad(output_h5ad)
    return micro_data


def prepare_micro_data(micro_data: sc.AnnData) -> sc.AnnData:
    """Add metadata, total counts, tumor region, and filter lowly detected microbes."""
    out = micro_data.copy()
    out.obs = parse_sample_metadata(out.obs)
    out.obs["total_count"] = dense_matrix(out.X.sum(axis=1)).ravel()
    out.obs["tumor_region"] = (
        out.obs["cluster_name"].str.contains("Malignant")
        | out.obs["cluster_name"].str.contains("Macrophages")
    ).map({True: "Tumor", False: "Non-Tumor"})
    sc.pp.filter_genes(out, min_cells=100)
    return out


def get_top_microbes(micro_data: sc.AnnData, *, n_top: int = 200) -> list[str]:
    """Return the most abundant microbes by total counts."""
    sc.pp.calculate_qc_metrics(micro_data, inplace=True)
    return micro_data.var.total_counts.sort_values(ascending=False).head(n_top).index.tolist()


def build_avail_micro_df(micro_data: sc.AnnData, *, n_top: int = 200) -> pd.DataFrame:
    """Cell-level table of top microbes plus metadata."""
    avail = get_top_microbes(micro_data, n_top=n_top)
    subset = micro_data[:, avail].copy()
    expr = pd.DataFrame(dense_matrix(subset.X), index=subset.obs_names, columns=subset.var_names)
    meta = subset.obs[["sample_id", "cluster_name", "tumor_region", "timepoint", "response", "patient"]]
    out = pd.concat([expr, meta], axis=1)
    out["sum"] = out[avail].sum(axis=1)
    return out


def compute_sample_total_counts(micro_data: sc.AnnData) -> pd.Series:
    """Sum microbial counts per sample_id."""
    return micro_data.obs.groupby("sample_id")["total_count"].sum().sort_index()


def two_way_anova_total_microbiome(sample_counts: pd.Series) -> AnovaResult:
    """Two-way ANOVA of total microbiome counts by timepoint and response."""
    plot_df = sample_counts.reset_index(name="total_count")
    plot_df = parse_sample_metadata(plot_df.rename(columns={"sample_id": "sample_id"}))
    model = ols(
        "total_count ~ C(timepoint) + C(response) + C(timepoint):C(response)", data=plot_df
    ).fit()
    anova = anova_lm(model, typ=2)
    return AnovaResult(
        table=plot_df,
        p_timepoint=_safe_anova_p(anova, "C(timepoint)"),
        p_response=_safe_anova_p(anova, "C(response)"),
        p_interaction=_safe_anova_p(anova, "C(timepoint):C(response)"),
    )


def _safe_anova_p(anova: pd.DataFrame, term: str) -> float | None:
    if term in anova.index:
        return float(anova.loc[term, "PR(>F)"])
    return None


def aggregate_tumor_region_counts(avail_df: pd.DataFrame, genus_cols: Iterable[str]) -> pd.DataFrame:
    """Sum genus counts per tumor region and patient."""
    grouped = (
        avail_df.drop(columns=["sample_id"])
        .groupby(["tumor_region", "patient"])[list(genus_cols)]
        .sum()
        .reset_index()
        .drop(columns=["patient"])
    )
    grouped["sum"] = grouped.drop(columns=["tumor_region"]).sum(axis=1)
    return grouped


def aggregate_condition_sum_df(avail_df: pd.DataFrame, genus_cols: Iterable[str]) -> pd.DataFrame:
    """Sum genus counts per sample_id and tumor region."""
    out = (
        avail_df.drop(columns=["patient"])
        .groupby(["sample_id", "tumor_region"])[list(genus_cols)]
        .sum()
        .reset_index()
    )
    out = parse_sample_metadata(out)
    out["sum"] = out.drop(columns=["sample_id", "tumor_region", "response", "timepoint"]).sum(axis=1)
    return out


def compare_tumor_regions(avail_tumor_sum_df: pd.DataFrame) -> tuple[float, float]:
    """One-sided t-test of total microbiome sum in Tumor vs Non-Tumor."""
    tumor = avail_tumor_sum_df.loc[avail_tumor_sum_df["tumor_region"] == "Tumor", "sum"]
    non_tumor = avail_tumor_sum_df.loc[avail_tumor_sum_df["tumor_region"] == "Non-Tumor", "sum"]
    stat = ttest_ind(tumor, non_tumor, nan_policy="omit", alternative="greater")
    return float(stat.statistic), float(stat.pvalue)


def chi2_genus_l2fc(avail_tumor_sum_df: pd.DataFrame) -> Chi2GenusResult:
    """Chi-square test and L2FC for each genus across tumor regions."""
    genus_cols = [c for c in avail_tumor_sum_df.columns if c not in ("tumor_region", "sum")]
    regions = avail_tumor_sum_df["tumor_region"].unique()
    region1, region2 = regions[0], regions[1]
    region1_total = avail_tumor_sum_df.loc[avail_tumor_sum_df["tumor_region"] == region1, genus_cols].sum().sum()
    region2_total = avail_tumor_sum_df.loc[avail_tumor_sum_df["tumor_region"] == region2, genus_cols].sum().sum()

    rows: list[dict[str, Any]] = []
    for genus in genus_cols:
        g1 = avail_tumor_sum_df.loc[avail_tumor_sum_df["tumor_region"] == region1, genus].sum()
        g2 = avail_tumor_sum_df.loc[avail_tumor_sum_df["tumor_region"] == region2, genus].sum()
        contingency = [[g1, region1_total - g1], [g2, region2_total - g2]]
        chi2_stat, p_value, dof, _ = chi2_contingency(contingency)
        l2fc = np.log2((g2 / g1) / (region2_total / region1_total)) if g1 and g2 else np.nan
        rows.append({"genus": genus, "chi2_stat": chi2_stat, "p_value": p_value, "dof": dof, "l2fc": l2fc})
    return Chi2GenusResult(results=pd.DataFrame(rows), region1=region1, region2=region2)


def clr_transform_by_patient(avail_df: pd.DataFrame, genus_cols: Iterable[str]) -> pd.DataFrame:
    """Centered log-ratio transform within each patient."""
    frames: list[pd.DataFrame] = []
    for patient in avail_df["patient"].unique():
        patient_slice = avail_df[avail_df["patient"] == patient].copy()
        matrix = patient_slice[list(genus_cols)].values + 1e-6
        log_matrix = np.log(matrix)
        clr = log_matrix - log_matrix.mean(axis=1, keepdims=True)
        clr_df = pd.DataFrame(clr, index=patient_slice.index, columns=list(genus_cols))
        frames.append(pd.concat([clr_df, patient_slice[["tumor_region", "sample_id", "patient"]]], axis=1))
    return pd.concat(frames)


def kruskal_mannwhitney_lda(
    avail_tumor_sum_df: pd.DataFrame,
    *,
    top_n: int = 100,
) -> pd.DataFrame:
    """Kruskal-Wallis screen followed by Mann-Whitney and LDA effect sizes."""
    genus_cols = [c for c in avail_tumor_sum_df.columns if c != "tumor_region"]
    tumor_groups = avail_tumor_sum_df["tumor_region"].unique()
    if len(tumor_groups) != 2:
        raise ValueError("LDA effect sizes require exactly two tumor regions.")

    kruskal_pvals: dict[str, float] = {}
    for genus in genus_cols:
        groups = [g[genus].values for _, g in avail_tumor_sum_df.groupby("tumor_region")]
        if all(len(x) > 0 for x in groups):
            kruskal_pvals[genus] = float(kruskal(*groups).pvalue)

    top_genus = (
        pd.DataFrame(list(kruskal_pvals.items()), columns=["genus", "pval"])
        .sort_values("pval")
        .head(top_n)["genus"]
        .tolist()
    )

    region1, region2 = tumor_groups
    wilcoxon_rows: list[dict[str, float | str]] = []
    for genus in top_genus:
        vals1 = avail_tumor_sum_df.loc[avail_tumor_sum_df["tumor_region"] == region1, genus].values
        vals2 = avail_tumor_sum_df.loc[avail_tumor_sum_df["tumor_region"] == region2, genus].values
        if len(vals1) and len(vals2):
            _, pval = mannwhitneyu(vals1, vals2, alternative="two-sided")
            wilcoxon_rows.append({"genus": genus, "wilcoxon_pval": float(pval)})

    wilcoxon_df = pd.DataFrame(wilcoxon_rows).sort_values("wilcoxon_pval").head(top_n)
    genus_data = avail_tumor_sum_df[genus_cols + ["tumor_region"]].dropna()
    x = genus_data[genus_cols].values
    y = genus_data["tumor_region"].map({"Tumor": 1, "Non-Tumor": -1}).values
    lda = LinearDiscriminantAnalysis(n_components=1)
    lda.fit(x, y)
    effect_df = pd.DataFrame(
        {"genus": genus_cols, "lda_effect_size": lda.coef_[0]},
    )
    return wilcoxon_df.merge(effect_df, on="genus", how="left")


def cluster_total_count_stats(micro_data: sc.AnnData) -> pd.DataFrame:
    """Mean and std of total microbial counts per sample and cluster."""
    return (
        micro_data.obs.groupby(["sample_id", "cluster_name"])["total_count"]
        .agg(["mean", "std"])
        .reset_index()
    )


def cluster_order_from_clustermap(micro_data: sc.AnnData) -> tuple[list[str], list[str]]:
    """Hierarchically order samples and clusters for dot plots."""
    import seaborn as sns

    pivot = (
        micro_data.obs.groupby(["sample_id", "cluster_name"])["total_count"]
        .mean()
        .unstack()
        .fillna(0)
    )
    cluster_map = sns.clustermap(pivot, metric="euclidean", method="ward", standard_scale=1)
    sample_order = pivot.index[cluster_map.dendrogram_row.reordered_ind].tolist()
    cluster_order = pivot.columns[cluster_map.dendrogram_col.reordered_ind].tolist()
    return sample_order, cluster_order


def genus_proportion_by_cluster(
    micro_data: sc.AnnData,
    genus: str,
    *,
    sort_cluster: str | None = None,
) -> pd.DataFrame:
    """Relative genus abundance per sample and cluster."""
    if genus not in micro_data.var_names:
        raise KeyError(f"Genus {genus} not found in micro_data.")
    micro_df = pd.DataFrame(
        {
            "count": dense_matrix(micro_data[:, genus].X).ravel(),
            "cluster": micro_data.obs.cluster_name.values,
            "sample": micro_data.obs.sample_id.values,
        }
    ).groupby(["sample", "cluster"])["count"].sum().unstack()
    total_df = pd.DataFrame(
        {
            "count": dense_matrix(micro_data.X.sum(axis=1)).ravel(),
            "cluster": micro_data.obs.cluster_name.values,
            "sample": micro_data.obs.sample_id.values,
        }
    ).groupby(["sample", "cluster"])["count"].sum().unstack()
    prop = (micro_df / total_df).fillna(micro_df.sum() / total_df.sum())
    if sort_cluster and sort_cluster in prop.columns:
        prop = prop.sort_values(sort_cluster)
    return prop


def spatial_positive_mask(micro_data: sc.AnnData, genus: str, sample_id: str) -> pd.DataFrame:
    """Obs rows with positive genus counts for one sample."""
    counts = dense_matrix(micro_data[:, genus].X).ravel()
    mask = (counts > 0) & (micro_data.obs["sample_id"].values == sample_id)
    cols = ["pxl_col_in_fullres", "pxl_row_in_fullres", "sample_id"]
    return micro_data.obs.loc[mask, cols].assign(genus=genus)


def fit_lda_response_before(micro_data: sc.AnnData) -> tuple[LinearDiscriminantAnalysis, np.ndarray, pd.DataFrame]:
    """Fit LDA on before-treatment cells comparing response groups."""
    before = micro_data[micro_data.obs["timepoint"] == "before"].copy()
    x = dense_matrix(before.X)
    labels = before.obs["response"].values
    lda = LinearDiscriminantAnalysis(n_components=1)
    lda.fit(x, labels)
    projections = lda.transform(x).ravel()
    proj_df = pd.DataFrame({"LDA1": projections, "response": labels})
    return lda, lda.coef_[0], proj_df


def lda_projection_ttest(proj_df: pd.DataFrame) -> tuple[float, float]:
    """Welch t-test between LDA projections of two response groups."""
    groups = proj_df["response"].unique()
    if len(groups) != 2:
        return float("nan"), float("nan")
    vals0 = proj_df.loc[proj_df["response"] == groups[0], "LDA1"]
    vals1 = proj_df.loc[proj_df["response"] == groups[1], "LDA1"]
    stat = ttest_ind(vals0, vals1, equal_var=False)
    return float(stat.statistic), float(stat.pvalue)


def rank_genes_by_response(
    micro_data: sc.AnnData,
    *,
    timepoint: str,
    method: str = "t-test",
) -> sc.AnnData:
    """Run scanpy rank_genes_groups for one timepoint."""
    subset = micro_data[micro_data.obs["timepoint"] == timepoint].copy()
    sc.tl.rank_genes_groups(subset, "response", method=method)
    return subset


def rank_genes_groups_to_df(adata: sc.AnnData, group: str) -> pd.DataFrame:
    """Extract one comparison group from rank_genes_groups."""
    return sc.get.rank_genes_groups_df(adata, group=group)


def run_niche_de_micro(
    micro_data: sc.AnnData,
    *,
    timepoint: str,
    method: str = "wilcoxon",
    top_n_each: int = 10,
) -> pd.DataFrame:
    """Wilcoxon DE of response within each niche; return shared top microbes."""
    interest: list[str] = []
    for niche in micro_data.obs["cluster_name"].unique():
        niche_data = micro_data[
            (micro_data.obs["cluster_name"] == niche) & (micro_data.obs["timepoint"] == timepoint)
        ].copy()
        if niche_data.obs["response"].nunique() < 2:
            continue
        sc.tl.rank_genes_groups(niche_data, "response", method=method)
        score_df = sc.get.rank_genes_groups_df(niche_data, group="response")
        top_up = score_df.sort_values("scores", ascending=False).head(top_n_each)
        top_down = score_df.sort_values("scores", ascending=True).head(top_n_each)
        interest.extend(pd.concat([top_up, top_down])["names"].tolist())

    interest_genes = pd.unique(interest)
    rows: list[pd.DataFrame] = []
    for niche in micro_data.obs["cluster_name"].unique():
        niche_data = micro_data[
            (micro_data.obs["cluster_name"] == niche) & (micro_data.obs["timepoint"] == timepoint)
        ].copy()
        if niche_data.obs["response"].nunique() < 2:
            continue
        sc.tl.rank_genes_groups(niche_data, "response", method=method)
        score_df = sc.get.rank_genes_groups_df(niche_data, group="response")
        df = score_df[score_df["names"].isin(interest_genes)].copy()
        df["niche"] = niche
        rows.append(df)
    if not rows:
        return pd.DataFrame()
    return pd.concat(rows, ignore_index=True)


def build_niche_sum_matrix(avail_micro_df: pd.DataFrame, *, collapse: bool = True) -> pd.DataFrame:
    """Sample-by-niche matrix of total microbial counts."""
    df = avail_micro_df.copy()
    if collapse:
        df["cluster_name"] = collapse_niche_names(df["cluster_name"])
    matrix = (
        df.drop(columns=["patient"])
        .groupby(["sample_id", "cluster_name"])["sum"]
        .sum()
        .unstack(fill_value=0)
    )
    matrix["response"] = matrix.index.str.split("_").str[2]
    matrix["timepoint"] = matrix.index.str.split("_").str[1]
    return matrix


def chi2_niche_distribution(
    niche_sum_df: pd.DataFrame,
    *,
    group_col: str,
    group_values: tuple[str, str],
    normalize: bool = True,
) -> NicheDistributionResult:
    """Chi-square test of niche counts between two groups."""
    grouped = niche_sum_df.drop(columns=["timepoint", "response"], errors="ignore")
    if group_col == "response":
        matrix = grouped.groupby("response").sum()
    elif group_col == "timepoint":
        matrix = grouped.groupby("timepoint").sum()
    else:
        raise ValueError(f"Unsupported group_col: {group_col}")

    row_a, row_b = group_values
    pval_df = pd.DataFrame(index=[row_a, row_b], columns=matrix.columns, dtype=float)
    for niche in matrix.columns:
        contingency = np.array(
            [
                [matrix.loc[row_a, niche], matrix.loc[row_a].sum() - matrix.loc[row_a, niche]],
                [matrix.loc[row_b, niche], matrix.loc[row_b].sum() - matrix.loc[row_b, niche]],
            ]
        )
        _, p, _, _ = chi2_contingency(contingency, lambda_="log-likelihood", correction=True)
        pval_df.loc[row_a, niche] = p
        pval_df.loc[row_b, niche] = p

    if normalize:
        matrix = matrix.div(matrix.sum(axis=1), axis=0)
    melted = pval_df.reset_index(names=group_col).melt(id_vars=group_col, var_name="niche", value_name="p_value")
    return NicheDistributionResult(matrix=matrix, pvalues=melted)


def filter_niche_sum_df(niche_sum_df: pd.DataFrame, **filters: str) -> pd.DataFrame:
    """Subset the niche sum matrix by metadata columns."""
    out = niche_sum_df.copy()
    for col, value in filters.items():
        out = out[out[col] == value]
    return out


def compute_niche_prepost_dot_df(niche_sum_df: pd.DataFrame) -> pd.DataFrame:
    """Log2 fold change and chi-square p-value per niche (after vs before)."""
    grouped = niche_sum_df.drop(columns=["response"])
    matrix = grouped.groupby("timepoint").sum()
    after = matrix.loc["after"]
    before = matrix.loc["before"]
    pseudo = 1e-3
    rows: list[dict[str, Any]] = []
    for niche in after.index:
        niche_after = float(after[niche])
        niche_before = float(before[niche])
        rest_after = float(after.sum() - niche_after)
        rest_before = float(before.sum() - niche_before)
        contingency = np.array([[niche_after, rest_after], [niche_before, rest_before]])
        try:
            _, p, _, _ = chi2_contingency(contingency)
        except ValueError:
            p = 1.0
        rows.append(
            {
                "niche": niche,
                "count_after": niche_after,
                "count_before": niche_before,
                "log2_fc": np.log2((niche_after + pseudo) / (niche_before + pseudo)),
                "chi2_pval": p,
            }
        )
    out = pd.DataFrame(rows).sort_values("log2_fc", ascending=False)
    return out


def compute_microbe_niche_enrichment(
    avail_micro_df: pd.DataFrame,
    microbiome: str,
    *,
    collapse: bool = True,
    proportional_fc: bool = True,
) -> MicrobeNicheEnrichment:
    """Chi-square enrichment of one microbe across niches."""
    if microbiome not in avail_micro_df.columns:
        raise KeyError(f"Microbe {microbiome} not found.")

    df = avail_micro_df.copy()
    if collapse:
        df["cluster_name"] = collapse_niche_names(df["cluster_name"])
    grouped = df.groupby("cluster_name")[[microbiome, "sum"]].sum()

    rows: list[dict[str, Any]] = []
    micro_total = grouped[microbiome].sum()
    sum_total = grouped["sum"].sum()
    for niche in grouped.index:
        contingency = np.array(
            [
                [grouped.loc[niche, microbiome], micro_total - grouped.loc[niche, microbiome]],
                [grouped.loc[niche, "sum"], sum_total - grouped.loc[niche, "sum"]],
            ]
        )
        _, p, _, _ = chi2_contingency(contingency)
        if proportional_fc:
            fc = (grouped.loc[niche, microbiome] / micro_total) / (
                grouped.loc[niche, "sum"] / sum_total
            )
        else:
            fc = grouped.loc[niche, microbiome] / micro_total
        rows.append({"niche": niche, "fc": fc, "pval": -np.log10(p + 1e-200)})
    return MicrobeNicheEnrichment(results=pd.DataFrame(rows).set_index("niche"), microbiome=microbiome)


def split_avail_micro_by_condition(avail_micro_df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Split cell table into response/timepoint subsets."""
    return {
        "response_before": avail_micro_df[
            avail_micro_df["sample_id"].str.contains("before")
            & avail_micro_df["sample_id"].str.contains("_response")
        ],
        "response_after": avail_micro_df[
            avail_micro_df["sample_id"].str.contains("after")
            & avail_micro_df["sample_id"].str.contains("_response")
        ],
        "non_response_before": avail_micro_df[
            avail_micro_df["sample_id"].str.contains("before")
            & avail_micro_df["sample_id"].str.contains("non-response")
        ],
        "non_response_after": avail_micro_df[
            avail_micro_df["sample_id"].str.contains("after")
            & avail_micro_df["sample_id"].str.contains("non-response")
        ],
    }


def build_pseudo_bulk(micro_data: sc.AnnData, *, timepoint: str) -> pd.DataFrame:
    """Sample-level summed microbiome counts for one timepoint."""
    subset = micro_data[micro_data.obs["timepoint"] == timepoint].copy()
    x = dense_matrix(subset.X)
    bulk_df = pd.DataFrame(x, index=subset.obs_names, columns=subset.var_names)
    bulk_df["sample_id"] = subset.obs["sample_id"].values
    return bulk_df.groupby("sample_id").sum()


def pseudo_bulk_response_de(bulk_exp: pd.DataFrame) -> pd.DataFrame:
    """CPM-normalized t-test comparing response vs non-response samples."""
    bulk_t = bulk_exp.T
    sample_labels = bulk_t.columns.str.split("_").str[2]
    mask = sample_labels.isin(["response", "non-response"])
    bulk_t = bulk_t.loc[:, mask]
    sample_labels = sample_labels[mask]
    libsize = bulk_t.sum(axis=0)
    norm = np.log1p(bulk_t.div(libsize) * 1e6)
    group1 = norm.loc[:, sample_labels == "response"]
    group2 = norm.loc[:, sample_labels == "non-response"]
    ttest_res = ttest_ind(group1.values, group2.values, axis=1, equal_var=False, nan_policy="omit")
    return pd.DataFrame(
        {
            "feature": norm.index,
            "tstat": ttest_res.statistic,
            "pval": ttest_res.pvalue,
            "mean_response": group1.mean(axis=1).values,
            "mean_non_response": group2.mean(axis=1).values,
            "log2_fc": (group1.mean(axis=1) - group2.mean(axis=1)).values / np.log(2),
        }
    ).sort_values("pval")


def rank_genes_timepoint(micro_data: sc.AnnData, *, response: str, method: str = "t-test") -> sc.AnnData:
    """DE of before vs after within one response stratum."""
    subset = micro_data[micro_data.obs["response"] == response].copy()
    sc.tl.rank_genes_groups(subset, "timepoint", method=method)
    return subset


def select_de_features_from_niche_tables(
    before_df: pd.DataFrame,
    after_df: pd.DataFrame,
    *,
    high_lfc: float = 3.0,
    low_lfc: float = -3.0,
) -> tuple[list[str], list[str]]:
    """Select up/down microbes from niche DE tables for pre/post panels."""
    before_high = after_df.loc[after_df.logfoldchanges > high_lfc, "names"].tolist()
    after_high = after_df.loc[after_df.logfoldchanges < low_lfc, "names"].tolist()
    return before_high, after_high


def build_prepost_count_df(
    micro_data: sc.AnnData,
    genes: list[str],
    *,
    response_data: sc.AnnData | None = None,
    non_response_data: sc.AnnData | None = None,
) -> pd.DataFrame:
    """Mean per-cell expression of selected microbes across four groups."""
    genes = [g for g in genes if g in micro_data.var_names]
    if not genes:
        return pd.DataFrame()

    response_data = response_data or micro_data[micro_data.obs["response"] == "response"].copy()
    non_response_data = non_response_data or micro_data[micro_data.obs["response"] == "non-response"].copy()

    def _mean(subset: sc.AnnData) -> list[float]:
        return dense_matrix(subset[:, genes].X).mean(axis=0).tolist()

    return pd.DataFrame(
        [
            _mean(response_data[response_data.obs["timepoint"] == "before"]),
            _mean(response_data[response_data.obs["timepoint"] == "after"]),
            _mean(non_response_data[non_response_data.obs["timepoint"] == "before"]),
            _mean(non_response_data[non_response_data.obs["timepoint"] == "after"]),
        ],
        columns=genes,
        index=[
            "response_before",
            "response_after",
            "non-response_before",
            "non-response_after",
        ],
    ).T


def filter_genes_by_sample_expression(
    adata: sc.AnnData,
    *,
    min_samples: int = 6,
) -> list[str]:
    """Keep microbes detected in at least ``min_samples`` samples."""
    expr = adata.to_df()
    expr["sample_id"] = adata.obs["sample_id"].values
    sample_gene_expr = expr.groupby("sample_id").sum()
    expr_bool = sample_gene_expr.drop(columns=["sample_id"], errors="ignore") > 0
    counts = expr_bool.sum(axis=0)
    return counts[counts >= min_samples].index.tolist()


def compute_prepost_de_ranked(
    adata: sc.AnnData,
    *,
    min_samples: int = 6,
    group: str = "before",
) -> pd.DataFrame:
    """Ranked before-vs-after DE table with sample-expression filter."""
    keep_genes = filter_genes_by_sample_expression(adata, min_samples=min_samples)
    de_df = sc.get.rank_genes_groups_df(adata, group=group)
    de_df = de_df[de_df["names"].isin(keep_genes)].reset_index(drop=True)
    de_df = de_df.sort_values("logfoldchanges", ascending=False).reset_index(drop=True)
    de_df["plot_rank"] = de_df.index + 1
    return de_df


def malignant_lach_correlation_data(micro_data: sc.AnnData, *, genus: str) -> pd.DataFrame:
    """Per-sample malignant niche count vs total genus expression."""
    if genus not in micro_data.var_names:
        raise KeyError(f"Genus {genus} not found.")
    malignant_counts = (
        micro_data.obs[micro_data.obs["cluster_name"] == "Microbial Response Malignant"]
        .groupby("sample_id")
        .size()
        .rename("malignant_count")
    )
    gene_expr = micro_data[:, genus].to_df()
    gene_expr["sample_id"] = micro_data.obs["sample_id"].values
    gene_sum = gene_expr.groupby("sample_id")[genus].sum().rename("gene_expression_sum")
    sample_meta = micro_data.obs.drop_duplicates("sample_id").set_index("sample_id")
    return pd.concat([malignant_counts, gene_sum, sample_meta["timepoint"]], axis=1).dropna()
