"""Shared analysis helpers for TBCR benchmarking figures.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd
import scanpy as sc
from scipy.stats import linregress, pearsonr, ttest_ind


BIN_SIZE_FACTORS: dict[str, int] = {
    "barcode_8um": 4,
    "barcode_20um": 10,
    "barcode_40um": 20,
}

IG_SIGNATURE_GENES = [
    "IGHG1",
    "IGHG3",
    "IGHA1",
    "IGHA2",
    "IGHM",
    "IGHD",
    "IGHE",
    "IGKC",
    "IGLC1",
    "IGLC7",
]
TR_SIGNATURE_GENES = ["TRAC", "TRBC1", "TRBC2"]


def ensure_dir(path: str | Path) -> Path:
    """Return the path after creating parent directories if needed."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def dice_coefficient(set_a: set[Any], set_b: set[Any]) -> float:
    """Return the Dice overlap coefficient between two barcode sets."""
    if not set_a and not set_b:
        return 0.0
    intersection = len(set_a & set_b)
    return 2 * intersection / (len(set_a) + len(set_b))


def load_diameter_dict(
    sample_library_map: Mapping[str, str],
    images_dir: str | Path,
) -> dict[str, float]:
    """Return spot diameter (fullres pixels) keyed by library prefix."""
    images_dir = Path(images_dir)
    diameters: dict[str, float] = {}
    for sample_prefix, library_id in sample_library_map.items():
        json_path = images_dir / f"{library_id}.scalefactors_json.json"
        with open(json_path, encoding="utf-8") as handle:
            diameters[sample_prefix] = json.load(handle)["spot_diameter_fullres"]
    return diameters


def load_scale_factors_and_diameters(
    sample_library_map: Mapping[str, str],
    images_dir: str | Path,
) -> tuple[dict[str, float], dict[str, float]]:
    """Return tissue-hires scale factors and spot diameters keyed by library prefix."""
    images_dir = Path(images_dir)
    scale_factors: dict[str, float] = {}
    diameters: dict[str, float] = {}
    for sample_prefix, library_id in sample_library_map.items():
        json_path = images_dir / f"{library_id}.scalefactors_json.json"
        with open(json_path, encoding="utf-8") as handle:
            payload = json.load(handle)
        scale_factors[sample_prefix] = payload["tissue_hires_scalef"]
        diameters[sample_prefix] = payload["spot_diameter_fullres"]
    return scale_factors, diameters


def assign_barcode_bins(
    df: pd.DataFrame,
    diameter: float,
    *,
    row_col: str = "pxl_row_in_fullres",
    col_col: str = "pxl_col_in_fullres",
    bin_sizes: Sequence[tuple[str, int]] | None = None,
) -> pd.DataFrame:
    """Return a copy of ``df`` with spatial bin columns (8/20/40 µm by default)."""
    out = df.copy()
    if bin_sizes is None:
        bin_sizes = list(BIN_SIZE_FACTORS.items())
    row = out[row_col]
    col = out[col_col]
    for bin_col, factor in bin_sizes:
        out[bin_col] = (
            (row // (diameter * factor)).astype(int).astype(str)
            + "_"
            + (col // (diameter * factor)).astype(int).astype(str)
        )
    return out


def assign_barcode_bins_to_obs(
    adata: sc.AnnData,
    diameter: float,
    *,
    row_col: str = "pxl_row_in_fullres",
    col_col: str = "pxl_col_in_fullres",
    bin_col: str = "barcode_40um",
    factor: int = 20,
) -> None:
    """Attach one spatial bin column to ``adata.obs`` in place."""
    row = adata.obs[row_col]
    col = adata.obs[col_col]
    adata.obs[bin_col] = (
        (row // (diameter * factor)).astype(int).astype(str)
        + "_"
        + (col // (diameter * factor)).astype(int).astype(str)
    )


def load_clone_table(
    clone_file: str | Path,
    *,
    in_tissue_only: bool = True,
) -> pd.DataFrame:
    """Return a clone table filtered to in-tissue barcodes when requested."""
    df = pd.read_csv(clone_file, sep="\t", index_col=0)
    if in_tissue_only and "in_tissue" in df.columns:
        df = df[df.in_tissue > 0]
    return df


def load_clone_tables_for_samples(
    samples: Sequence[str],
    spatial_pipeline_dir: str | Path,
    *,
    in_tissue_only: bool = True,
) -> tuple[dict[str, pd.DataFrame], dict[str, pd.DataFrame]]:
    """Return BCR and TCR clone tables keyed by sample prefix."""
    spatial_pipeline_dir = Path(spatial_pipeline_dir)
    bcr_dfs: dict[str, pd.DataFrame] = {}
    tcr_dfs: dict[str, pd.DataFrame] = {}
    for sample in samples:
        sample_dir = spatial_pipeline_dir / sample
        bcr_dfs[sample] = load_clone_table(
            sample_dir / f"{sample}.redo.bcr.clone.tsv",
            in_tissue_only=in_tissue_only,
        )
        tcr_dfs[sample] = load_clone_table(
            sample_dir / f"{sample}.redo.tcr.clone.tsv",
            in_tissue_only=in_tissue_only,
        )
    return bcr_dfs, tcr_dfs


def get_chain_barcode_sets(
    df: pd.DataFrame,
    chain_a: str | Iterable[str],
    chain_b: str | Iterable[str],
    bin_col: str,
) -> tuple[set[str], set[str]]:
    """Return barcode sets for two chain groups at the requested bin resolution."""
    if isinstance(chain_a, str):
        chain_a_values = {chain_a}
    else:
        chain_a_values = set(chain_a)
    if isinstance(chain_b, str):
        chain_b_values = {chain_b}
    else:
        chain_b_values = set(chain_b)
    set_a = set(df[df.topChains.isin(chain_a_values)][bin_col])
    set_b = set(df[df.topChains.isin(chain_b_values)][bin_col])
    return set_a, set_b


def compute_chain_overlap_for_sample(
    bcr_df: pd.DataFrame,
    tcr_df: pd.DataFrame,
    diameter: float,
    *,
    bin_col: str = "barcode_8um",
    factor: int = 4,
) -> dict[str, float]:
    """Return Dice coefficients for IGH+IGKL and TRA+TRB chain pairs."""
    bcr_df = assign_barcode_bins(bcr_df, diameter, bin_sizes=[(bin_col, factor)])
    tcr_df = assign_barcode_bins(tcr_df, diameter, bin_sizes=[(bin_col, factor)])

    igh_set, igkl_set = get_chain_barcode_sets(
        bcr_df, "IGH", ["IGK", "IGL"], bin_col
    )
    tra_set, trb_set = get_chain_barcode_sets(tcr_df, "TRA", "TRB", bin_col)
    return {
        "IGH_IGKL": dice_coefficient(igh_set, igkl_set),
        "TRA_TRB": dice_coefficient(tra_set, trb_set),
    }


def compute_chain_overlap(
    samples: Sequence[str],
    sample_library_map: Mapping[str, str],
    spatial_pipeline_dir: str | Path,
    images_dir: str | Path,
    *,
    bin_col: str = "barcode_8um",
    factor: int = 4,
) -> pd.DataFrame:
    """Return long-form Dice overlap table with columns chain, sample, dice."""
    diameters = load_diameter_dict(sample_library_map, images_dir)
    bcr_dfs, tcr_dfs = load_clone_tables_for_samples(samples, spatial_pipeline_dir)

    overlap_dict: dict[str, dict[str, float]] = {"IGH_IGKL": {}, "TRA_TRB": {}}
    for sample in samples:
        overlap = compute_chain_overlap_for_sample(
            bcr_dfs[sample].dropna(subset=["barcode"]),
            tcr_dfs[sample].dropna(subset=["barcode"]),
            diameters[sample],
            bin_col=bin_col,
            factor=factor,
        )
        overlap_dict["IGH_IGKL"][sample] = overlap["IGH_IGKL"]
        overlap_dict["TRA_TRB"][sample] = overlap["TRA_TRB"]

    overlap_df = pd.DataFrame(overlap_dict).melt(ignore_index=False).reset_index()
    overlap_df.columns = ["chain", "sample", "dice"]
    return overlap_df


def map_barcodes_to_016um(
    clone_df: pd.DataFrame,
    tissue_positions: pd.DataFrame,
    *,
    barcode_col: str = "barcode",
    source_index: str = "square_002um",
    target_col: str = "square_016um",
) -> pd.DataFrame:
    """Return clone table with ``barcode_016um`` mapped from 2 µm barcodes."""
    out = clone_df.copy()
    mapping = tissue_positions[target_col]
    out["barcode_016um"] = out[barcode_col].map(lambda x: f"{x}-1").map(mapping)
    return out


def _sum_gene_expression(adata: sc.AnnData, genes: Sequence[str]) -> np.ndarray:
    present = [g for g in genes if g in adata.var_names]
    if not present:
        return np.zeros(adata.n_obs)
    matrix = adata[:, present].X
    if hasattr(matrix, "toarray"):
        matrix = matrix.toarray()
    return np.asarray(matrix).sum(axis=1).flatten()


def compute_signature_counts(
    fdata_sample: sc.AnnData,
    clone_df: pd.DataFrame,
    signature_genes: Sequence[str],
    *,
    barcode_prefix: str = "4_",
    count_col: str = "n_receptor",
) -> pd.DataFrame:
    """Return per-bin signature expression merged with receptor UMI counts."""
    count_df = pd.DataFrame(
        {
            "signature": _sum_gene_expression(fdata_sample, signature_genes),
            "barcode_016um": fdata_sample.obs_names.values,
        }
    )
    receptor_counts = (
        clone_df.groupby("barcode_016um")
        .size()
        .reset_index(name=count_col)
    )
    receptor_counts["barcode_016um"] = barcode_prefix + receptor_counts["barcode_016um"].astype(str)
    receptor_counts.set_index("barcode_016um", inplace=True)

    merged = count_df.merge(
        receptor_counts,
        left_on="barcode_016um",
        right_index=True,
        how="left",
    )
    merged.fillna(0, inplace=True)
    return merged


def summarize_signature_by_expression(
    count_df: pd.DataFrame,
    *,
    signature_col: str = "signature",
    count_col: str = "n_receptor",
    quantile: float = 0.5,
    high_label: str = "High",
    low_label: str = "Low",
) -> pd.DataFrame:
    """Return mean receptor counts grouped by high/low signature expression."""
    out = count_df.copy()
    threshold = out[signature_col].quantile(quantile)
    out["expression_high"] = out[signature_col] > threshold
    out["expression_label"] = out["expression_high"].map(
        {True: high_label, False: low_label}
    )
    summary = (
        out.groupby("expression_label")[count_col]
        .mean()
        .reset_index()
        .rename(columns={"expression_label": "label"})
    )
    return summary


def ttest_high_vs_low(
    count_df: pd.DataFrame,
    *,
    label_col: str = "expression_label",
    value_col: str = "n_receptor",
    high_label: str = "High",
    low_label: str = "Low",
) -> tuple[float, float]:
    """Return Welch t-statistic and p-value comparing high vs low expression bins."""
    high_group = count_df[count_df[label_col] == high_label][value_col]
    low_group = count_df[count_df[label_col] == low_label][value_col]
    return ttest_ind(high_group, low_group, equal_var=False)


def significance_marker(p_value: float) -> str:
    """Return asterisk significance label for a p-value."""
    if p_value < 0.001:
        return "***"
    if p_value < 0.01:
        return "**"
    if p_value < 0.05:
        return "*"
    return "n.s."


def compare_gene_umi_with_without(
    with_data: sc.AnnData,
    without_data: sc.AnnData,
) -> pd.DataFrame:
    """Return per-gene total UMI counts with and without TBCR capture."""
    with_matrix = with_data.X
    without_matrix = without_data.X
    if hasattr(with_matrix, "toarray"):
        with_matrix = with_matrix.toarray()
    if hasattr(without_matrix, "toarray"):
        without_matrix = without_matrix.toarray()
    return pd.DataFrame(
        {
            "gene_id": without_data.var_names.tolist(),
            "count_with_TBCR": np.asarray(with_matrix).sum(axis=0).flatten(),
            "count_without_TBCR": np.asarray(without_matrix).sum(axis=0).flatten(),
        }
    )


def gene_umi_regression_stats(gene_df: pd.DataFrame) -> dict[str, float]:
    """Return slope, intercept, R², and Pearson correlation for with/without counts."""
    slope, intercept, r_value, p_value, _ = linregress(
        gene_df["count_with_TBCR"],
        gene_df["count_without_TBCR"],
    )
    pearson_corr, pearson_p = pearsonr(
        gene_df["count_with_TBCR"],
        gene_df["count_without_TBCR"],
    )
    return {
        "slope": float(slope),
        "intercept": float(intercept),
        "r_value": float(r_value),
        "r_squared": float(r_value**2),
        "p_value": float(p_value),
        "pearson_corr": float(pearson_corr),
        "pearson_p": float(pearson_p),
    }


def compute_qc_gene_umi_per_bin(
    with_data: sc.AnnData,
    without_data: sc.AnnData,
) -> pd.DataFrame:
    """Return mean genes-per-bin and standard error for with/without TBCR."""
    sc.pp.calculate_qc_metrics(with_data, inplace=True, percent_top=None, log1p=False)
    sc.pp.calculate_qc_metrics(without_data, inplace=True, percent_top=None, log1p=False)
    rows = []
    for label, adata in [("with TBCR", with_data), ("without TBCR", without_data)]:
        values = adata.obs["n_genes_by_counts"]
        rows.append(
            {
                "group": label,
                "mean": float(values.mean()),
                "std_error": float(values.std() / np.sqrt(len(values))),
            }
        )
    return pd.DataFrame(rows)


def normalize_umi_per_square_mm(
    counts: pd.Series | np.ndarray,
    bin_size_um: float,
) -> np.ndarray:
    """Return UMI counts rescaled to per-square-millimeter density."""
    values = np.asarray(counts, dtype=float)
    return values / bin_size_um / bin_size_um * 1_000_000


def compute_tbcr_umi_density(
    receptor_df: pd.DataFrame,
    gex_adata: sc.AnnData | None,
    *,
    bin_col: str = "barcode_40um",
    bin_size_um: float = 40.0,
    normalize_by_gex: bool = False,
) -> pd.Series:
    """Return per-bin TBCR UMI density (optionally normalized by GEX totals)."""
    counts = receptor_df.groupby(bin_col).size()
    if normalize_by_gex and gex_adata is not None:
        gex_totals = gex_adata.obs.groupby(bin_col)["total_counts"].mean()
        density = counts / gex_totals
    else:
        density = counts.astype(float)
    return pd.Series(normalize_umi_per_square_mm(density, bin_size_um), index=counts.index)


def compute_tbcr_umi_density_by_sample(
    bcr_dfs: Mapping[str, pd.DataFrame],
    tcr_dfs: Mapping[str, pd.DataFrame],
    *,
    bin_col: str = "barcode_40um",
    bin_size_um: float = 40.0,
    normalize_by_gex: bool = False,
    fdata_bcrs: Mapping[str, sc.AnnData] | None = None,
    fdata_tcrs: Mapping[str, sc.AnnData] | None = None,
) -> tuple[dict[str, float], dict[str, float]]:
    """Return mean BCR and TCR UMI density per sample."""
    bcr_means: dict[str, float] = {}
    tcr_means: dict[str, float] = {}
    for sample, bcr_df in bcr_dfs.items():
        gex = fdata_bcrs.get(sample) if fdata_bcrs else None
        density = compute_tbcr_umi_density(
            bcr_df,
            gex,
            bin_col=bin_col,
            bin_size_um=bin_size_um,
            normalize_by_gex=normalize_by_gex,
        )
        bcr_means[sample] = float(density.mean())
    for sample, tcr_df in tcr_dfs.items():
        gex = fdata_tcrs.get(sample) if fdata_tcrs else None
        density = compute_tbcr_umi_density(
            tcr_df,
            gex,
            bin_col=bin_col,
            bin_size_um=bin_size_um,
            normalize_by_gex=normalize_by_gex,
        )
        tcr_means[sample] = float(density.mean())
    return bcr_means, tcr_means


def compute_vdj_umi_density(
    metadata_vdj: pd.DataFrame,
    *,
    ig_col: str = "nCount_LRIG",
    tr_col: str = "nCount_LRTR",
    rna_col: str = "nCount_RNA",
    bin_size_um: float = 55.0,
    normalize_by_rna: bool = True,
) -> tuple[list[float], list[float]]:
    """Return per-cell IG and TR UMI densities from SpatialVDJ metadata."""
    ig_mask = metadata_vdj[ig_col] > 0
    tr_mask = metadata_vdj[tr_col] > 0
    if normalize_by_rna:
        ig_values = metadata_vdj.loc[ig_mask, ig_col] / metadata_vdj.loc[ig_mask, rna_col]
        tr_values = metadata_vdj.loc[tr_mask, tr_col] / metadata_vdj.loc[tr_mask, rna_col]
    else:
        ig_values = metadata_vdj.loc[ig_mask, ig_col]
        tr_values = metadata_vdj.loc[tr_mask, tr_col]
    ig_density = normalize_umi_per_square_mm(ig_values, bin_size_um).tolist()
    tr_density = normalize_umi_per_square_mm(tr_values, bin_size_um).tolist()
    return ig_density, tr_density


def build_area_comparison_table(
    archimap_bcr: dict[str, float],
    archimap_tcr: dict[str, float],
    vdj_ig_by_sample: pd.Series,
    vdj_tr_by_sample: pd.Series,
) -> pd.DataFrame:
    """Return long-form UMI-density table comparing ARCHIMAP and SpatialVDJ."""
    archimap_df = pd.concat(
        [
            pd.DataFrame(archimap_bcr, index=["ARCHIMAP BCR"]).T,
            pd.DataFrame(archimap_tcr, index=["ARCHIMAP TCR"]).T,
        ],
        axis=1,
    )
    archimap_long = (
        archimap_df.melt(ignore_index=False)
        .reset_index()
        .rename(
            columns={
                "index": "Type",
                "variable": "sample",
                "value": "N UMIs per square mm",
            }
        )
        .dropna()
    )
    vdj_df = pd.concat([vdj_ig_by_sample, vdj_tr_by_sample], axis=1)
    vdj_long = (
        vdj_df.melt(ignore_index=False)
        .reset_index()
        .rename(
            columns={
                "index": "sample",
                "variable": "Type",
                "value": "N UMIs per square mm",
            }
        )
        .dropna()
    )
    return pd.concat([archimap_long, vdj_long], ignore_index=True)


def top50_mean_sum(clone_matrix_df: pd.DataFrame) -> list[float]:
    """Return per-sample mean UMI sum of the top 50 clones."""
    means: list[float] = []
    for _, group in clone_matrix_df.groupby("sample"):
        clone_sums = group.drop(columns=["sample"]).sum(axis=0)
        top50 = clone_sums.sort_values(ascending=False).head(50)
        means.append(float(top50.mean()))
    return means


def prepare_vdj_clone_matrix(
    ig_vdj: pd.DataFrame,
    tr_vdj: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return transposed IG/TR clone matrices with a ``sample`` column."""
    ig_df = ig_vdj.T.copy()
    tr_df = tr_vdj.T.copy()
    ig_df["sample"] = ig_df.index.str.split("_").str[1].astype(str)
    tr_df["sample"] = tr_df.index.str.split("_").str[1].astype(str)
    return ig_df, tr_df


def count_clones_per_sample(clone_matrix_df: pd.DataFrame) -> pd.Series:
    """Return number of detected clones per sample."""
    data = clone_matrix_df.drop(columns=["sample"])
    detected = data.gt(0).groupby(clone_matrix_df["sample"]).sum().gt(0).sum(axis=1)
    return detected


def count_barcodes_with_umi_per_sample(metadata_vdj: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """Return per-sample barcode counts with LRIG or LRTR UMIs."""
    ig_counts = metadata_vdj[metadata_vdj.nCount_LRIG > 0].groupby("sample").size()
    tr_counts = metadata_vdj[metadata_vdj.nCount_LRTR > 0].groupby("sample").size()
    return ig_counts, tr_counts


def compute_umi_barcode_ratio_vdj(
    ig_vdj: pd.DataFrame,
    tr_vdj: pd.DataFrame,
    metadata_vdj: pd.DataFrame,
) -> pd.DataFrame:
    """Return UMI-per-barcode ratios for SpatialVDJ IG, TR, and GEX."""
    tr_ratio = tr_vdj.sum(axis=1) / (tr_vdj > 0).sum(axis=1)
    ig_ratio = ig_vdj.sum(axis=1) / (ig_vdj > 0).sum(axis=1)
    rna_ratio = float(metadata_vdj.nCount_RNA.mean())
    return pd.DataFrame(
        {
            "Ratio": pd.concat(
                [tr_ratio, ig_ratio, pd.Series([rna_ratio])],
                ignore_index=True,
            ),
            "Type": ["TR Spatial VDJ"] * len(tr_ratio)
            + ["IG Spatial VDJ"] * len(ig_ratio)
            + ["GEX Spatial VDJ"],
        }
    )


def compute_umi_barcode_ratio_hd(
    bcr_df: pd.DataFrame,
    tcr_df: pd.DataFrame,
    fdata: sc.AnnData,
    *,
    bin_col: str = "barcode_40um",
) -> pd.DataFrame:
    """Return UMI-per-barcode ratios for HD IG, TR, and GEX."""
    tr_ratio = tcr_df.groupby("clone").size() / tcr_df.groupby("clone")[bin_col].nunique()
    ig_ratio = bcr_df.groupby("clone").size() / bcr_df.groupby("clone")[bin_col].nunique()
    rna_ratio = float(fdata.obs.groupby(bin_col)["n_genes_by_counts"].sum().mean())
    return pd.DataFrame(
        {
            "Ratio": pd.concat([tr_ratio, ig_ratio, pd.Series([rna_ratio])], ignore_index=True),
            "Type": ["TR HD"] * len(tr_ratio) + ["IG HD"] * len(ig_ratio) + ["GEX HD"],
        }
    )


def count_unique_barcodes_at_resolutions(
    bcr_df: pd.DataFrame,
    tcr_df: pd.DataFrame,
) -> dict[str, int]:
    """Return unique barcode counts at native, 8 µm, and 40 µm resolutions."""
    return {
        "bcr_native": int(bcr_df["barcode"].nunique()),
        "bcr_8um": int(bcr_df["barcode_8um"].nunique()),
        "bcr_40um": int(bcr_df["barcode_40um"].nunique()),
        "tcr_native": int(tcr_df["barcode"].nunique()),
        "tcr_8um": int(tcr_df["barcode_8um"].nunique()),
        "tcr_40um": int(tcr_df["barcode_40um"].nunique()),
    }


def compute_rescue_counts(
    clone_df: pd.DataFrame,
    *,
    min_clone_size: int = 4,
) -> tuple[int, int]:
    """Return total unrescued and rescued UMI counts across expanded clones."""
    cdf = clone_df.copy()
    clone_sizes = cdf.clone.value_counts()
    cdf = cdf[cdf.clone.isin(clone_sizes[clone_sizes > min_clone_size - 1].index)]
    unrescued = int(cdf[cdf.nSeqImputedCDR3 != "region_not_covered"].shape[0])
    rescued = int(cdf.shape[0])
    return unrescued, rescued


def compute_rescue_counts_per_clone(
    clone_df: pd.DataFrame,
    *,
    min_clone_size: int = 4,
    min_rescued: int = 200,
) -> pd.DataFrame:
    """Return per-clone unrescued/rescued UMI counts above size thresholds."""
    cdf = clone_df.copy()
    clone_sizes = cdf.clone.value_counts()
    cdf = cdf[cdf.clone.isin(clone_sizes[clone_sizes > min_clone_size - 1].index)]
    unrescued = cdf[cdf.nSeqImputedCDR3 != "region_not_covered"].groupby("clone").size()
    rescued = cdf.groupby("clone").size()
    plot_df = pd.DataFrame({"unrescued": unrescued, "rescued": rescued}).fillna(0)
    plot_df = plot_df[plot_df.rescued >= min_rescued]
    return plot_df


def compute_rescue_counts_for_samples(
    samples: Sequence[str],
    clone_dfs: Mapping[str, pd.DataFrame],
    *,
    min_clone_size: int = 4,
) -> pd.DataFrame:
    """Return paired unrescued/rescued totals for each sample."""
    rows: list[dict[str, Any]] = []
    for i, sample in enumerate(samples):
        unrescued, rescued = compute_rescue_counts(
            clone_dfs[sample],
            min_clone_size=min_clone_size,
        )
        rows.append({"sample": f"sample{i + 1}", "count": unrescued, "type": "unrescued"})
        rows.append({"sample": f"sample{i + 1}", "count": rescued, "type": "rescued"})
    return pd.DataFrame(rows)


def prepare_spatial_clone_scatter_data(
    clone_df: pd.DataFrame,
    clone_id: str,
    diameter: float,
    *,
    row_col: str = "pxl_row_in_fullres_shifted",
    col_col: str = "pxl_col_in_fullres_shifted",
    bin_factor: int = 20,
) -> pd.DataFrame:
    """Return aggregated spatial coordinates and UMI counts for one clone."""
    plot_df = clone_df[clone_df.clone == clone_id].copy()
    bin_col = f"barcode_{bin_factor * 2}um"
    plot_df = assign_barcode_bins(
        plot_df,
        diameter,
        row_col=row_col,
        col_col=col_col,
        bin_sizes=[(bin_col, bin_factor)],
    )
    return (
        plot_df.groupby(bin_col)
        .agg({row_col: "mean", col_col: "mean", "umi": "count"})
        .reset_index()
        .rename(columns={"umi": "n_umi"})
    )


def prepare_vdj_spatial_metadata(
    metadata_vdj: pd.DataFrame,
    spatial_df: pd.DataFrame,
    sample_id: str,
) -> pd.DataFrame:
    """Return SpatialVDJ metadata merged with tissue coordinates for one sample."""
    sample_meta = metadata_vdj[metadata_vdj["sample"] == sample_id].copy()
    sample_meta.index = sample_meta.index.str.split("_").str[0]
    return pd.concat([sample_meta, spatial_df], axis=1).fillna(0)


def filter_fdata_by_receptor_barcodes(
    fdata: sc.AnnData,
    receptor_df: pd.DataFrame,
    library_id: str,
    *,
    bin_col: str = "barcode_40um",
) -> sc.AnnData:
    """Return AnnData subset to bins with receptor UMIs for one library."""
    barcodes = receptor_df[bin_col].unique()
    mask = (fdata.obs["sample"] == library_id) & (fdata.obs[bin_col].isin(barcodes))
    return fdata[mask].copy()


def run_for_samples(
    samples: Sequence[str],
    func,
    *args,
    **kwargs,
) -> dict[str, Any]:
    """Apply ``func(sample, *args, **kwargs)`` across sample prefixes."""
    return {sample: func(sample, *args, **kwargs) for sample in samples}
