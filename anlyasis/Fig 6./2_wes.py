"""Shared helpers for WES CNV/SNV analysis (CD37 vs CD38).
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon


def ensure_dir(path: str | Path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def load_sequenza_bed(path: str | Path) -> pd.DataFrame:
    return pd.read_csv(path, sep="\t", header=None)


def load_snv_table(path: str | Path) -> pd.DataFrame:
    return pd.read_csv(path, sep="\t")


def load_gene_positions(path: str | Path) -> pd.DataFrame:
    return pd.read_csv(path, sep="\t")


def build_chromosome_bin_map(
    gene_order: pd.DataFrame,
    *,
    bin_size: int = 1_000_000,
) -> tuple[dict[int, str], dict[str, str], dict[str, int]]:
    idx_to_chr: dict[int, str] = {}
    chrom_colors: dict[str, str] = {}
    chr_max_map: dict[str, int] = {}
    cumulative = 0
    for chrom in gene_order["chrom"].unique():
        chr_len = int(gene_order.loc[gene_order["chrom"] == chrom, "end"].max())
        n_bins = int(np.ceil(chr_len / bin_size))
        chr_max_map[chrom] = n_bins
        for b in range(n_bins):
            idx_to_chr[cumulative + b] = chrom
        cumulative += n_bins
        chrom_colors[chrom] = "black" if len(chrom_colors) % 2 == 0 else "gray"
    return idx_to_chr, chrom_colors, chr_max_map


def map_cnv_to_bins(
    wes_df: pd.DataFrame,
    chr_max_map: dict[str, int],
    *,
    bin_size: int = 1_000_000,
) -> np.ndarray:
    n_bins = sum(chr_max_map.values())
    vector = np.zeros(n_bins, dtype=float)
    for _, row in wes_df.iterrows():
        chrom = str(row.iloc[0])
        start = int(row.iloc[1])
        event = str(row.iloc[3]) if len(row) > 3 else "NEUTRAL"
        if chrom not in chr_max_map:
            continue
        offset = sum(chr_max_map[c] for c in list(chr_max_map)[: list(chr_max_map).index(chrom)])
        bin_idx = offset + start // bin_size
        if bin_idx >= len(vector):
            continue
        if event.upper() == "GAIN":
            vector[bin_idx] += 1
        elif event.upper() == "LOSS":
            vector[bin_idx] -= 1
    return vector


def build_cnv_matrix(
    wes_paths: Iterable[str | Path],
    gene_order: pd.DataFrame,
    *,
    bin_size: int = 1_000_000,
) -> tuple[np.ndarray, dict[int, str]]:
    _, _, chr_max_map = build_chromosome_bin_map(gene_order, bin_size=bin_size)
    rows = []
    idx_to_chr, _, _ = build_chromosome_bin_map(gene_order, bin_size=bin_size)
    for path in wes_paths:
        wes_df = load_sequenza_bed(path)
        rows.append(map_cnv_to_bins(wes_df, chr_max_map, bin_size=bin_size))
    return np.vstack(rows), idx_to_chr


def contrast_cd38_minus_cd37(
    cnt_matrix: np.ndarray,
    *,
    cd37_indices: list[int] | None = None,
    cd38_indices: list[int] | None = None,
) -> pd.Series:
    cd37_indices = cd37_indices or [0, 2, 4, 6, 8, 10]
    cd38_indices = cd38_indices or [1, 3, 5, 7, 9, 11]
    cd37_mean = cnt_matrix[cd37_indices].mean(axis=0)
    cd38_mean = cnt_matrix[cd38_indices].mean(axis=0)
    return pd.Series(cd38_mean - cd37_mean, name="cd38_minus_cd37")


def wilcoxon_paired_cd37_cd38(
    cd37_counts: np.ndarray,
    cd38_counts: np.ndarray,
    *,
    alternative: str = "greater",
) -> float:
    stat = wilcoxon(cd38_counts, cd37_counts, alternative=alternative)
    return float(stat.pvalue)


def genes_in_bin(
    gene_order: pd.DataFrame,
    chrom: str,
    bin_idx: int,
    *,
    bin_size: int = 1_000_000,
) -> list[str]:
    start = bin_idx * bin_size
    end = (bin_idx + 1) * bin_size
    sub = gene_order[
        (gene_order["chrom"] == chrom)
        & (gene_order["start"] >= start)
        & (gene_order["end"] <= end)
    ]
    return sub["gene"].astype(str).tolist()


def find_top_bins(contrast: pd.Series, n: int = 5) -> pd.DataFrame:
    top_gain = contrast.nlargest(n)
    top_loss = contrast.nsmallest(n)
    rows = []
    for idx, val in top_gain.items():
        rows.append({"bin_idx": idx, "contrast": val, "direction": "gain"})
    for idx, val in top_loss.items():
        rows.append({"bin_idx": idx, "contrast": val, "direction": "loss"})
    return pd.DataFrame(rows)


def load_go_enrichr_table(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path, sep="\t")
    if "Adjusted P-value" in df.columns:
        df["fdr"] = df["Adjusted P-value"]
    if "Odds Ratio" in df.columns:
        df["fold_enrichment"] = df["Odds Ratio"]
    return df


def top_go_terms(go_df: pd.DataFrame, n: int = 20) -> pd.DataFrame:
    sort_col = "fold_enrichment" if "fold_enrichment" in go_df.columns else go_df.columns[-1]
    return go_df.sort_values(sort_col, ascending=False).head(n).copy()
