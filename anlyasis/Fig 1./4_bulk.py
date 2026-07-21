"""Shared helpers for bulk vs spatial TCR/BCR concordance analysis.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr


def ensure_dir(path: str | Path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def load_bulk_tcr(paths: Iterable[str | Path]) -> pd.DataFrame:
    parts = [pd.read_csv(p, sep="\t") for p in paths]
    df = pd.concat(parts, ignore_index=True)
    df = df.drop_duplicates(subset=["nSeqImputedCDR3", "UMI"])
    df["J_gene"] = df["jHitsWithScore"].astype(str).str.split("*").str[0]
    df["V_gene"] = df["vHitsWIthScore"].astype(str).str.split("*").str[0]
    return df


def load_spatial_tcr(path: str | Path, *, max_len: int = 75) -> pd.DataFrame:
    df = pd.read_csv(path, sep="\t")
    if "consensus_seq" in df.columns:
        df = df[df["consensus_seq"].astype(str).str.len() <= max_len].copy()
    if "nSeqImputedCDR3" in df.columns:
        df = df[df["nSeqImputedCDR3"] != "region_not_covered"].copy()
    return df


def trim_after_last_n(seq: str) -> str:
    if not isinstance(seq, str):
        return ""
    idx = seq.rfind("N")
    return seq[idx + 1 :] if idx >= 0 else seq


def assemble_clone_sequence_from_seqs(
    seqs: np.ndarray,
    *,
    confident_count_threshold: int = 1,
    confident_weight_threshold: float = 0.5,
) -> str:
    seqs = [s for s in seqs if isinstance(s, str) and s]
    if not seqs:
        return ""
    seq_len = max(len(s) for s in seqs)
    padded = [("-" * (seq_len - len(s)) + s) for s in seqs]
    arr = np.vstack([list(s) for s in padded])
    bases = ["A", "T", "C", "G"]
    consensus: list[str] = []
    for pos in range(seq_len):
        col = arr[:, pos]
        counts = {b: np.sum(col == b) for b in bases}
        total = sum(counts.values())
        if total < confident_count_threshold:
            continue
        best_base = max(counts, key=counts.get)
        if counts[best_base] / total >= confident_weight_threshold:
            consensus.append(best_base)
    return "".join(consensus)


def assemble_consensus_by_clone(
    df: pd.DataFrame,
    *,
    clone_col: str = "clone_id",
    seq_col: str = "nSeqImputedCDR3",
) -> pd.DataFrame:
    rows: list[dict] = []
    for clone_id, group in df.groupby(clone_col):
        seq = assemble_clone_sequence_from_seqs(group[seq_col].to_numpy())
        rows.append({clone_col: clone_id, "consensus_seq": seq, "seq_len": len(seq)})
    return pd.DataFrame(rows)


def build_usage_table(
    bulk_df: pd.DataFrame,
    spatial_df: pd.DataFrame,
    *,
    key: str = "consensus_seq",
) -> pd.DataFrame:
    bulk_counts = bulk_df[key].value_counts().rename("bulk")
    spatial_counts = spatial_df[key].value_counts().rename("spatial")
    table = pd.concat([bulk_counts, spatial_counts], axis=1).fillna(0)
    return table


def normalize_usage(table: pd.DataFrame) -> pd.DataFrame:
    return table.div(table.sum(axis=0), axis=1)


def filter_overlap(table: pd.DataFrame) -> pd.DataFrame:
    return table[(table["bulk"] > 0) & (table["spatial"] > 0)].copy()


def compute_concordance(table: pd.DataFrame) -> dict[str, float]:
    overlap = filter_overlap(table)
    if overlap.empty:
        return {"pearson_r": np.nan, "spearman_r": np.nan, "n_overlap": 0}
    pearson = pearsonr(overlap["bulk"], overlap["spatial"])
    spearman = spearmanr(overlap["bulk"], overlap["spatial"])
    return {
        "pearson_r": float(pearson.statistic),
        "spearman_r": float(spearman.statistic),
        "n_overlap": len(overlap),
    }


def threshold_sweep_metrics(
    bulk_df: pd.DataFrame,
    spatial_df: pd.DataFrame,
    *,
    min_len: int = 5,
    max_len: int = 30,
    step: int = 3,
) -> pd.DataFrame:
    rows: list[dict] = []
    for threshold in range(min_len, max_len, step):
        bulk_sub = bulk_df[bulk_df["consensus_seq"].astype(str).str.len() >= threshold]
        spatial_sub = spatial_df[spatial_df["consensus_seq"].astype(str).str.len() >= threshold]
        bulk_set = set(bulk_sub["consensus_seq"])
        spatial_set = set(spatial_sub["consensus_seq"])
        tpr = len(bulk_set & spatial_set) / max(len(spatial_set), 1)
        fpr = len(bulk_set - spatial_set) / max(len(bulk_set), 1)
        fnr = len(spatial_set - bulk_set) / max(len(spatial_set), 1)
        callback = tpr / (tpr + fpr) if (tpr + fpr) > 0 else 0.0
        accuracy = tpr / (tpr + fnr) if (tpr + fnr) > 0 else 0.0
        table = build_usage_table(bulk_sub, spatial_sub)
        stats = compute_concordance(table)
        rows.append(
            {
                "threshold": threshold,
                "corr": stats["pearson_r"],
                "rescued_count": len(spatial_set - bulk_set),
                "callback": callback,
                "accuracy": accuracy,
            }
        )
    return pd.DataFrame(rows)
