"""Shared helpers for BCR clone-family lineage tree construction.
"""

from __future__ import annotations

import copy
import json
import os
import subprocess
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from multiprocessing import Pool
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import seaborn as sns
from Bio import AlignIO, pairwise2
from Bio.Phylo.BaseTree import Clade
from Bio.Phylo.TreeConstruction import (
    DistanceCalculator,
    DistanceTreeConstructor,
    NNITreeSearcher,
    ParsimonyScorer,
    ParsimonyTreeConstructor,
)
from Bio.Seq import Seq
from networkx.readwrite import json_graph
from PIL import Image, ImageFile
from sklearn.neighbors import NearestNeighbors
from tqdm import tqdm

ImageFile.LOAD_TRUNCATED_IMAGES = True
Image.MAX_IMAGE_PIXELS = None


def ensure_dir(path: str | Path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def find_imputed_cdr3_positions(row: pd.Series) -> pd.Series:
    n_seq = row["nSeqImputedCDR3"]
    full_seq = row["full_seq"]
    start = full_seq.rfind(n_seq)
    if start == -1:
        return pd.Series({"cdr3_start": None, "cdr3_end": None})
    end = start + len(n_seq)
    return pd.Series({"cdr3_start": start, "cdr3_end": end})


def assemble_clone_sequence(
    bcr_align_df: pd.DataFrame,
    clone_name: str,
    *,
    min_max_freq: float = 0.5,
    max_gap_freq: float = 0.5,
    confident_alignment_weight: float = 10.0,
    dev: bool = False,
) -> str | None:
    sub_df = bcr_align_df[bcr_align_df["clone_id"] == clone_name]
    if sub_df.empty:
        return None

    cdr3_ok = sub_df[sub_df["nSeqImputedCDR3"] != "region_not_covered"]
    if cdr3_ok.empty:
        return None

    clone_dev_series = cdr3_ok["J_len"] - cdr3_ok["cdr3_start"]
    clone_dev_series = clone_dev_series.dropna()
    if clone_dev_series.empty:
        return None
    clone_dev = int(clone_dev_series.mode(dropna=True).iloc[0])

    cdr3_len_series = cdr3_ok["nSeqImputedCDR3"].dropna().str.len()
    if cdr3_len_series.empty:
        return None
    clone_cdr3_len = int(cdr3_len_series.mode(dropna=True).iloc[0])

    full_seq_arr = sub_df["full_seq"].values
    cdr3_seq_arr = sub_df["nSeqImputedCDR3"].values
    j_len_arr = sub_df["J_len"].values

    valid_mask = (~pd.isnull(full_seq_arr)) & (~pd.isnull(j_len_arr))
    seqs = np.full(full_seq_arr.shape, "", dtype=object)

    mask_cdr3_ok = (sub_df["nSeqImputedCDR3"] != "region_not_covered").values
    seqs[mask_cdr3_ok] = cdr3_seq_arr[mask_cdr3_ok]

    idx_valid = np.where(valid_mask & ~mask_cdr3_ok)[0]
    if len(idx_valid) > 0:
        fs_arr = full_seq_arr[idx_valid]
        jl_arr = j_len_arr[idx_valid].astype(int)
        start_arr = jl_arr - clone_dev + 1
        end_arr = start_arr + clone_cdr3_len + 1

        valid_slice = start_arr >= 0
        idx_valid2 = idx_valid[valid_slice]
        fs_arr2 = full_seq_arr[idx_valid2]
        s_arr2 = start_arr[valid_slice]
        e_arr2 = end_arr[valid_slice]

        for i, fs, s, e in zip(idx_valid2, fs_arr2, s_arr2, e_arr2):
            rev_seq = fs[::-1]
            subseq = rev_seq[s:e]
            seqs[i] = subseq[::-1] if subseq else ""

    seq_lengths = np.vectorize(len)(seqs)
    if len(seq_lengths) == 0:
        return None
    seq_len = int(seq_lengths.max())
    pad_seqs = np.array(
        ["-" * (seq_len - len(s)) + s if len(s) < seq_len else s for s in seqs],
        dtype=object,
    )
    if dev:
        for i, s in enumerate(pad_seqs):
            print(f"{i:03d}: {s}")

    if "nSeqImputedCDR3" in sub_df.columns:
        weights = np.where(
            sub_df["nSeqImputedCDR3"].values != "region_not_covered",
            confident_alignment_weight,
            1.0,
        )
    else:
        weights = np.ones(len(pad_seqs), dtype=np.float32)

    seqs_arr = np.vstack([list(s) for s in pad_seqs])
    base_list = np.array(["A", "T", "C", "G", "-"])

    base_stats = []
    for pos in range(seq_len):
        bases = seqs_arr[:, pos]
        counts = {base: np.sum(weights * (bases == base)) for base in base_list}
        total = np.sum(weights * (bases != "-"))
        max_base = None
        max_count = 0
        max_freq = 0.0
        for base in ["A", "T", "C", "G"]:
            count = counts[base]
            freq = count / total if total > 0 else 0.0
            if count > max_count or (count == max_count and freq > max_freq):
                max_base = base
                max_count = count
                max_freq = freq
        sub_stat: dict[str, Any] = {}
        for base in ["A", "T", "C", "G"]:
            sub_stat[f"{base}_count"] = counts[base]
            sub_stat[f"{base}_freq"] = counts[base] / total if total > 0 else 0.0
        if max_freq < min_max_freq:
            sub_stat["ML_base"] = None
        else:
            sub_stat["ML_base"] = max_base
        sub_stat["gap_freq"] = counts["-"] / np.sum(weights) if np.sum(weights) > 0 else 0
        if sub_stat["gap_freq"] >= max_gap_freq:
            sub_stat["ML_base"] = None
        base_stats.append(sub_stat)

    base_stats_df = pd.DataFrame(base_stats)
    return "".join(
        b for b in base_stats_df["ML_base"].tolist() if b in ["A", "T", "C", "G"]
    )


def run_cdr3_consensus(
    cdr3_clone_file: str | Path,
    output_file: str | Path,
    *,
    min_max_freq: float = 0.5,
    max_gap_freq: float = 0.5,
    confident_alignment_weight: float = 10.0,
    n_workers: int = 16,
    plot_hist: bool = False,
    plot_output: str | Path | None = None,
) -> pd.DataFrame:
    cdr3_df = pd.read_csv(cdr3_clone_file, sep="\t", index_col=0)
    cdr3_df["full_seq"] = cdr3_df["left_seq"].fillna("") + cdr3_df["Jseq"].fillna("")

    cdr3_pos_df = cdr3_df[cdr3_df["nSeqImputedCDR3"] != "region_not_covered"].apply(
        find_imputed_cdr3_positions, axis=1
    )
    cdr3_df["cdr3_start"] = cdr3_pos_df["cdr3_start"]
    cdr3_df["cdr3_end"] = cdr3_pos_df["cdr3_end"]
    cdr3_df["cdr3_start"] = cdr3_df["full_seq"].str.len() - cdr3_df["cdr3_end"]
    cdr3_df["cdr3_end"] = cdr3_df["cdr3_start"] + cdr3_df["nSeqImputedCDR3"].str.len()
    cdr3_df.rename(columns={"clone": "clone_id"}, inplace=True)

    def _process_clone(clone: str) -> tuple[str, str | None]:
        return clone, assemble_clone_sequence(
            cdr3_df,
            clone,
            min_max_freq=min_max_freq,
            max_gap_freq=max_gap_freq,
            confident_alignment_weight=confident_alignment_weight,
        )

    clones = cdr3_df["clone_id"].unique()
    clone_seqs: dict[str, str | None] = {}
    with ProcessPoolExecutor(max_workers=n_workers) as executor:
        futures = {executor.submit(_process_clone, clone): clone for clone in clones}
        for future in tqdm(as_completed(futures), total=len(clones), desc="CDR3 consensus"):
            clone, seq = future.result()
            clone_seqs[clone] = seq

    seq_df = pd.DataFrame(
        {
            "clone": list(clone_seqs.keys()),
            "seq_ImputedCDR3": list(clone_seqs.values()),
            "seq_len": [len(seq) if seq is not None else 0 for seq in clone_seqs.values()],
        }
    ).set_index("clone")
    full_seq_df = seq_df[seq_df.seq_len != 0].copy()

    dominant_cdr3_v = (
        cdr3_df[cdr3_df.nSeqImputedCDR3 != "region_not_covered"]
        .groupby("clone_id")["CDR3_v"]
        .agg(lambda x: x.value_counts().idxmax())
    )
    full_seq_df["CDR3_v"] = full_seq_df.index.map(dominant_cdr3_v)
    full_seq_df["CDR3_j"] = full_seq_df.index.str.split("_").str[0]
    full_seq_df.rename(columns={"seq_ImputedCDR3": "seq"}, inplace=True)
    full_seq_df.to_csv(output_file, sep="\t")

    if plot_hist:
        clone_lengths = [len(seq) for seq in clone_seqs.values() if seq is not None]
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.hist(clone_lengths, bins=100, color="black", edgecolor="none")
        ax.set_title("Assembled Clone Sequence Lengths")
        ax.set_xlabel("Sequence Length")
        ax.set_ylabel("Number of Clones")
        ax.set_yscale("log")
        sns.despine()
        if plot_output:
            fig.savefig(plot_output, dpi=150, bbox_inches="tight")
        plt.close(fig)

    return full_seq_df


def calculate_sequence_similarity(sequence1: str, sequence2: str) -> float:
    return pairwise2.align.localxs(Seq(sequence1), Seq(sequence2), -10, -0.1, score_only=True)


def _process_target(args: tuple[int, str, list[str]]) -> tuple[int, np.ndarray]:
    idx, target, ref_seqs = args
    scores = np.zeros(len(ref_seqs))
    for i, ref_seq in enumerate(ref_seqs):
        if i < idx:
            continue
        scores[i] = calculate_sequence_similarity(target, ref_seq)
    return idx, scores


def cluster_sequences(similarity_matrix: np.ndarray, threshold: float) -> list[set[int]]:
    clusters = [{i} for i in range(similarity_matrix.shape[0])]
    for i in range(similarity_matrix.shape[0]):
        for j in range(i + 1, similarity_matrix.shape[0]):
            if similarity_matrix[i, j] >= threshold:
                cluster_i = cluster_j = None
                for k, cluster in enumerate(clusters):
                    if i in cluster:
                        cluster_i = k
                    if j in cluster:
                        cluster_j = k
                    if cluster_i is not None and cluster_j is not None:
                        break
                if cluster_i != cluster_j:
                    merged_cluster = clusters[cluster_i].union(clusters[cluster_j])
                    all_pairs_valid = all(
                        similarity_matrix[seq_i, seq_j] >= threshold
                        for seq_i in merged_cluster
                        for seq_j in merged_cluster
                    )
                    if all_pairs_valid:
                        clusters[cluster_i].update(clusters[cluster_j])
                        clusters.pop(cluster_j)
    return clusters


def pairwise_cdr3_similarity_v(
    seq_df: pd.DataFrame,
    *,
    multiprocess_threshold: int = 300,
    alignment_n_workers: int = 16,
    process_bar: bool = True,
    clone_family_threshold: float = 0.8,
) -> pd.DataFrame:
    ref_df = pd.DataFrame()
    vj_combinations = (
        seq_df.loc[(seq_df["CDR3_j"].notna()) & (seq_df["CDR3_v"].notna()), ["CDR3_v", "CDR3_j"]]
        .drop_duplicates()
        .values
    )

    for v_gene, j_gene in vj_combinations:
        sub_df = seq_df[(seq_df["CDR3_j"] == j_gene) & (seq_df["CDR3_v"] == v_gene)].copy()
        ref_cdr3_seqs = [seq for seq in set(sub_df["seq"].tolist()) if isinstance(seq, str)]
        score_matrix = np.zeros((len(ref_cdr3_seqs), len(ref_cdr3_seqs)))

        if len(ref_cdr3_seqs) > multiprocess_threshold:
            with Pool(alignment_n_workers) as pool:
                results = list(
                    tqdm(
                        pool.imap(
                            _process_target,
                            [(idx, ref_seq, ref_cdr3_seqs) for idx, ref_seq in enumerate(ref_cdr3_seqs)],
                        ),
                        total=len(ref_cdr3_seqs),
                        desc=f"V:{v_gene} J:{j_gene}",
                    )
                )
            for idx, scores in results:
                score_matrix[idx, :] = scores
        else:
            for idx, ref_seq in enumerate(
                tqdm(ref_cdr3_seqs, desc=f"V:{v_gene} J:{j_gene}", disable=not process_bar)
            ):
                idx_, scores = _process_target((idx, ref_seq, ref_cdr3_seqs))
                score_matrix[idx_, :] = scores

        for i in range(score_matrix.shape[0]):
            for j in range(i + 1, score_matrix.shape[1]):
                score_matrix[i, j] = score_matrix[i, j] / min(
                    len(ref_cdr3_seqs[i]), len(ref_cdr3_seqs[j])
                )
                score_matrix[j, i] = score_matrix[i, j]

        clusters = cluster_sequences(score_matrix, clone_family_threshold)
        cluster_dict: dict[str, str] = {}
        for i, cluster in enumerate(clusters):
            for seq in cluster:
                cluster_dict[ref_cdr3_seqs[seq]] = f"{v_gene}_{j_gene}_{i}"

        def get_clone_idx(row: pd.Series) -> str | int:
            if (row["CDR3_v"] == v_gene) and (row["CDR3_j"] == j_gene):
                return cluster_dict.get(str(row["seq"]), -1)
            return row.get("clone_family", -1)

        sub_df["clone_family"] = sub_df.apply(get_clone_idx, axis=1)
        ref_df = pd.concat([ref_df, sub_df], axis=0)

    return ref_df


def run_clone_family_clustering(
    consensus_file: str | Path,
    cdr3_clone_file: str | Path,
    output_file: str | Path,
    *,
    multiprocess_threshold: int = 300,
    alignment_n_workers: int = 16,
    process_bar: bool = True,
    clone_family_threshold: float = 0.8,
) -> pd.DataFrame:
    full_seq_df = pd.read_csv(consensus_file, sep="\t", index_col=0)
    family_df = pairwise_cdr3_similarity_v(
        full_seq_df,
        multiprocess_threshold=multiprocess_threshold,
        alignment_n_workers=alignment_n_workers,
        process_bar=process_bar,
        clone_family_threshold=clone_family_threshold,
    )
    cdr3_df = pd.read_csv(cdr3_clone_file, sep="\t", index_col=0)
    cdr3_df["clone_family"] = cdr3_df["clone_id"].map(family_df["clone_family"])
    cdr3_df.to_csv(output_file, sep="\t")
    return cdr3_df


def _clean_v_gene_alignment_df(raw_df: pd.DataFrame, cdr_region: str) -> pd.DataFrame:
    keep_col = "nSeqImputedCDR1" if cdr_region == "CDR1" else "nSeqImputedCDR2"
    drop_cols = [
        "descrsR2",
        "allDHitsWithScore",
        "allJHitsWithScore",
        "allCHitsWithScore",
        "allVAlignments",
        "allDAlignments",
        "allJAlignments",
        "allCAlignments",
        "nSeqImputedCDR3",
        "nSeqImputedCDR2",
        "nSeqImputedCDR1",
        "targetSequences",
        "positionOfCDR3Begin",
        "positionOfFR4Begin",
        "positionOfCDR2Begin",
        "positionOfFR3Begin",
        "positionOfCDR1Begin",
        "positionOfFR2Begin",
    ]
    cleaned_df = raw_df.drop(columns=[c for c in drop_cols if c in raw_df.columns and c != keep_col])

    top_v_score = (
        cleaned_df["allVHitsWithScore"]
        .str.split(",")
        .str[0]
        .str.split("(")
        .str[1]
        .str.rstrip(")")
        .astype(int)
    )
    top_v_gene = (
        cleaned_df["allVHitsWithScore"].str.split(",").str[0].str.split("(").str[0].astype(str)
    )
    second_v_score = (
        cleaned_df["allVHitsWithScore"]
        .str.split(",")
        .str.get(1)
        .str.split("(")
        .str.get(1)
        .str.rstrip(")")
        .fillna("0")
        .replace("", "0")
        .astype(int)
    )
    second_v_gene = (
        cleaned_df["allVHitsWithScore"]
        .str.split(",")
        .str.get(1)
        .str.split("(")
        .str.get(0)
        .fillna("")
    )

    second_idx = second_v_gene[top_v_score == second_v_score].index.astype(str) + "-2"
    top_idx = top_v_gene.index.astype(str) + "-1"

    gene_df = pd.concat(
        [
            second_v_gene[top_v_score == second_v_score].set_axis(second_idx),
            top_v_gene.set_axis(top_idx),
        ],
        axis=0,
    ).to_frame("V_gene")
    score_df = pd.concat(
        [
            second_v_score[top_v_score == second_v_score].set_axis(second_idx),
            top_v_score.set_axis(top_idx),
        ],
        axis=0,
    ).to_frame("V_score")

    gene_info = pd.concat([gene_df, score_df], axis=1)
    index_no_suffix = gene_info.index.str.replace(r"-[12]$", "", regex=True)
    other_info = cleaned_df.loc[index_no_suffix].set_index(gene_info.index)
    final_df = pd.concat([gene_info, other_info], axis=1).sort_index()
    final_df = final_df.drop(columns=["V_score", "allVHitsWithScore"])
    final_df["V_gene"] = final_df["V_gene"].str.split("*").str[0]
    return final_df


def run_cdr12_extraction(
    alignment_files: list[str | Path],
    spatial_file: str | Path,
    barcode_mapping_file: str | Path,
    read_barcode_file: str | Path,
    cdr1_output_file: str | Path,
    cdr2_output_file: str | Path,
    cdr1_clean_file: str | Path,
    cdr2_clean_file: str | Path,
    cdr3_family_file: str | Path,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if not Path(read_barcode_file).exists():
        spatial_df = pd.read_csv(spatial_file, sep="\t", index_col=0)
        spatial_df = spatial_df[
            ["barcode", "umi", "pxl_col_in_fullres", "pxl_row_in_fullres", "in_tissue"]
        ]
        spatial_df.to_csv(read_barcode_file, sep="\t")
    barcode_df = pd.read_csv(read_barcode_file, sep="\t", index_col=0)

    alignment_df = pd.concat(
        [pd.read_csv(path, sep="\t", index_col=0) for path in alignment_files],
        axis=0,
    )
    barcode_mapping = pd.read_parquet(barcode_mapping_file).set_index("square_002um")

    def _prepare_cdr_df(region_col: str) -> pd.DataFrame:
        df = alignment_df[
            (alignment_df[region_col] != "region_not_covered")
            & (alignment_df[region_col].str.isupper())
        ].copy()
        df["readName"] = df["descrsR2"].str.split(" ").str[0]
        for col in ["barcode", "umi", "pxl_col_in_fullres", "pxl_row_in_fullres", "in_tissue"]:
            df[col] = df["readName"].map(barcode_df[col])
        df.dropna(subset=["barcode"], inplace=True)
        df.drop_duplicates(inplace=True)
        df["barcode_008um"] = df["barcode"].map(lambda x: x + "-1").map(barcode_mapping["square_008um"])
        df["barcode_016um"] = df["barcode"].map(lambda x: x + "-1").map(barcode_mapping["square_016um"])
        df.set_index("readName", inplace=True)
        return df

    cdr1_df = _prepare_cdr_df("nSeqImputedCDR1")
    cdr1_df.to_csv(cdr1_output_file, sep="\t")
    cdr2_df = _prepare_cdr_df("nSeqImputedCDR2")
    cdr2_df.to_csv(cdr2_output_file, sep="\t")

    cdr1_final_df = _clean_v_gene_alignment_df(cdr1_df, "CDR1")
    cdr1_final_df.to_csv(cdr1_clean_file, sep="\t")
    cdr2_final_df = _clean_v_gene_alignment_df(cdr2_df, "CDR2")
    cdr2_final_df.to_csv(cdr2_clean_file, sep="\t")

    cdr3_df = pd.read_csv(cdr3_family_file, sep="\t", index_col=0)
    cdr3_df["barcode_008um"] = (
        cdr3_df["barcode"].map(lambda x: x + "-1").map(barcode_mapping["square_008um"])
    )
    cdr3_df["barcode_016um"] = (
        cdr3_df["barcode"].map(lambda x: x + "-1").map(barcode_mapping["square_016um"])
    )
    cdr3_df.to_csv(cdr3_family_file, sep="\t")
    return cdr1_final_df, cdr2_final_df, cdr3_df


def _join_cdr12_with_neighbors(
    cdr1_final_df: pd.DataFrame,
    cdr2_final_df: pd.DataFrame,
    *,
    resolution: str,
    perform_kneighbor_join: bool,
    kneighbor_join_distance: float,
) -> pd.DataFrame:
    cdr12_df = (
        cdr1_final_df.reset_index()
        .rename(columns={"index": "readName"})
        .set_index(["V_gene", resolution])
        .join(cdr2_final_df.set_index(["V_gene", resolution]), how="inner", lsuffix="_cdr1", rsuffix="_cdr2")
    )
    cdr12_df = (
        cdr12_df.reset_index()
        .drop_duplicates(["nSeqImputedCDR1", "nSeqImputedCDR2", "V_gene", resolution])
        .set_index(["V_gene", resolution])
    )

    if not perform_kneighbor_join:
        return cdr12_df

    coords_cdr2 = cdr2_final_df[["pxl_col_in_fullres", "pxl_row_in_fullres"]].to_numpy(dtype=float)
    coords_cdr1 = cdr1_final_df[["pxl_col_in_fullres", "pxl_row_in_fullres"]].to_numpy(dtype=float)
    n_neighbors = 1
    nn = NearestNeighbors(n_neighbors=n_neighbors, algorithm="auto", metric="euclidean")
    nn.fit(coords_cdr2)
    distances, indices = nn.kneighbors(coords_cdr1)
    cdr2_nearest_indices = cdr2_final_df.iloc[indices.T.flatten()].index

    cdr1_dist_df = pd.concat([cdr1_final_df] * n_neighbors, axis=0)
    cdr1_dist_df["cdr2_nearest"] = cdr2_nearest_indices
    cdr1_dist_df["cdr2_nearest_distance"] = distances.T.flatten()

    cdr12_dist_df = cdr1_dist_df.merge(
        cdr2_final_df,
        left_on="cdr2_nearest",
        right_index=True,
        how="left",
        suffixes=("", "_cdr2"),
    )
    cdr12_dist_df = cdr12_dist_df[
        (cdr12_dist_df["cdr2_nearest_distance"] > 0)
        & (cdr12_dist_df["cdr2_nearest_distance"] < kneighbor_join_distance)
    ]
    cdr12_dist_df = cdr12_dist_df[
        (cdr12_dist_df.V_gene == cdr12_dist_df.V_gene_cdr2)
        & (cdr12_dist_df[resolution] != cdr12_dist_df[resolution + "_cdr2"])
    ].copy()
    cdr12_dist_df = cdr12_dist_df[
        [
            "V_gene",
            resolution,
            "barcode",
            "umi",
            "in_tissue",
            "pxl_col_in_fullres",
            "pxl_row_in_fullres",
            "topChains",
            "nSeqImputedCDR1",
            "nSeqImputedCDR2",
            "topChains_cdr2",
            "pxl_col_in_fullres_cdr2",
            "pxl_row_in_fullres_cdr2",
            "umi_cdr2",
            "in_tissue_cdr2",
            "barcode_cdr2",
        ]
    ].reset_index().set_index(["V_gene", resolution])
    cdr12_dist_df.rename(
        columns={
            "pxl_col_in_fullres": "pxl_col_in_fullres_cdr1",
            "pxl_row_in_fullres": "pxl_row_in_fullres_cdr1",
            "barcode": "barcode_cdr1",
            resolution: resolution + "_cdr1",
            "umi": "umi_cdr1",
            "in_tissue": "in_tissue_cdr1",
            "topChains": "topChains_cdr1",
            "index": "readName",
        },
        inplace=True,
    )
    return pd.concat([cdr12_df, cdr12_dist_df], axis=0)


def run_cdr123_join(
    cdr1_clean_file: str | Path,
    cdr2_clean_file: str | Path,
    cdr3_family_file: str | Path,
    cdr12_concat_file: str | Path,
    output_file: str | Path,
    *,
    resolution: str = "barcode_016um",
    perform_kneighbor_join: bool = True,
    kneighbor_join_distance: float = 30.0,
) -> pd.DataFrame:
    cdr1_final_df = pd.read_csv(cdr1_clean_file, sep="\t", index_col=0)
    cdr2_final_df = pd.read_csv(cdr2_clean_file, sep="\t", index_col=0)
    cdr3_df = pd.read_csv(cdr3_family_file, sep="\t", index_col=0)

    cdr12_df = _join_cdr12_with_neighbors(
        cdr1_final_df,
        cdr2_final_df,
        resolution=resolution,
        perform_kneighbor_join=perform_kneighbor_join,
        kneighbor_join_distance=kneighbor_join_distance,
    )
    cdr12_df.to_csv(cdr12_concat_file, sep="\t")
    cdr12_df = pd.read_csv(cdr12_concat_file, sep="\t", index_col=0).reset_index().set_index(
        ["V_gene", resolution]
    )

    cdr3_df.rename(columns={"CDR3_v": "V_gene"}, inplace=True)
    cdr123_df = cdr3_df.set_index(["V_gene", resolution]).join(
        cdr12_df, how="inner", lsuffix="_bcr", rsuffix="_cdr12"
    )
    cdr123_df = (
        cdr123_df.reset_index()
        .drop_duplicates(["nSeqImputedCDR1", "nSeqImputedCDR2", "clone_family", "V_gene", resolution])
        .set_index(["V_gene", resolution])
    )

    if perform_kneighbor_join:
        cdr12_by_read = cdr12_df.reset_index().set_index("readName")
        coords_cdr3 = cdr3_df[["pxl_col_in_fullres", "pxl_row_in_fullres"]].to_numpy(dtype=float)
        coords_cdr12 = cdr12_by_read[
            ["pxl_col_in_fullres_cdr1", "pxl_row_in_fullres_cdr1"]
        ].to_numpy(dtype=float)
        n_neighbors = 3
        nn = NearestNeighbors(n_neighbors=n_neighbors, algorithm="auto", metric="euclidean")
        nn.fit(coords_cdr12)
        distances, indices = nn.kneighbors(coords_cdr3)
        cdr12_nearest_indices = cdr12_by_read.iloc[indices.T.flatten()].index

        cdr3_dist_df = pd.concat([cdr3_df] * n_neighbors, axis=0)
        cdr3_dist_df["cdr12_nearest"] = cdr12_nearest_indices
        cdr3_dist_df["cdr12_nearest_distance"] = distances.T.flatten()
        cdr123_dist_df = cdr3_dist_df.merge(
            cdr12_by_read,
            left_on="cdr12_nearest",
            right_index=True,
            how="left",
            suffixes=("", "_cdr12"),
        )
        cdr123_dist_df = cdr123_dist_df[
            (cdr123_dist_df["cdr12_nearest_distance"] > 0)
            & (cdr123_dist_df["cdr12_nearest_distance"] < kneighbor_join_distance)
        ]
        cdr123_dist_df = cdr123_dist_df[
            (cdr123_dist_df.V_gene == cdr123_dist_df.V_gene_cdr12)
            & (cdr123_dist_df[resolution] != cdr123_dist_df[resolution + "_cdr12"])
        ].copy()
        cdr123_dist_df = (
            cdr123_dist_df.reset_index()
            .rename(columns={"index": "readName_bcr"})
            .drop_duplicates(["nSeqImputedCDR1", "nSeqImputedCDR2", "clone_family", "V_gene", resolution])
            .set_index(["V_gene", resolution])
        )
        cdr123_dist_df.rename(columns={"readName": "readName_cdr12"}, inplace=True)
        cdr123_dist_df.drop(
            columns=[
                resolution + "_cdr12",
                "cdr12_nearest",
                "cdr12_nearest_distance",
                "V_gene_cdr12",
                "read_name",
            ],
            inplace=True,
            errors="ignore",
        )
        cdr123_df = pd.concat([cdr123_df, cdr123_dist_df], axis=0)

    cdr123_df.to_csv(output_file, sep="\t")
    return cdr123_df


def add_germline_and_full_seq(
    cdr123_df: pd.DataFrame,
    fr2_constant_reference_file: str | Path,
    cdr_germline_reference_file: str | Path,
) -> pd.DataFrame:
    cdr_ref_df = pd.read_csv(cdr_germline_reference_file, index_col=0)
    const_ref_df = pd.read_csv(fr2_constant_reference_file, sep=",", index_col=0)

    fr2_seqs = const_ref_df.loc[cdr123_df.index.get_level_values(0), "FR2"]
    cdr1_ref_seqs = cdr_ref_df.loc[cdr123_df.index.get_level_values(0), "CDR1"]
    cdr2_ref_seqs = cdr_ref_df.loc[cdr123_df.index.get_level_values(0), "CDR2"]

    germline = cdr1_ref_seqs.astype(str) + fr2_seqs.astype(str) + cdr2_ref_seqs.astype(str)
    full_seq = (
        cdr123_df["nSeqImputedCDR1"].reset_index(drop=True).fillna("").astype(str)
        + fr2_seqs.reset_index(drop=True).astype(str)
        + cdr123_df["nSeqImputedCDR2"].reset_index(drop=True).fillna("").astype(str)
    )
    cdr123_df = cdr123_df.copy()
    cdr123_df["full_seq"] = full_seq.tolist()
    cdr123_df["germline"] = germline.tolist()
    return cdr123_df


def filter_cdr123_for_alignment(
    cdr123_df: pd.DataFrame,
    *,
    min_n_unique_sequence: int = 10,
    min_n_sequence: int = 50,
) -> pd.DataFrame:
    nunique_df = cdr123_df.groupby("clone_family")["full_seq"].nunique()
    count_df = cdr123_df.groupby("clone_family")["full_seq"].size()
    filtered = cdr123_df[
        cdr123_df.clone_family.isin(nunique_df[nunique_df >= min_n_unique_sequence].index)
        & cdr123_df.clone_family.isin(count_df[count_df >= min_n_sequence].index)
    ].copy()
    filtered.drop_duplicates(["full_seq", "clone_family"], inplace=True)
    filtered["sequence_id"] = filtered.groupby("clone_family").cumcount() + 1
    return filtered


def run_clone_family_alignment(
    cdr123_joined_file: str | Path,
    fasta_dir: str | Path,
    fr2_constant_reference_file: str | Path,
    cdr_germline_reference_file: str | Path,
    *,
    min_n_unique_sequence: int = 10,
    min_n_sequence: int = 50,
    clustalo_n_cpu: int = 3,
    clustalo_n_workers: int = 12,
    clustalo_env: str = "bcr",
    plot_qc: bool = False,
    plot_output: str | Path | None = None,
) -> pd.DataFrame:
    cdr123_df = pd.read_csv(cdr123_joined_file, sep="\t", index_col=0)
    cdr123_df = add_germline_and_full_seq(
        cdr123_df, fr2_constant_reference_file, cdr_germline_reference_file
    )
    filtered_cdr123_df = filter_cdr123_for_alignment(
        cdr123_df,
        min_n_unique_sequence=min_n_unique_sequence,
        min_n_sequence=min_n_sequence,
    )

    if plot_qc:
        full_seq_counts = cdr123_df.groupby(["clone_id", "full_seq"]).size().to_frame("seq_count")
        clone_id_total = cdr123_df.groupby("clone_id").size().to_frame("total_count").reset_index()
        max_frac_df = full_seq_counts.reset_index().merge(clone_id_total, on="clone_id")
        summary_df = (
            max_frac_df.groupby("clone_id")
            .apply(
                lambda x: pd.Series(
                    {
                        "max_full_seq_frac": x["seq_count"].max() / x["total_count"].iloc[0],
                        "total_count": x["total_count"].iloc[0],
                    }
                ),
                include_groups=False,
            )
            .reset_index()
        )
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.scatter(summary_df["total_count"], summary_df["max_full_seq_frac"], alpha=0.3, s=5)
        ax.set_xlabel("Clone ID Size (total_count)")
        ax.set_ylabel("Max Full Seq Fraction in Clone ID")
        ax.set_xscale("log")
        ax.set_ylim(0, 1.05)
        ax.set_title("Clone Size vs. Max Full Seq Fraction")
        ax.grid(True, which="both", ls="--", lw=0.5)
        if plot_output:
            fig.savefig(plot_output, dpi=150, bbox_inches="tight")
        plt.close(fig)

    fasta_dir = ensure_dir(fasta_dir)
    for clone_family in filtered_cdr123_df.clone_family.unique():
        out_path = fasta_dir / f"{clone_family}.unaligned.fa"
        with open(out_path, "w", encoding="utf-8") as handle:
            handle.write(">Germline\n")
            handle.write(
                filtered_cdr123_df.loc[
                    filtered_cdr123_df.clone_family == clone_family, "germline"
                ].iloc[0]
                + "\n"
            )
            for _, row in filtered_cdr123_df.loc[
                filtered_cdr123_df.clone_family == clone_family
            ].iterrows():
                handle.write(f'>SEQ{row["sequence_id"]}\n')
                handle.write(f'{row["full_seq"]}\n')

    def _run_clustalo(clone_family: str) -> subprocess.CompletedProcess[str]:
        in_file = fasta_dir / f"{clone_family}.unaligned.fa"
        out_file = fasta_dir / f"{clone_family}.aln"
        cmd = (
            f"mamba run -n {clustalo_env} clustalo -i {in_file} -o {out_file} "
            f"--force --threads {clustalo_n_cpu} --outfmt=phylip"
        )
        return subprocess.run(cmd, shell=True, capture_output=True, text=True, check=False)

    clone_families = filtered_cdr123_df.clone_family.unique()
    with ThreadPoolExecutor(max_workers=clustalo_n_workers) as executor:
        futures = {
            executor.submit(_run_clustalo, fam): fam
            for fam in tqdm(clone_families, desc="Submitting clustalo jobs")
        }
        for future in as_completed(futures):
            result = future.result()
            if result.stderr:
                fam = futures[future]
                print(f"clustalo stderr for {fam}: {result.stderr}")

    return filtered_cdr123_df


def check_tree_consistency(tree: Any, aln: Any) -> None:
    tree_names = [t.name for t in tree.get_terminals() if t.name is not None]
    alignment_names = [record.id for record in aln]
    tree_not_in_aln = [name for name in tree_names if name not in alignment_names]
    aln_not_in_tree = [name for name in alignment_names if name not in tree_names]
    if tree_not_in_aln:
        print("--> Names in tree but not in alignment:", tree_not_in_aln)
    if aln_not_in_tree:
        print("--> Names in alignment but not in tree:", aln_not_in_tree)
    if not tree_not_in_aln and not aln_not_in_tree:
        print("--> Tree terminal names and alignment sequence IDs are consistent.")


def reroot_and_bifurcate_at_germline(tree: Any, aln: Any) -> Any:
    tree_copy = copy.deepcopy(tree)

    def find_germline_clade(clade: Any) -> Any | None:
        if clade.name == "Germline":
            return clade
        for child in clade.clades:
            result = find_germline_clade(child)
            if result:
                return result
        return None

    def get_path_to_node(root: Any, target_name: str) -> list[Any] | None:
        if root.name == target_name:
            return [root]
        for child in root.clades:
            path = get_path_to_node(child, target_name)
            if path:
                return [root] + path
        return None

    path = get_path_to_node(tree_copy.root, "Germline")
    if path and len(path) > 1:
        for i in range(len(path) - 1, 0, -1):
            parent, child = path[i - 1], path[i]
            parent.clades = [c for c in parent.clades if c is not child]
            child.clades.append(parent)
        tree_copy.root = path[-1]

    def bifurcate_all(clade: Any) -> None:
        for child in list(clade.clades):
            bifurcate_all(child)
        while len(clade.clades) == 1:
            only_child = clade.clades[0]
            if clade.name != "Germline":
                clade.name = only_child.name
                clade.clades = only_child.clades
            else:
                clade.clades = only_child.clades
                if not getattr(clade, "name", None) and getattr(only_child, "name", None):
                    clade.name = only_child.name
            if len(clade.clades) == 0:
                break
        while len(clade.clades) > 2:
            c1 = clade.clades.pop()
            c2 = clade.clades.pop()
            new_internal = Clade()
            new_internal.clades.extend([c2, c1])
            clade.clades.append(new_internal)

    bifurcate_all(tree_copy.root)

    if tree_copy.root.name == "Germline":
        old_root = tree_copy.root
        new_root = Clade()
        new_root.name = "Inner0"
        brother_inner = Clade()
        brother_inner.name = "Inner00"
        brother_inner.clades = old_root.clades[:]
        old_root.clades = []
        new_root.clades = [old_root, brother_inner]
        tree_copy.root = new_root

    check_tree_consistency(tree_copy, aln)
    return tree_copy


def process_phylo_tree(pars_tree: Any, clone_name: str, aln: Any, dm: Any) -> nx.DiGraph:
    tree = nx.DiGraph()
    for clade in pars_tree.find_clades(order="level"):
        if clade.name == "Germline":
            continue
        if clade.name:
            for child in clade.clades:
                if child.name:
                    tree.add_edge(clade.name, child.name)

    while True:
        to_merge = []
        for node in tree.nodes():
            if node != "Germline" and node.startswith("Inner"):
                children = list(tree.successors(node))
                for child in children:
                    to_merge.append((node, child))
                    break
        if not to_merge:
            break
        for inner_node, child_node in to_merge:
            parents = list(tree.predecessors(inner_node))
            for parent in parents:
                tree.add_edge(parent, child_node)
            children = list(tree.successors(inner_node))
            for child in children:
                if child != child_node:
                    tree.add_edge(child_node, child)
            tree.remove_node(inner_node)

    merge_count = 0
    while True:
        to_adjust = []
        for node in tree.nodes():
            if node != "Germline":
                parent = list(tree.predecessors(node))[0]
                if parent != "Germline":
                    parents_parent = list(tree.predecessors(parent))[0]
                    node_to_parent = dm[node, parent]
                    node_to_parent_parent = dm[node, parents_parent]
                    if np.abs(node_to_parent - node_to_parent_parent) < 0.01:
                        merge_count += 1
                        to_adjust.append((parent, node, parents_parent))
        if not to_adjust:
            break
        for parent, node, parents_parent in to_adjust:
            tree.remove_edge(parent, node)
            tree.add_edge(parents_parent, node)

    for record in aln:
        nx.set_node_attributes(
            tree,
            {
                record.name: {
                    "sequence": str(record.seq),
                    "label": record.name,
                }
            },
        )
    tree.graph["clone_family"] = clone_name
    return tree


def count_descendants(tree: nx.DiGraph, node: str, counts: dict[str, int]) -> int:
    if node not in counts:
        counts[node] = 1
        for child in tree.successors(node):
            counts[node] += count_descendants(tree, child, counts)
    return counts[node]


def assign_positions(
    tree: nx.DiGraph,
    node: str,
    level: int,
    x_start: float,
    x_width: float,
    counts: dict[str, int],
    pos: dict[str, tuple[float, float]],
) -> None:
    y = -level
    x = x_start + x_width / 2
    pos[node] = (x, y)

    children = list(tree.successors(node))
    children.sort(key=lambda n: (tree.out_degree(n), counts[n]), reverse=True)

    total_desc = sum(counts[child] for child in children)
    curr_x = x_start
    for child in children:
        child_width = (counts[child] / total_desc) * x_width
        assign_positions(tree, child, level + 1, curr_x, child_width, counts, pos)
        curr_x += child_width

    if len(children) > 1:
        child_pos = [pos[child][0] for child in children]
        center = (np.max(child_pos) + np.min(child_pos)) / 2
        width = np.max(child_pos) - np.min(child_pos)
        if (x + (width / 6)) < center:
            pos[node] = (np.min(child_pos) + (width / 6), y)
            return
        if (x + (width / 6)) > center and (x + (width / 3)) < center:
            pos[node] = (np.min(child_pos) + (width / 3), y)
            return
        if (x - (width / 6)) > center:
            pos[node] = (np.max(child_pos) - (width / 6), y)
            return
        if (x - (width / 6)) > center and (x - (width / 3)) > center:
            pos[node] = (np.max(child_pos) - (width / 3), y)
            return


def build_tree_for_family(
    clone_family: str,
    fasta_dir: str | Path,
    output_dir: str | Path,
    *,
    max_alignment_sequences: int = 500,
    overwrite: bool = False,
) -> nx.DiGraph | None:
    output_dir = ensure_dir(output_dir)
    tree_json = output_dir / f"{clone_family}.tree.json"
    if tree_json.exists() and not overwrite:
        print(f">>> {clone_family} already exists")
        return json_graph.node_link_graph(json.loads(tree_json.read_text()))

    aln_path = Path(fasta_dir) / f"{clone_family}.aln"
    if not aln_path.exists():
        print(f">>> Skipping {clone_family}: alignment not found")
        return None

    aln = AlignIO.read(aln_path, "phylip")
    if len(aln) > max_alignment_sequences:
        print(f">>> Skipping {clone_family}: {len(aln)} sequences > {max_alignment_sequences}")
        return None

    print(f"Processing {clone_family}")
    ident_calculator = DistanceCalculator("identity")
    dm = ident_calculator.get_distance(aln)
    constructor = DistanceTreeConstructor()
    naive_upgmatree = constructor.upgma(dm)
    reversed_tree = reroot_and_bifurcate_at_germline(naive_upgmatree, aln)

    parsimony_scorer = ParsimonyScorer()
    parsimony_searcher = NNITreeSearcher(parsimony_scorer)
    parsimony_constructor = ParsimonyTreeConstructor(parsimony_searcher, starting_tree=reversed_tree)
    pars_tree = parsimony_constructor.build_tree(aln)

    user_tree = process_phylo_tree(pars_tree, clone_family, aln, dm)
    descendant_counts: dict[str, int] = {}
    count_descendants(user_tree, "Germline", descendant_counts)
    pos: dict[str, tuple[float, float]] = {}
    assign_positions(user_tree, "Germline", 0, 0.0, 0.4, descendant_counts, pos)
    for node in pos:
        user_tree.nodes[node]["pos"] = pos[node]

    data = json_graph.node_link_data(user_tree)
    with open(tree_json, "w", encoding="utf-8") as handle:
        json.dump(data, handle)
    return user_tree


def run_tree_construction(
    fasta_dir: str | Path,
    output_dir: str | Path,
    *,
    max_alignment_sequences: int = 500,
    overwrite: bool = False,
    clone_family: str | None = None,
) -> list[str]:
    fasta_dir = Path(fasta_dir)
    if clone_family:
        aln_files = [fasta_dir / f"{clone_family}.aln"]
    else:
        aln_files = sorted(fasta_dir.glob("*.aln"))

    built: list[str] = []
    for aln_path in aln_files:
        family = aln_path.stem
        result = build_tree_for_family(
            family,
            fasta_dir,
            output_dir,
            max_alignment_sequences=max_alignment_sequences,
            overwrite=overwrite,
        )
        if result is not None:
            built.append(family)
    return built


def load_scale_factor(scalefactors_json: str | Path) -> float:
    with open(scalefactors_json, encoding="utf-8") as handle:
        return json.load(handle)["tissue_hires_scalef"]


def load_filtered_cdr123_with_sequence_ids(
    cdr123_joined_file: str | Path,
    fr2_constant_reference_file: str | Path,
    cdr_germline_reference_file: str | Path,
    *,
    min_n_unique_sequence: int = 10,
    min_n_sequence: int = 50,
) -> pd.DataFrame:
    cdr123_df = pd.read_csv(cdr123_joined_file, sep="\t", index_col=0)
    cdr123_df = add_germline_and_full_seq(
        cdr123_df, fr2_constant_reference_file, cdr_germline_reference_file
    )
    return filter_cdr123_for_alignment(
        cdr123_df,
        min_n_unique_sequence=min_n_unique_sequence,
        min_n_sequence=min_n_sequence,
    )
