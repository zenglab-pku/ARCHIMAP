"""Core analysis helpers for clone-family antibody assembly and prioritization.

"""

from __future__ import annotations

from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import Pool
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
from Bio import Align, pairwise2
from Bio.Align import substitution_matrices
from Bio.Seq import Seq
from scipy.stats import fisher_exact
from tqdm import tqdm


def ensure_dir(path: str | Path) -> Path:
    """Create a directory (including parents) if missing."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def find_imputed_cdr3_positions(row: pd.Series) -> pd.Series:
    """Locate imputed CDR3 start/end within a full FR4-containing sequence."""
    n_seq = row["nSeqImputedCDR3"]
    full_seq = row["full_seq"]
    start = full_seq.rfind(n_seq)
    if start == -1:
        return pd.Series({"cdr3_start": None, "cdr3_end": None})
    return pd.Series({"cdr3_start": start, "cdr3_end": start + len(n_seq)})


def process_data(
    input_df: pd.DataFrame,
    top_chain_list: Iterable[str],
    *,
    mixcr_fr4_table: str | Path,
) -> pd.DataFrame:
    """Parse per-read J alignments into clone-ready rows with FR4 metadata."""
    input_df = input_df.copy()
    input_df.dropna(subset=["barcode"], inplace=True)
    input_df.drop_duplicates(subset=["barcode", "umi"], inplace=True)

    clone_df = pd.DataFrame()
    sub_df = input_df[
        (~input_df["allJHitsWithScore"].isna())
        & (~input_df["topChains"].isna())
        & (input_df["topChains"].isin(top_chain_list))
    ]
    for chain in top_chain_list:
        chain_df = sub_df[sub_df["topChains"] == chain]
        rows: dict[str, dict[str, Any]] = {}
        for row in tqdm(chain_df.index, desc=chain):
            max_score = 0
            for i, iso in enumerate(chain_df.loc[row, "allJHitsWithScore"].split(",")):
                score = int(iso.split("(")[1].rstrip(")"))
                if score < max_score:
                    continue
                max_score = score
                parts = chain_df.loc[row, "allJAlignments"].split(";")[i].split("|")
                d_start = int(parts[3])
                d_end = int(parts[4])
                seq = chain_df.loc[row, "targetSequences"].split(",")
                left_seq = seq[0][:d_start] if len(seq) == 1 else seq[1][:d_start]
                j_seq = seq[0][d_start:d_end] if len(seq) == 1 else seq[1][d_start:d_end]
                imputed = sub_df.loc[row, "nSeqImputedCDR3"]
                rows[f"{row}_{i}"] = {
                    "topChains": chain,
                    "iso": iso,
                    "J_gene": iso.split("*")[0],
                    "Jseq": j_seq,
                    "left_seq": left_seq,
                    "nSeqCDR3": imputed,
                    "nSeqImputedCDR3": (
                        imputed.upper()
                        if isinstance(imputed, str) and imputed != "region_not_covered"
                        else "region_not_covered"
                    ),
                    "read_name": row,
                    "pxl_row_in_fullres": chain_df.loc[row, "pxl_row_in_fullres"],
                    "pxl_col_in_fullres": chain_df.loc[row, "pxl_col_in_fullres"],
                    "umi": chain_df.loc[row, "umi"],
                    "barcode": chain_df.loc[row, "barcode"],
                    "in_tissue": chain_df.loc[row, "in_tissue"],
                }
        if rows:
            clone_df = pd.concat([clone_df, pd.DataFrame(rows).T])

    clone_df["left_len"] = clone_df["left_seq"].str.len()
    clone_df["J_len"] = clone_df["Jseq"].str.len()
    iso_df = pd.read_csv(mixcr_fr4_table, index_col=0)
    clone_df["FR4"] = clone_df["iso"].str.split("*").str[0].map(iso_df["FR4"])
    clone_df["FR4_len"] = clone_df["FR4"].str.len()
    return clone_df


def assemble_clone_sequence(
    bcr_align_df: pd.DataFrame,
    clone_name: str,
    *,
    min_max_freq: float = 0.5,
    max_gap_freq: float = 0.5,
    confident_alignment_weight: float = 20.0,
    dev: bool = False,
) -> str | None:
    """Build a weighted per-position consensus CDR3 for one clone."""
    sub_df = bcr_align_df[bcr_align_df["clone_id"] == clone_name]
    if sub_df.empty:
        return None

    cdr3_ok = sub_df[sub_df["nSeqImputedCDR3"] != "region_not_covered"]
    if cdr3_ok.empty:
        return None

    clone_dev_series = (cdr3_ok["J_len"] - cdr3_ok["cdr3_start"]).dropna()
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
        start_arr = j_len_arr[idx_valid].astype(int) - clone_dev + 1
        end_arr = start_arr + clone_cdr3_len + 1
        valid_slice = start_arr >= 0
        for i, fs, s, e in zip(
            idx_valid[valid_slice],
            full_seq_arr[idx_valid[valid_slice]],
            start_arr[valid_slice],
            end_arr[valid_slice],
        ):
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

    weights = np.where(
        sub_df["nSeqImputedCDR3"].values != "region_not_covered",
        confident_alignment_weight,
        1.0,
    )
    seqs_arr = np.vstack([list(s) for s in pad_seqs])
    base_list = np.array(["A", "T", "C", "G", "-"])
    base_stats: list[dict[str, Any]] = []
    for pos in range(seq_len):
        bases = seqs_arr[:, pos]
        counts = {base: float(np.sum(weights * (bases == base))) for base in base_list}
        total = float(np.sum(weights * (bases != "-")))
        max_base = None
        max_count = 0.0
        max_freq = 0.0
        for base in ["A", "T", "C", "G"]:
            count = counts[base]
            freq = count / total if total > 0 else 0.0
            if count > max_count or (count == max_count and freq > max_freq):
                max_base = base
                max_count = count
                max_freq = freq
        sub_stat = {f"{base}_freq": counts[base] / total if total > 0 else 0.0 for base in ["A", "T", "C", "G"]}
        sub_stat["ML_base"] = max_base if max_freq >= min_max_freq else None
        sub_stat["gap_freq"] = counts["-"] / np.sum(weights) if np.sum(weights) > 0 else 0.0
        if sub_stat["gap_freq"] >= max_gap_freq:
            sub_stat["ML_base"] = None
        base_stats.append(sub_stat)
    return "".join(b for b in (row["ML_base"] for row in base_stats) if b in {"A", "T", "C", "G"})


def build_bcr_align_merged(
    bcr_df: pd.DataFrame,
    spatial_dir: str | Path,
    *,
    mixcr_fr4_table: str | Path,
    top_chains: Iterable[str] = ("IGH", "IGK", "IGL"),
) -> pd.DataFrame:
    """Load per-sample spatial alignments and merge into one clone table."""
    spatial_dir = Path(spatial_dir)
    merged = pd.DataFrame()
    for sample in bcr_df["sample"].unique():
        align_path = spatial_dir / sample / f"{sample}.xcr.spatial.tsv"
        align_df = pd.read_csv(align_path, sep="\t", index_col=0)
        align_df.dropna(subset=["barcode"], inplace=True)
        bcr_align_df = process_data(align_df, top_chains, mixcr_fr4_table=mixcr_fr4_table)
        bcr_align_df["clone"] = bcr_align_df.index.map(bcr_df["clone"])
        bcr_align_df.dropna(subset=["clone"], inplace=True)
        bcr_align_df["full_seq"] = bcr_align_df["left_seq"] + bcr_align_df["Jseq"]
        bcr_align_df["sample"] = sample
        bcr_align_df["clone_id"] = bcr_align_df["sample"] + "_" + bcr_align_df["clone"].astype(str)
        merged = pd.concat([merged, bcr_align_df], axis=0)

    cdr3_pos_df = merged[merged["nSeqImputedCDR3"] != "region_not_covered"].apply(
        find_imputed_cdr3_positions, axis=1
    )
    merged["cdr3_start"] = cdr3_pos_df["cdr3_start"]
    merged["cdr3_end"] = cdr3_pos_df["cdr3_end"]
    merged["cdr3_start"] = merged["full_seq"].str.len() - merged["cdr3_end"]
    merged["cdr3_end"] = merged["cdr3_start"] + merged["nSeqImputedCDR3"].str.len()
    return merged


def run_cdr3_consensus(
    bcr_align_df: pd.DataFrame,
    bcr_df: pd.DataFrame,
    output_file: str | Path,
    *,
    min_max_freq: float = 0.5,
    max_gap_freq: float = 0.5,
    confident_alignment_weight: float = 20.0,
    n_workers: int = 16,
) -> pd.DataFrame:
    """Assemble per-clone CDR3 consensus sequences and write a TSV table."""
    def _process_clone(clone: str) -> tuple[str, str | None]:
        return clone, assemble_clone_sequence(
            bcr_align_df,
            clone,
            min_max_freq=min_max_freq,
            max_gap_freq=max_gap_freq,
            confident_alignment_weight=confident_alignment_weight,
        )

    clones = bcr_align_df["clone_id"].unique()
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

    bcr_df = bcr_df.copy()
    bcr_df["clone_id"] = bcr_df["sample"] + "_" + bcr_df["clone"].astype(str)
    dominant_cdr3_v = (
        bcr_df[bcr_df.nSeqImputedCDR3 != "region_not_covered"]
        .groupby("clone_id")["CDR3_v"]
        .agg(lambda x: x.value_counts().idxmax())
    )
    full_seq_df["CDR3_v"] = full_seq_df.index.map(dominant_cdr3_v)
    full_seq_df["CDR3_j"] = full_seq_df.index.str.split("_").str[1]
    full_seq_df.rename(columns={"seq_ImputedCDR3": "seq"}, inplace=True)
    ensure_dir(Path(output_file).parent)
    full_seq_df.to_csv(output_file, sep="\t")
    return full_seq_df


def calculate_sequence_similarity(sequence1: str, sequence2: str) -> float:
    """Return a local pairwise alignment score for two nucleotide sequences."""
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
    """Greedy single-linkage clustering on a symmetric similarity matrix."""
    clusters = [{i} for i in range(similarity_matrix.shape[0])]
    for i in range(similarity_matrix.shape[0]):
        for j in range(i + 1, similarity_matrix.shape[0]):
            if similarity_matrix[i, j] < threshold:
                continue
            cluster_i = cluster_j = None
            for k, cluster in enumerate(clusters):
                if i in cluster:
                    cluster_i = k
                if j in cluster:
                    cluster_j = k
                if cluster_i is not None and cluster_j is not None:
                    break
            if cluster_i == cluster_j:
                continue
            merged = clusters[cluster_i].union(clusters[cluster_j])
            if all(similarity_matrix[a, b] >= threshold for a in merged for b in merged):
                clusters[cluster_i].update(clusters[cluster_j])
                clusters.pop(cluster_j)
    return clusters


def pairwise_cdr3_similarity_v(
    seq_df: pd.DataFrame,
    *,
    multiprocess_threshold: int = 300,
    alignment_n_workers: int = 8,
    process_bar: bool = True,
    clone_family_threshold: float = 0.6,
) -> pd.DataFrame:
    """Cluster nucleotide CDR3 sequences within shared V/J combinations."""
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
                score_matrix[i, j] /= min(len(ref_cdr3_seqs[i]), len(ref_cdr3_seqs[j]))
                score_matrix[j, i] = score_matrix[i, j]
        clusters = cluster_sequences(score_matrix, clone_family_threshold)
        cluster_dict = {
            ref_cdr3_seqs[seq_idx]: f"{v_gene}_{j_gene}_{cluster_id}"
            for cluster_id, cluster in enumerate(clusters)
            for seq_idx in cluster
        }

        def _clone_family(row: pd.Series) -> str | int:
            if row["CDR3_v"] == v_gene and row["CDR3_j"] == j_gene:
                return cluster_dict.get(str(row["seq"]), -1)
            return row.get("clone_family", -1)

        sub_df["clone_family"] = sub_df.apply(_clone_family, axis=1)
        ref_df = pd.concat([ref_df, sub_df], axis=0)
    return ref_df


def translate_sequences(full_seq_df: pd.DataFrame) -> pd.DataFrame:
    """Add an amino-acid translation column ``seq_aa``."""
    out = full_seq_df.copy()
    out["seq_aa"] = out["seq"].apply(lambda x: str(Seq(x).translate()) if isinstance(x, str) else np.nan)
    return out


def _greedy_threshold_cluster(norm_score: np.ndarray, threshold: float) -> np.ndarray:
    """Single-pass greedy clustering on a normalized score matrix."""
    n = norm_score.shape[0]
    labels = np.full(n, -1, dtype=int)
    current_family = 0
    for i in range(n):
        if labels[i] != -1:
            continue
        labels[i] = current_family
        cluster_members = [i]
        changed = True
        while changed:
            changed = False
            for j in range(n):
                if labels[j] != -1:
                    continue
                for member in cluster_members:
                    if norm_score[j, member] >= threshold or norm_score[member, j] >= threshold:
                        labels[j] = current_family
                        cluster_members.append(j)
                        changed = True
                        break
        current_family += 1
    return labels


def build_pairwise_aa_scores(
    full_seq_df: pd.DataFrame,
    *,
    group_cols: list[str],
    length_range: tuple[int, int] = (0, 50),
    self_score_multiplier: float = 5.0,
) -> dict[tuple[Any, ...], pd.DataFrame]:
    """Compute BLOSUM62 pairwise score matrices grouped by chain metadata."""
    aligner = Align.PairwiseAligner(mode="global")
    aligner.substitution_matrix = substitution_matrices.load("BLOSUM62")
    pairwise_data: dict[tuple[Any, ...], pd.DataFrame] = {}
    grouped = full_seq_df.groupby(group_cols)["seq_aa"].apply(set)
    for key, aa_set in grouped.items():
        key_tuple = key if isinstance(key, tuple) else (key,)
        seqs = sorted(aa for aa in aa_set if isinstance(aa, str))
        length_groups: dict[int, list[str]] = defaultdict(list)
        for seq in seqs:
            length_groups[len(seq)].append(seq)
        for length, seqs_l in length_groups.items():
            if not (length_range[0] <= length <= length_range[1]):
                continue
            n = len(seqs_l)
            score_matrix = np.zeros((n, n))
            for i in range(n):
                for j in range(i, n):
                    if i == j:
                        score_matrix[i, j] = self_score_multiplier * length
                    else:
                        score = aligner.score(seqs_l[i], seqs_l[j])
                        score_matrix[i, j] = score
                        score_matrix[j, i] = score
            pairwise_data[key_tuple + (length,)] = pd.DataFrame(score_matrix, index=seqs_l, columns=seqs_l)
    return pairwise_data


def assign_aa_clusters(
    full_seq_df: pd.DataFrame,
    pairwise_data: dict[tuple[Any, ...], pd.DataFrame],
    *,
    length_range: tuple[int, int] = (0, 50),
    threshold: float = 4.5,
    name_fn: Any | None = None,
) -> pd.DataFrame:
    """Map amino-acid sequences to ``aa_cluster`` labels from pairwise scores."""
    if name_fn is None:
        name_fn = lambda key, length, family_id: f"{key}_{length}_{family_id}"

    clone2family: dict[str, str] = {}
    family_counter = 0
    for key, df in pairwise_data.items():
        length = key[-1]
        prefix = key[:-1]
        if not (length_range[0] <= length <= length_range[1]):
            continue
        n = len(df)
        if n <= 1:
            for clone_name in df.index:
                clone2family[clone_name] = name_fn(prefix[0] if len(prefix) == 1 else "_".join(map(str, prefix)), length, family_counter)
                family_counter += 1
            continue
        labels = _greedy_threshold_cluster(df.values / length, threshold)
        for family_id in sorted(set(labels)):
            members = [df.index[i] for i, label in enumerate(labels) if label == family_id]
            family_name = name_fn(prefix[0] if len(prefix) == 1 else "_".join(map(str, prefix)), length, family_id)
            for clone_name in members:
                clone2family[clone_name] = family_name
        for idx, label in enumerate(labels):
            if label == -1:
                clone2family[df.index[idx]] = name_fn(prefix[0] if len(prefix) == 1 else "_".join(map(str, prefix)), length, f"single_{idx}")

    out = full_seq_df.copy()
    out["aa_cluster"] = out["seq_aa"].map(lambda x: clone2family.get(x, np.nan))
    return out


def run_nt_clustering(
    full_seq_df: pd.DataFrame,
    output_file: str | Path,
    *,
    multiprocess_threshold: int = 300,
    alignment_n_workers: int = 8,
    process_bar: bool = True,
    clone_family_threshold: float = 0.6,
) -> pd.DataFrame:
    """Cluster nucleotide consensus sequences and attach ``nt_cluster`` labels."""
    cluster_df = pairwise_cdr3_similarity_v(
        full_seq_df,
        multiprocess_threshold=multiprocess_threshold,
        alignment_n_workers=alignment_n_workers,
        process_bar=process_bar,
        clone_family_threshold=clone_family_threshold,
    )
    out = full_seq_df.copy()
    out["nt_cluster"] = out.index.map(cluster_df.set_index("clone")["clone_family"])
    ensure_dir(Path(output_file).parent)
    out.to_csv(output_file, sep="\t")
    return out


def run_aa_clustering(
    full_seq_df: pd.DataFrame,
    output_file: str | Path,
    *,
    aa_threshold: float = 4.5,
    length_range: tuple[int, int] = (0, 50),
) -> pd.DataFrame:
    """Cluster translated CDR3 amino-acid sequences into ``aa_cluster`` families."""
    translated = translate_sequences(full_seq_df)
    pairwise_data = build_pairwise_aa_scores(translated, group_cols=["CDR3_j"])
    out = assign_aa_clusters(
        translated,
        pairwise_data,
        length_range=length_range,
        threshold=aa_threshold,
        name_fn=lambda j_gene, length, family_id: f"{j_gene}_{length}_{family_id}",
    )
    ensure_dir(Path(output_file).parent)
    out.to_csv(output_file, sep="\t")
    return out


def annotate_clone_metadata(
    full_seq_df: pd.DataFrame,
    bcr_df: pd.DataFrame,
    expand_df: pd.DataFrame,
    niche_df: pd.DataFrame,
    sample_map: dict[str, str],
) -> pd.DataFrame:
    """Attach patient, expansion, and niche labels to clone-family rows."""
    out = full_seq_df.copy()
    if "clone_id" not in out.columns:
        out["clone_id"] = out.index.astype(str)
    out["patient"] = out["clone_id"].str.split("_").str[0].map(sample_map).str.split("_").str[0]
    out["sample_id"] = out["clone_id"].str.split("_").str[0].map(sample_map)

    expand_df = expand_df.copy()
    expand_df["clone_id"] = expand_df["sample_id"].map(sample_map) + "_" + expand_df["clone"].astype(str)
    expand_lookup = expand_df.set_index("clone_id")
    out["expand"] = out["clone_id"].map(expand_lookup["expand"])
    out["before_count"] = out["clone_id"].map(expand_lookup["before_count"])
    out["after_count"] = out["clone_id"].map(expand_lookup["after_count"])

    niche_df = niche_df.copy()
    niche_df["clone_id"] = niche_df.index.map(
        lambda x: sample_map[x.split(",")[0]] + "_" + x.split(",")[1]
    )
    out["niche"] = out["clone_id"].map(niche_df.set_index("clone_id")["niche"])
    out["CDR3_v_gene"] = out["CDR3_v"].str.split("-").str[0]
    return out


def merge_bcr_with_families(
    bcr_df: pd.DataFrame,
    full_seq_df: pd.DataFrame,
    sample_map: dict[str, str],
) -> pd.DataFrame:
    """Join per-read BCR table with clone-family annotations."""
    bcr = bcr_df.copy()
    bcr["clone_id"] = bcr["sample"] + "_" + bcr["clone"].astype(str)
    bcr["sample_id"] = bcr["sample"].map(sample_map)
    family_df = full_seq_df.reset_index()
    if "clone" not in family_df.columns:
        family_df = family_df.rename(columns={"index": "clone"})
    family_df["clone_id"] = family_df["clone"].astype(str)
    merge_cols = [c for c in family_df.columns if c not in bcr.columns or c in {"clone_id", "clone"}]
    return bcr.merge(family_df[merge_cols], on="clone_id", how="left")


def add_um_barcode_columns(
    bcr_df_full: pd.DataFrame,
    barcode_mapping_file: str | Path,
) -> pd.DataFrame:
    """Map VisiumHD 2 µm barcodes to 8 µm and 16 µm bins."""
    out = bcr_df_full.copy()
    barcode_mappings = pd.read_parquet(barcode_mapping_file).set_index("square_002um")
    out["barcode_016um"] = out["barcode"].map(lambda x: f"{x}-1").map(barcode_mappings["square_016um"])
    out["sample_barcode_016um"] = out["sample_id"] + "," + out["barcode_016um"]
    out["barcode_008um"] = out["barcode"].map(lambda x: f"{x}-1").map(barcode_mappings["square_008um"])
    out["sample_barcode_008um"] = out["sample_id"] + "," + out["barcode_008um"]
    return out


def compute_dice_matrix(
    bcr_df_full: pd.DataFrame,
    *,
    barcode_col: str = "sample_barcode_008um",
    group_col: str = "aa_cluster",
    metric: str = "dice",
) -> pd.DataFrame:
    """Compute IGH x IGK/IGL spatial overlap (Dice or overlap proportion)."""
    clone_barcodes = bcr_df_full.groupby(group_col)[barcode_col].agg(lambda x: set(x.dropna())).to_dict()
    igh_clones = [c for c in clone_barcodes if isinstance(c, str) and "IGH" in c]
    light_clones = [c for c in clone_barcodes if isinstance(c, str) and ("IGK" in c or "IGL" in c)]
    dice_dict: dict[str, dict[str, float]] = {}
    for igh_clone in tqdm(igh_clones, desc=f"Computing {metric}"):
        dice_dict[igh_clone] = {}
        igh_barcodes = clone_barcodes[igh_clone]
        for light_clone in light_clones:
            light_barcodes = clone_barcodes[light_clone]
            inter = len(igh_barcodes.intersection(light_barcodes))
            if metric == "overlap":
                denom = len(igh_barcodes)
            else:
                denom = len(igh_barcodes.union(light_barcodes))
            dice_dict[igh_clone][light_clone] = inter / denom if denom > 0 else 0.0
    return pd.DataFrame(dice_dict)


def identify_significant_pairs(
    dice_df: pd.DataFrame,
    *,
    z_ci_multiplier: float = 1.96,
) -> pd.DataFrame:
    """Flag IGH/light pairs whose max Dice exceeds an arcsin-transformed CI."""
    rows = []
    for igh in dice_df.columns:
        col = dice_df.loc[:, igh]
        transformed = np.arcsin(np.sqrt(col))
        mean = transformed.mean()
        std = transformed.std()
        ci_95 = mean + z_ci_multiplier * std / np.sqrt(len(transformed))
        if len(col) < 2:
            continue
        max_gene = transformed.idxmax()
        max_val = transformed[max_gene]
        max_raw = col[max_gene]
        others = transformed.drop(max_gene)
        status = "none"
        if (max_val > ci_95) and (others.max() < max_val):
            status = "primary"
        elif (others.max() > ci_95) and (others.max() > max_raw / 2):
            status = "secondary"
        rows.append(
            {
                "igh": igh,
                "light": max_gene if status == "primary" else others.idxmax(),
                "status": status,
                "max_dice": max_raw,
            }
        )
    return pd.DataFrame(rows)


def build_niche_count_table(
    bcr_df_full: pd.DataFrame,
    aa_clusters: Iterable[str] | None = None,
) -> pd.DataFrame:
    """Summarize niche counts per aa_cluster and timepoint."""
    subset = bcr_df_full.dropna(subset=["aa_cluster"]).copy()
    if aa_clusters is not None:
        subset = subset[subset["aa_cluster"].isin(aa_clusters)]
    subset["timepoint"] = subset["sample_id"].str.split("_").str[1]
    niche_count_df = subset.groupby(["aa_cluster", "niche"])[["before_count", "after_count"]].sum()
    niche_count_df = niche_count_df.rename(columns={"before_count": "before", "after_count": "after"})
    return niche_count_df.swaplevel(axis=0).unstack().T.swaplevel(axis=0).fillna(0)


def run_niche_fisher_tests(
    niche_count_df: pd.DataFrame,
    *,
    before_malignant_keyword: str = "Malignant",
    after_target_niches: Iterable[str] = ("B Cell Aggregates", "TLS Like Aggregates"),
    min_table_total: int = 5,
) -> pd.DataFrame:
    """Run Fisher exact tests for malignant-before vs aggregate-after enrichment."""
    before_malignant = [col for col in niche_count_df.columns if before_malignant_keyword in col]
    after_target = list(after_target_niches)
    total_before_mal = niche_count_df.xs("before", level=1).loc[:, before_malignant].values.sum()
    total_before_other = niche_count_df.xs("before", level=1).sum(axis=1).sum() - total_before_mal
    total_after_target = niche_count_df.xs("after", level=1).loc[:, after_target].values.sum()
    total_after_other = niche_count_df.xs("after", level=1).sum(axis=1).sum() - total_after_target

    stat_results: dict[str, dict[str, Any]] = {}
    for aa_cluster in niche_count_df.index.get_level_values(0).unique():
        clone_before_mal = clone_before_other = 0
        oddsratio_before = pvalue_before = None
        if "before" in niche_count_df.loc[aa_cluster].index:
            clone_before_mal = niche_count_df.loc[(aa_cluster, "before"), before_malignant].sum()
            clone_before_other = niche_count_df.loc[(aa_cluster, "before")].sum() - clone_before_mal
            table_before = [
                [clone_before_mal, clone_before_other],
                [total_before_mal - clone_before_mal, total_before_other - clone_before_other],
            ]
            if sum(sum(table_before, [])) >= min_table_total:
                oddsratio_before, pvalue_before = fisher_exact(table_before, alternative="greater")

        clone_after_target = clone_after_other = 0
        oddsratio_after = pvalue_after = None
        if "after" in niche_count_df.loc[aa_cluster].index:
            clone_after_target = niche_count_df.loc[(aa_cluster, "after"), after_target].sum()
            clone_after_other = niche_count_df.loc[(aa_cluster, "after")].sum() - clone_after_target
            table_after = [
                [clone_after_target, clone_after_other],
                [total_after_target - clone_after_target, total_after_other - clone_after_other],
            ]
            if sum(sum(table_after, [])) >= min_table_total:
                oddsratio_after, pvalue_after = fisher_exact(table_after, alternative="greater")

        stat_results[aa_cluster] = {
            "before_malignant": clone_before_mal,
            "before_other": clone_before_other,
            "after_target": clone_after_target,
            "after_other": clone_after_other,
            "before_oddsratio": oddsratio_before,
            "before_pvalue": pvalue_before,
            "after_oddsratio": oddsratio_after,
            "after_pvalue": pvalue_after,
        }
    return pd.DataFrame(stat_results).T.sort_values(["after_pvalue", "before_pvalue"])


def get_top_aa_clusters(
    full_seq_df: pd.DataFrame,
    *,
    top_n_each: int = 5,
) -> list[str]:
    """Return the top N IGH, IGK, and IGL aa_cluster IDs by clone count."""
    counts = full_seq_df.groupby("aa_cluster").size().sort_values(ascending=False)
    igh = [i for i in counts.index if isinstance(i, str) and (i.startswith("IGHJ") or i.startswith("IGHV"))]
    igk = [i for i in counts.index if isinstance(i, str) and (i.startswith("IGKJ") or i.startswith("IGKV"))]
    igl = [i for i in counts.index if isinstance(i, str) and (i.startswith("IGLJ") or i.startswith("IGLV"))]
    top = counts.loc[igh].head(top_n_each).index.tolist()
    top += counts.loc[igk].head(top_n_each).index.tolist()
    top += counts.loc[igl].head(top_n_each).index.tolist()
    return top


def prepare_dice_points(
    dice_df: pd.DataFrame,
    bcr_df_full: pd.DataFrame,
    igh_cluster: str,
    *,
    sig_clusters: Iterable[str] | None = None,
    barcode_col: str = "sample_barcode_008um",
    exclude: Iterable[str] = (),
) -> pd.DataFrame:
    """Build a scatter-table of light-chain Dice scores for one IGH aa_cluster."""
    index = dice_df.index
    if sig_clusters is not None:
        index = index[index.isin(sig_clusters)]
    index = index[~index.isin(exclude)]
    points = dice_df.loc[index, igh_cluster].sort_values(ascending=False).reset_index()
    points.columns = ["light", igh_cluster]
    points = points.rename(columns={igh_cluster: "dice"})
    points["igh"] = igh_cluster
    points["count"] = points["light"].map(bcr_df_full.groupby("aa_cluster")[barcode_col].nunique())
    return points
