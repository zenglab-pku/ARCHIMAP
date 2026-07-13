"""
Change log.
2025-07-29:
    - Fixed problem with similarity clustering.

2025-08-14:
    - Add new parameters to fit clone family and clone definition.

2026-05-20:
    - Add new clustering methodology.
"""

import os
import pandas as pd
import numpy as np

from Bio import pairwise2
from Bio.Seq import Seq

import argparse
from tqdm import tqdm
from multiprocessing import Pool

MIXCR_FR4_SEQ_TABLE = '/home/wpy/spatialbcr/spatial_pipeline/scripts/seqences_2.txt'
GLOBAL_MULTIPROCESS_THRESHOLD = 300
GLOBAL_PROCESS_BAR = True
GLOBAL_SIMILARITY_THRESHOLD = (0.6, 0.95, 0.95)
GLOBAL_CPU_COUNT = 30
GLOBAL_WORK_DIR = ""
SAMPLE_PREFIX = ""

def concat_spatial(
    spatial_file: str,
):
    import gc

    os.chdir(GLOBAL_WORK_DIR)

    # 1. Faster barcode_df concat
    barcode_path = f"{SAMPLE_PREFIX}.xcr.barcode.txt"
    barcode_list = [barcode_path]
    barcode1_path = f"{SAMPLE_PREFIX}_1.xcr.barcode.txt"
    if os.path.exists(barcode1_path):
        barcode_list.append(barcode1_path)
    barcode_frames = (
        pd.read_csv(path, header=None, sep='\t', names=['readname', 'barcode', 'umi'], dtype={'readname': str, 'barcode': str, 'umi': str})
        for path in barcode_list
    )
    barcode_df = pd.concat(barcode_frames, ignore_index=True)

    spatial_df = pd.read_parquet(spatial_file, columns=['barcode', 'pxl_row_in_fullres', 'pxl_col_in_fullres', 'in_tissue']) \
        if 'pxl_row_in_fullres' in pd.read_parquet(spatial_file, engine='pyarrow').columns else pd.read_parquet(spatial_file)
    if pd.api.types.is_object_dtype(spatial_df['barcode']):
        spatial_df['barcode'] = spatial_df['barcode'].str.partition('-')[0]
    else:
        spatial_df['barcode'] = spatial_df['barcode'].astype(str).str.partition('-')[0]

    merged_df = barcode_df.merge(spatial_df, on='barcode', how='left', copy=False)
    merged_df.dropna(subset=['barcode', 'pxl_row_in_fullres', 'pxl_col_in_fullres'], inplace=True)
    merged_df.set_index('readname', inplace=True)

    del barcode_df, spatial_df
    gc.collect()

    al_paths = [f"{SAMPLE_PREFIX}.alignments.tsv"]
    al1_path = f"{SAMPLE_PREFIX}_1.alignments.tsv"
    if os.path.exists(al1_path):
        al_paths.append(al1_path)
    xcr_df = pd.concat(
        [pd.read_csv(fn, sep='\t', dtype=str, low_memory=False) for fn in al_paths],
        ignore_index=True
    )
    xcr_df['__read_idx'] = xcr_df['descrsR1'].str.partition(' ')[0]
    xcr_df.set_index('__read_idx', inplace=True, drop=True)
    xcr_df.index.name = 'readname'

    output_df = merged_df.join(xcr_df, how='left', lsuffix='', rsuffix='_xcr', sort=False)
    output_df.to_csv(f"{SAMPLE_PREFIX}.xcr.spatial.tsv", sep='\t', index=True)
    return output_df

def process_data(
    input_df: pd.DataFrame,
    top_chain_list: list[str]
): 
    input_df.dropna(subset=['barcode'], inplace=True)
    input_df.drop_duplicates(subset=['barcode', 'umi'], inplace=True)

    clone_df = pd.DataFrame()
    sub_df = input_df[(~input_df['allJHitsWithScore'].isna()) & (~input_df['topChains'].isna()) & (input_df['topChains'].isin(top_chain_list))]
    for chain in top_chain_list:
        chain_df = sub_df[sub_df['topChains'] == chain]
        _df = {}
        for row in tqdm(chain_df.index, desc=chain, disable=not GLOBAL_PROCESS_BAR):
            max_score = 0
            for i, iso in enumerate(chain_df.loc[row, 'allJHitsWithScore'].split(',')):
                score = int(iso.split('(')[1].rstrip(')'))
                if score < max_score: continue
                else: max_score = score
                d_start = int(chain_df.loc[row, 'allJAlignments'].split(';')[i].split('|')[3])
                d_end = int(chain_df.loc[row, 'allJAlignments'].split(';')[i].split('|')[4])
                d = chain_df.loc[row, 'allJAlignments'].split(';')[i].split('|')[5]
                seq = chain_df.loc[row, 'targetSequences'].split(',')
                left_seq = seq[0][:d_start] if len(seq) == 1 else seq[1][:d_start]
                j_seq = seq[0][d_start:d_end] if len(seq) == 1 else seq[1][d_start:d_end]

                _df[row + '_' + str(i)] = {
                    'topChains': chain,
                    'iso': iso,
                    'J_gene': iso.split('*')[0],
                    'Jseq': j_seq,
                    'left_seq': left_seq,
                    'nSeqCDR3': sub_df.loc[row, 'nSeqImputedCDR3'],
                    'nSeqImputedCDR3': sub_df.loc[row, 'nSeqImputedCDR3'].upper() if isinstance(sub_df.loc[row, 'nSeqImputedCDR3'], str) and sub_df.loc[row, 'nSeqImputedCDR3'] != 'region_not_covered' else 'region_not_covered',
                    'read_name': row,
                    'pxl_row_in_fullres': chain_df.loc[row, 'pxl_row_in_fullres'],
                    'pxl_col_in_fullres': chain_df.loc[row, 'pxl_col_in_fullres'],
                    'umi': chain_df.loc[row, 'umi'],
                    'barcode': chain_df.loc[row, 'barcode'],
                    'in_tissue': chain_df.loc[row, 'in_tissue']
                }
        _df = pd.DataFrame(_df).T
        clone_df = pd.concat([clone_df, _df])

    clone_df['left_len'] = clone_df['left_seq'].str.len()
    clone_df['J_len'] = clone_df['Jseq'].str.len()
    
    iso_df = pd.read_csv(MIXCR_FR4_SEQ_TABLE, index_col=0)
    clone_df['FR4'] = clone_df['iso'].str.split('*').str[0].map(iso_df['FR4'])
    clone_df['FR4_len'] = clone_df['FR4'].str.len()     
    return clone_df

def calculate_sequence_similarity(
    sequence1: str,
    sequence2: str
):
    return pairwise2.align.localxs(Seq(sequence1), Seq(sequence2), -10, -0.1, score_only=True)

def process_target(
    args: tuple
):
    idx, target, ref_seqs = args
    scores = np.zeros(len(ref_seqs))
    for i, ref_seq in enumerate(ref_seqs):
        if i < idx: continue
        scores[i] = calculate_sequence_similarity(target, ref_seq)
    return idx, scores

def cluster_sequences(
    similarity_matrix: np.ndarray,
    threshold: float
):
    n = similarity_matrix.shape[0]
    clusters = [{i} for i in range(n)]
    for i in range(n):
        for j in range(i+1, n):
            if similarity_matrix[i, j] >= threshold:
                cluster_i, cluster_j = None, None
                for k, cluster in enumerate(clusters):
                    if i in cluster:
                        cluster_i = k
                    if j in cluster:
                        cluster_j = k
                    if cluster_i is not None and cluster_j is not None:
                        break
                if cluster_i != cluster_j:
                    merged_cluster = clusters[cluster_i].union(clusters[cluster_j])
                    all_pairs_valid = True

                    for seq_i in merged_cluster:
                        for seq_j in merged_cluster:
                            if not similarity_matrix[seq_i, seq_j] >= threshold:
                                all_pairs_valid = False
                                break
                        if not all_pairs_valid:
                            break
                    if all_pairs_valid:
                        clusters[cluster_i].update(clusters[cluster_j])
                        clusters.pop(cluster_j)
    return clusters

def pairwise_cdr3_similarity(
    clone_df: pd.DataFrame
):
    ref_df = pd.DataFrame()
    for chain in clone_df['J_gene'].unique():
        sub_df = clone_df[(clone_df['J_gene'] == chain) & (clone_df['nSeqImputedCDR3'] != 'region_not_covered')].copy()
        ref_cdr3_seqs = sub_df['nSeqImputedCDR3'].tolist()
        ref_cdr3_seqs = [seq for seq in set(ref_cdr3_seqs) if isinstance(seq, str)]
        score_matrix = np.zeros((len(ref_cdr3_seqs), len(ref_cdr3_seqs)))

        if len(ref_cdr3_seqs) > GLOBAL_MULTIPROCESS_THRESHOLD:
            with Pool(GLOBAL_CPU_COUNT) as p:
                results = list(tqdm(p.imap(process_target, [(idx, ref_seq, ref_cdr3_seqs) for idx, ref_seq in enumerate(ref_cdr3_seqs)]),
                                    total=len(ref_cdr3_seqs), desc=f"{chain}"))
            for idx, scores in results:
                score_matrix[idx, :] = scores
        else:
            for idx, ref_seq in enumerate(tqdm(ref_cdr3_seqs, desc=f"{chain}", disable=not GLOBAL_PROCESS_BAR)):
                idx, scores = process_target((idx, ref_seq, ref_cdr3_seqs))
                score_matrix[idx, :] = scores
        for i in range(score_matrix.shape[0]):
            for j in range(i+1, score_matrix.shape[1]):
                score_matrix[i, j] = score_matrix[i, j] / min(len(ref_cdr3_seqs[i]), len(ref_cdr3_seqs[j]))
                score_matrix[j, i] = score_matrix[i, j]
        
        clusters = cluster_sequences(score_matrix, GLOBAL_SIMILARITY_THRESHOLD[0])
        
        cluster_dict = {}
        for i, cluster in enumerate(clusters):
            for seq in cluster:
                cluster_dict[ref_cdr3_seqs[seq]] = chain + '_' + str(i)
        
        def get_clone_idx(row):
            return cluster_dict.get(str(row['nSeqImputedCDR3']), -1)
        sub_df['clone'] = sub_df.apply(get_clone_idx, axis=1)
        ref_df = pd.concat([ref_df, sub_df], axis=0)
    return ref_df

def pairwise_referenced_similarity(
    clone_df: pd.DataFrame,
    ref_df: pd.DataFrame
):
    partial_df = pd.DataFrame()
    for chain in ref_df['J_gene'].unique():
        ref_seqs = clone_df[(clone_df['J_gene'] == chain) & (clone_df['nSeqImputedCDR3'] != 'region_not_covered')][['left_seq', 'Jseq']].astype(str).sum(axis=1).tolist()
        ref_seqs = list(set(ref_seqs))

        sub_df = clone_df[(clone_df['J_gene'] == chain) & (clone_df['nSeqImputedCDR3'] == 'region_not_covered') & \
                          (clone_df['left_len'] + clone_df['J_len'] >= clone_df['FR4_len'] + 10) & (clone_df['J_len'] >= clone_df['FR4_len'] - 1)].copy()
        if sub_df.empty: continue
        
        non_seqs = sub_df[['left_seq', 'Jseq']].astype(str).sum(axis=1).tolist()
        non_seqs = list(set(non_seqs))
        score_matrix = np.zeros((len(ref_seqs), len(non_seqs)))
        
        if len(non_seqs) > GLOBAL_MULTIPROCESS_THRESHOLD:
            with Pool(GLOBAL_CPU_COUNT) as p:
                results = list(tqdm(p.imap(process_target, [(idx, ref_seq, non_seqs) for idx, ref_seq in enumerate(ref_seqs)]),
                                    total=len(ref_seqs), desc=f"{chain}"))
            for idx, scores in results:
                score_matrix[idx, :] = scores
        else:
            for idx, ref_seq in enumerate(tqdm(ref_seqs, desc=f"{chain}", disable=not GLOBAL_PROCESS_BAR)):
                idx, scores = process_target((idx, ref_seq, non_seqs))
                score_matrix[idx, :] = scores
        
        for i in range(score_matrix.shape[0]):
            for j in range(score_matrix.shape[1]):
                score_matrix[i, j] = score_matrix[i, j] / min(len(ref_seqs[i]), len(non_seqs[j]))
        
        # To reduce memory usage, compute max and argmax column-by-column
        max_scores = []
        max_indices = []
        for j in range(score_matrix.shape[1]):
            col = score_matrix[:, j]
            max_idx = np.argmax(col)
            max_val = col[max_idx]
            max_scores.append(max_val)
            max_indices.append(max_idx)
        max_scores = np.array(max_scores)
        max_indices = np.array(max_indices)
        valid_mask = max_scores > GLOBAL_SIMILARITY_THRESHOLD[1]
        cluster_df = pd.DataFrame({
            'seq': non_seqs,
            'valid': valid_mask,
            'max_idx': max_indices
        })
        cluster_df.loc[cluster_df['valid'], 'clone_seq'] = cluster_df['max_idx'].map(lambda x: ref_seqs[x])
        cluster_df.loc[~cluster_df['valid'], 'clone_seq'] = '-1'
        cluster_df.set_index('seq', inplace=True)
        
        map_df = pd.concat([ref_df[(ref_df['J_gene'] == chain) & (ref_df['nSeqImputedCDR3'] != 'region_not_covered')][['left_seq', 'Jseq']].astype(str).sum(axis=1),
                            ref_df[(ref_df['J_gene'] == chain) & (ref_df['nSeqImputedCDR3'] != 'region_not_covered')]['clone']], axis=1).drop_duplicates(subset=0).set_index(0)
        sub_df['clone'] = sub_df[['left_seq', 'Jseq']].astype(str).sum(axis=1).map(cluster_df['clone_seq']).map(map_df['clone'])
        partial_df = pd.concat([partial_df, sub_df], axis=0)
    return partial_df

def pairwise_partial_similarity(
    clone_df: pd.DataFrame
):
    partial_df = pd.DataFrame()
    for chain in clone_df['J_gene'].unique():
        sub_df = clone_df[(clone_df['J_gene'] == chain) & (clone_df['left_len'] + clone_df['J_len'] >= clone_df['FR4_len'] + 10) & (clone_df['J_len'] >= clone_df['FR4_len'] - 1)].copy()
        if sub_df.empty: continue
        
        all_seqs = sub_df[['left_seq', 'Jseq']].astype(str).sum(axis=1).tolist()
        all_seqs = list(set(all_seqs))

        score_matrix = np.zeros((len(all_seqs), len(all_seqs)))
        if len(all_seqs) > GLOBAL_MULTIPROCESS_THRESHOLD:
            with Pool(GLOBAL_CPU_COUNT) as p:
                results = list(tqdm(p.imap(process_target, [(idx, target, all_seqs) for idx, target in enumerate(all_seqs)]),
                                  total=len(all_seqs), desc=f"{chain}"))
            for idx, scores in results:
                score_matrix[idx, :] = scores
        else:
            for idx, target in enumerate(tqdm(all_seqs, desc=f"{chain}", disable=not GLOBAL_PROCESS_BAR)):
                idx, scores = process_target((idx, target, all_seqs))
                score_matrix[idx, :] = scores

        for i in range(score_matrix.shape[0]):
            for j in range(i+1, score_matrix.shape[1]):
                score_matrix[i, j] = score_matrix[i, j] / min(len(all_seqs[i]), len(all_seqs[j]))
                score_matrix[j, i] = score_matrix[i, j]

        clusters = cluster_sequences(score_matrix, GLOBAL_SIMILARITY_THRESHOLD[2])
        
        cluster_dict = {}
        for i, cluster in enumerate(clusters):
            for seq in cluster:
                cluster_dict[all_seqs[seq]] = chain + '_' + str(i)
        
        def get_clone_idx(row):
            return cluster_dict.get(str(row['left_seq'] + row['Jseq']), -1)
        
        sub_df.loc[:, 'clone'] = sub_df.apply(get_clone_idx, axis=1)
        partial_df = pd.concat([partial_df, sub_df], axis=0)
    return partial_df

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--global_work_dir", type=str, required=True)
    parser.add_argument("--sample_prefix", type=str, required=True)
    parser.add_argument("--spatial_file", type=str, required=True)
    parser.add_argument("--similarity_threshold", type=tuple, default=(0.95, 0.95, 0.95), help="Similarity (BCR CDR3, BCR Referenced, TCR partial) threshold")
    parser.add_argument("--cpu_count", type=int, default=30, help="CPU count for multiprocessing")
    parser.add_argument("--multiprocess_threshold", type=int, default=300, help=">= N sequences for multiprocessing")
    parser.add_argument("--process_bar", type=bool, default=False, help="Whether to show process bar")
    args = parser.parse_args()

    GLOBAL_WORK_DIR = args.global_work_dir
    SAMPLE_PREFIX = args.sample_prefix
    GLOBAL_CPU_COUNT = args.cpu_count
    GLOBAL_MULTIPROCESS_THRESHOLD = args.multiprocess_threshold
    GLOBAL_PROCESS_BAR = args.process_bar
    GLOBAL_SIMILARITY_THRESHOLD = args.similarity_threshold

    input_df = concat_spatial(args.spatial_file)
    input_df.to_csv(os.path.join(GLOBAL_WORK_DIR, f"{SAMPLE_PREFIX}.xcr.spatial.tsv"), sep='\t')
    input_df = pd.read_csv(os.path.join(GLOBAL_WORK_DIR, f"{SAMPLE_PREFIX}.xcr.spatial.tsv"), sep='\t', index_col=0)

    # BCR
    bcr_clone_df = process_data(input_df, ['IGH', 'IGK', 'IGL'])
    bcr_full_clone_df = pairwise_cdr3_similarity(bcr_clone_df)
    bcr_partial_clone_df = pairwise_referenced_similarity(bcr_clone_df, bcr_full_clone_df)

    print(bcr_full_clone_df.head())
    print(bcr_partial_clone_df.head())

    bcr_full_clone_df['CDR3_v'] = bcr_full_clone_df['read_name'].map(input_df['allVHitsWithScore']).str.split('*').str[0]
    bcr_partial_clone_df['CDR3_v'] = bcr_partial_clone_df['clone'].map(bcr_full_clone_df[['clone', 'CDR3_v']].set_index('clone').to_dict()['CDR3_v'])

    bcr_merge_df = pd.concat([bcr_full_clone_df, bcr_partial_clone_df], axis=0).dropna(subset=['clone'])
    bcr_merge_df.to_csv(os.path.join(GLOBAL_WORK_DIR, f"{SAMPLE_PREFIX}.redo.bcr.clone.tsv"), sep='\t')

    # TCR
    tcr_clone_df = process_data(input_df, ['TRA', 'TRB', 'TRD', 'TRG'])
    tcr_partial_clone_df = pairwise_partial_similarity(tcr_clone_df)
    tcr_partial_clone_df.to_csv(os.path.join(GLOBAL_WORK_DIR, f"{SAMPLE_PREFIX}.redo.tcr.clone.tsv"), sep='\t')
