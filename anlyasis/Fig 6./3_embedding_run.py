#!/usr/bin/env python3
"""Clone PHATE embedding pipeline."""

from __future__ import annotations

from importlib import import_module

import argparse
import os
from pathlib import Path

import pandas as pd
import scanpy as sc

_mod_3_embedding = import_module("3_embedding")
compute_weighted_distance = _mod_3_embedding.compute_weighted_distance
deduplicate_smoothed_layer = _mod_3_embedding.deduplicate_smoothed_layer
ensure_dir = _mod_3_embedding.ensure_dir
export_phate_csv = _mod_3_embedding.export_phate_csv
load_phate_embedding = _mod_3_embedding.load_phate_embedding
reorder_clusters_by_distance = _mod_3_embedding.reorder_clusters_by_distance
run_phate_embedding = _mod_3_embedding.run_phate_embedding
cluster_phate = _mod_3_embedding.cluster_phate
spearman_gene_distance_correlation = _mod_3_embedding.spearman_gene_distance_correlation
top_genes_for_go = _mod_3_embedding.top_genes_for_go



# ---------------------------------------------------------------------------
# Local config (edit here). Sample IDs live only in this block.
# Argparse defaults use relative paths resolved via _resolve().
# ---------------------------------------------------------------------------
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parents[3]  # spatialbcr
EXTERNAL_DATA_ROOT = Path(os.environ.get("EXTERNAL_DATA_ROOT", "/data200T"))  # mount root; set env to override
DOWNLOAD_ROOT = Path.home() / "download"
HOME_ROOT = Path.home()


def _resolve(path: str | Path, *, root: Path | None = None) -> Path:
    """Join relative ``path`` to ``root`` (default PROJECT_ROOT). Absolute paths pass through."""
    p = Path(path)
    if p.is_absolute():
        return p
    return (root or PROJECT_ROOT) / p


def _resolve_arg_paths(args: argparse.Namespace, *, attrs: list[str] | None = None) -> argparse.Namespace:
    """Resolve relative Path attributes on ``args`` against PROJECT_ROOT / EXTERNAL_DATA_ROOT."""
    for key, val in list(vars(args).items()):
        if attrs is not None and key not in attrs:
            continue
        if isinstance(val, Path) and not val.is_absolute():
            s = str(val)
            if s.startswith(("VisiumHD/", "archimap/", "data/hd/")):
                setattr(args, key, _resolve(val, root=EXTERNAL_DATA_ROOT))
            else:
                setattr(args, key, _resolve(val))
        elif isinstance(val, list) and val and all(isinstance(x, Path) for x in val):
            new_list = []
            for x in val:
                if x.is_absolute():
                    new_list.append(x)
                else:
                    s = str(x)
                    if s.startswith(("VisiumHD/", "archimap/", "data/hd/")):
                        new_list.append(_resolve(x, root=EXTERNAL_DATA_ROOT))
                    else:
                        new_list.append(_resolve(x))
            setattr(args, key, new_list)
    return args



def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="step", required=True)

    phate = sub.add_parser("phate", help="Compute PHATE embedding from BCR h5ad.")
    phate.add_argument("--bcr-h5", type=Path, required=True)
    phate.add_argument("--output-file", type=Path, required=True)
    phate.add_argument("--n-pca", type=int, default=30)
    phate.add_argument("--knn", type=int, default=3)
    phate.add_argument("--n-clusters", type=int, default=10)

    distance = sub.add_parser("distance", help="Compute weighted sequence distance.")
    distance.add_argument("--bcr-h5", type=Path, required=True)
    distance.add_argument("--phate-csv", type=Path, required=True)
    distance.add_argument("--seq-distance-csv", type=Path, required=True)
    distance.add_argument("--output-file", type=Path, required=True)

    corr = sub.add_parser("correlation", help="Spearman correlation gene vs distance.")
    corr.add_argument("--bcr-h5", type=Path, required=True)
    corr.add_argument("--distance-file", type=Path, required=True)
    corr.add_argument("--output-file", type=Path, required=True)
    corr.add_argument("--go-head-output", type=Path, required=True)
    corr.add_argument("--go-tail-output", type=Path, required=True)
    return parser


def main() -> None:
    SAMPLE_ID = "libHD107B6.bcr"
    N_PCA = 30
    KNN = 3
    N_CLUSTERS = 10
    HIGH_DISTANCE_CLUSTERS = ["c2", "c3", "c4", "c6", "c7", "c8", "c9"]
    AGG_FACTOR = 32
    BCR_H5_DIR = _resolve('1_hd_ffpe/11_B_lymphoma/h5_files')
    FIG_DIR = _resolve('1_hd_ffpe/11_B_lymphoma/figure')

    args = _resolve_arg_paths(build_parser().parse_args())
    ensure_dir(FIG_DIR)

    if args.step == "phate":
        bcr_data = sc.read_h5ad(args.bcr_h5)
        unique_rows, inverse_indices, unique_indices = deduplicate_smoothed_layer(bcr_data)
        phate_emb = run_phate_embedding(unique_rows, n_pca=args.n_pca, knn=args.knn)
        full_phate = phate_emb[inverse_indices]
        clusters = cluster_phate(phate_emb, n_clusters=args.n_clusters)
        full_clusters = clusters[inverse_indices]
        export_phate_csv(full_phate, full_clusters, bcr_data.obs_names, args.output_file)
    elif args.step == "distance":
        bcr_data = sc.read_h5ad(args.bcr_h5)
        bcr_data = load_phate_embedding(bcr_data, args.phate_csv)
        weighted = compute_weighted_distance(bcr_data, args.seq_distance_csv)
        bcr_data.obs["weighted_distance"] = weighted
        bcr_data = reorder_clusters_by_distance(bcr_data)
        bcr_data.obs[["weighted_distance", "cluster_phate_ordered"]].to_csv(args.output_file, sep="\t")
    elif args.step == "correlation":
        bcr_data = sc.read_h5ad(args.bcr_h5)
        dist_df = pd.read_csv(args.distance_file, sep="\t", index_col=0)
        bcr_data.obs["weighted_distance"] = dist_df["weighted_distance"]
        corr_df = spearman_gene_distance_correlation(bcr_data)
        corr_df.to_csv(args.output_file, sep="\t", index=False)
        pd.Series(top_genes_for_go(corr_df, tail="head")).to_csv(args.go_head_output, sep="\t", header=False)
        pd.Series(top_genes_for_go(corr_df, tail="tail")).to_csv(args.go_tail_output, sep="\t", header=False)

    _ = (SAMPLE_ID, N_PCA, KNN, N_CLUSTERS, HIGH_DISTANCE_CLUSTERS, AGG_FACTOR, BCR_H5_DIR)


if __name__ == "__main__":
    main()
