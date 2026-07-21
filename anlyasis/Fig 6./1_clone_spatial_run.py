#!/usr/bin/env python3
"""Clone spatial overlay and TCR phenotype pipeline."""

from __future__ import annotations

from importlib import import_module

import argparse
import os
from pathlib import Path

import pandas as pd
import scanpy as sc

_mod_1_clone_spatial = import_module("1_clone_spatial")
aggregate_cluster_bcr_counts = _mod_1_clone_spatial.aggregate_cluster_bcr_counts
attach_pixel_coords = _mod_1_clone_spatial.attach_pixel_coords
attach_resolution_barcode = _mod_1_clone_spatial.attach_resolution_barcode
compare_cd38_lymphoma_normal = _mod_1_clone_spatial.compare_cd38_lymphoma_normal
ensure_dir = _mod_1_clone_spatial.ensure_dir
extract_gene_expression = _mod_1_clone_spatial.extract_gene_expression
fisher_tcr_enrichment = _mod_1_clone_spatial.fisher_tcr_enrichment
label_cluster = _mod_1_clone_spatial.label_cluster
label_lymphoma_normal = _mod_1_clone_spatial.label_lymphoma_normal
load_bcr_table = _mod_1_clone_spatial.load_bcr_table
load_spatial_positions = _mod_1_clone_spatial.load_spatial_positions
load_tcr_table = _mod_1_clone_spatial.load_tcr_table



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

    prepare = sub.add_parser("prepare-bcr", help="Build BCR spatial overlay table.")
    prepare.add_argument("--bcr-file", type=Path, required=True)
    prepare.add_argument("--spatial-parquet", type=Path, required=True)
    prepare.add_argument("--barcode-mapping", type=Path, required=True)
    prepare.add_argument("--clustered-h5", type=Path, required=True)
    prepare.add_argument("--sample", required=True)
    prepare.add_argument("--lymphoma-clones", nargs="+", required=True)
    prepare.add_argument("--output-file", type=Path, required=True)

    cd38 = sub.add_parser("cd38-compare", help="Compare CD38 between Lymphoma and Normal.")
    cd38.add_argument("--plot-file", type=Path, required=True)
    cd38.add_argument("--clustered-h5", type=Path, required=True)
    cd38.add_argument("--sample", required=True)
    cd38.add_argument("--stats-output", type=Path, required=True)

    tcr = sub.add_parser("tcr-enrichment", help="Fisher enrichment of TCR clones in malignant clusters.")
    tcr.add_argument("--tcr-file", type=Path, required=True)
    tcr.add_argument("--spatial-parquet", type=Path, required=True)
    tcr.add_argument("--barcode-mapping", type=Path, required=True)
    tcr.add_argument("--clustered-h5", type=Path, required=True)
    tcr.add_argument("--sample", required=True)
    tcr.add_argument("--malignant-clusters", nargs="+", default=["N3", "N4"])
    tcr.add_argument("--output-file", type=Path, required=True)
    return parser


def main() -> None:
    SAMPLE = "libHD107B6"
    LYMPHOMA_CLONES = ["IGHV3-21_IGHJ4_0", "IGLV1-36_IGLJ2_0"]
    MALIGNANT_CLUSTERS = ["N3", "N4"]
    CLUSTERED_H5 = _resolve('1_hd_ffpe/11_B_lymphoma/h5_files/b_lymphoma_5_clustered.h5')
    SPACERANGER_ROOT = _resolve('VisiumHD/hd_spacseq/haorui/new_spaceranger_out', root=EXTERNAL_DATA_ROOT)
    FIG_DIR = _resolve('1_hd_ffpe/11_B_lymphoma/figure')

    args = _resolve_arg_paths(build_parser().parse_args())
    ensure_dir(FIG_DIR)

    if args.step == "prepare-bcr":
        bcr_df = load_bcr_table(args.bcr_file)
        spatial_df = load_spatial_positions(args.spatial_parquet)
        mapping = pd.read_parquet(args.barcode_mapping)
        adata = sc.read_h5ad(args.clustered_h5)
        plot_df = attach_pixel_coords(bcr_df, spatial_df)
        plot_df = attach_resolution_barcode(plot_df, mapping)
        plot_df = label_lymphoma_normal(plot_df, args.lymphoma_clones)
        plot_df = label_cluster(plot_df, adata, args.sample)
        plot_df.to_csv(args.output_file, sep="\t", index=False)
    elif args.step == "cd38-compare":
        plot_df = pd.read_csv(args.plot_file, sep="\t")
        adata = sc.read_h5ad(args.clustered_h5)
        cd38 = extract_gene_expression(adata, "CD38", sample=args.sample)
        plot_df["CD38"] = plot_df["square_016um"].map(cd38)
        stat, pval = compare_cd38_lymphoma_normal(plot_df)
        counts = aggregate_cluster_bcr_counts(plot_df)
        pd.DataFrame({"statistic": [stat], "p_value": [pval]}).to_csv(args.stats_output, sep="\t", index=False)
        counts.to_csv(args.stats_output.with_suffix(".cluster_counts.tsv"), sep="\t", index=False)
    elif args.step == "tcr-enrichment":
        tcr_df = load_tcr_table(args.tcr_file)
        spatial_df = load_spatial_positions(args.spatial_parquet)
        mapping = pd.read_parquet(args.barcode_mapping)
        adata = sc.read_h5ad(args.clustered_h5)
        tcr_df = attach_pixel_coords(tcr_df, spatial_df)
        tcr_df = attach_resolution_barcode(tcr_df, mapping)
        tcr_df = label_cluster(tcr_df, adata, args.sample)
        enrich = fisher_tcr_enrichment(tcr_df, args.malignant_clusters)
        enrich.to_csv(args.output_file, sep="\t", index=False)

    _ = (SAMPLE, LYMPHOMA_CLONES, MALIGNANT_CLUSTERS, CLUSTERED_H5, SPACERANGER_ROOT)


if __name__ == "__main__":
    main()
