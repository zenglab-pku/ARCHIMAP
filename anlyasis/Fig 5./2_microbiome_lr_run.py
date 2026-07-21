#!/usr/bin/env python3
"""Microbiome ligand–receptor pipeline for Figure 5.

Stages:
  prepare      – score markers, microbiome interaction labels
  lr-corr      – Pearson LR correlations per sample/cluster
  compare      – responder vs non-responder tests
  spatial-lr   – spatially weighted LR correlations
  plot         – render Fig 5 LR scatter panel
"""

from __future__ import annotations

from importlib import import_module

import argparse
import os
from pathlib import Path

import pandas as pd

_mod_2_microbiome_lr = import_module("2_microbiome_lr")
B_MARKERS = _mod_2_microbiome_lr.B_MARKERS
T_MARKERS = _mod_2_microbiome_lr.T_MARKERS
add_interaction_group = _mod_2_microbiome_lr.add_interaction_group
add_micro_barcode = _mod_2_microbiome_lr.add_micro_barcode
assign_cell_masks = _mod_2_microbiome_lr.assign_cell_masks
assign_microbiome_interactions = _mod_2_microbiome_lr.assign_microbiome_interactions
build_lr_plot_table = _mod_2_microbiome_lr.build_lr_plot_table
compute_lr_correlations = _mod_2_microbiome_lr.compute_lr_correlations
compute_spatial_lr_correlations = _mod_2_microbiome_lr.compute_spatial_lr_correlations
ensure_dir = _mod_2_microbiome_lr.ensure_dir
group_lr_by_sample = _mod_2_microbiome_lr.group_lr_by_sample
load_lr_network = _mod_2_microbiome_lr.load_lr_network
load_mdata = _mod_2_microbiome_lr.load_mdata
load_micro_data = _mod_2_microbiome_lr.load_micro_data
load_microbe_groups = _mod_2_microbiome_lr.load_microbe_groups
prepare_filtered_lr_df = _mod_2_microbiome_lr.prepare_filtered_lr_df
run_response_lr_comparison = _mod_2_microbiome_lr.run_response_lr_comparison
run_wilcoxon_lr_tests = _mod_2_microbiome_lr.run_wilcoxon_lr_tests
score_marker_sets = _mod_2_microbiome_lr.score_marker_sets
_mod_2_microbiome_lr_plot = import_module("2_microbiome_lr_plot")
plot_lr_response_scatter = _mod_2_microbiome_lr_plot.plot_lr_response_scatter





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



def cmd_prepare(args: argparse.Namespace) -> None:
    mdata = load_mdata(args.mdata_h5)
    micro_data = load_micro_data(args.micro_h5)
    pos_micros, neg_micros = load_microbe_groups(args.coef_file)

    mdata = score_marker_sets(mdata, T_MARKERS)
    mdata = score_marker_sets(mdata, B_MARKERS)
    mdata = add_micro_barcode(mdata)
    mdata = assign_cell_masks(mdata)
    mdata = assign_microbiome_interactions(mdata, micro_data, pos_micros, neg_micros)

    ensure_dir(args.output_dir)
    mdata.write(args.output_dir / "mdata_microbiome_lr.h5ad")
    pd.Series(pos_micros, name="taxon").to_csv(args.output_dir / "pos_microbes.csv", index=False)
    pd.Series(neg_micros, name="taxon").to_csv(args.output_dir / "neg_microbes.csv", index=False)
    print(f"Prepared AnnData -> {args.output_dir / 'mdata_microbiome_lr.h5ad'}")


def cmd_lr_corr(args: argparse.Namespace) -> None:
    mdata = load_mdata(args.mdata_h5)
    lr_network = load_lr_network(args.lr_network_file, mdata.var_names)
    lr_df = compute_lr_correlations(
        mdata,
        lr_network,
        max_workers=args.max_workers,
    )
    ensure_dir(args.lr_corr_file.parent)
    lr_df.fillna(0).to_csv(args.lr_corr_file, index=False)
    print(f"Wrote LR correlations -> {args.lr_corr_file}")


def cmd_compare(args: argparse.Namespace) -> None:
    lr_df = pd.read_csv(args.lr_corr_file)
    filtered_df = prepare_filtered_lr_df(lr_df)
    clusters = sorted({col.split(",")[1] for col in filtered_df.columns})

    pval_df, l2fc_df, mean_df = run_response_lr_comparison(filtered_df, clusters)
    plot_df = build_lr_plot_table(pval_df, l2fc_df, mean_df)

    ensure_dir(args.plot_table_file.parent)
    plot_df.drop(columns=["cluster_y"], errors="ignore").to_csv(args.plot_table_file, index=False)
    pval_df.to_csv(args.output_dir / "lr_response_pval.tsv", sep="\t")
    l2fc_df.to_csv(args.output_dir / "lr_response_l2fc.tsv", sep="\t")
    mean_df.to_csv(args.output_dir / "lr_response_mean.tsv", sep="\t")
    print(f"Wrote comparison tables -> {args.output_dir}")


def cmd_wilcoxon(args: argparse.Namespace) -> None:
    lr_df = pd.read_csv(args.lr_corr_file)
    filtered_df = prepare_filtered_lr_df(lr_df)
    mean_df_grouped = group_lr_by_sample(filtered_df)
    clusters = sorted({col.split(",")[1] for col in filtered_df.columns})
    wilcoxon_df = run_wilcoxon_lr_tests(filtered_df, mean_df_grouped, clusters)
    ensure_dir(args.wilcoxon_file.parent)
    wilcoxon_df.to_csv(args.wilcoxon_file, sep="\t")
    print(f"Wrote Wilcoxon p-values -> {args.wilcoxon_file}")


def cmd_spatial_lr(args: argparse.Namespace) -> None:
    mdata = load_mdata(args.mdata_h5)
    lr_network = load_lr_network(args.lr_network_file, mdata.var_names)
    corr_df = compute_spatial_lr_correlations(
        mdata,
        lr_network,
        cluster_name=args.spatial_cluster,
        l=args.spatial_bandwidth,
        cut_off=args.spatial_cutoff,
        max_workers=args.max_workers,
    )
    ensure_dir(args.spatial_lr_file.parent)
    corr_df.to_csv(args.spatial_lr_file, index=False)
    print(f"Wrote spatial LR correlations -> {args.spatial_lr_file}")


def cmd_plot(args: argparse.Namespace) -> None:
    plot_df = pd.read_csv(args.plot_table_file)
    ensure_dir(args.figure_dir)
    plot_lr_response_scatter(
        plot_df,
        args.figure_dir / "5_scatter_ligand_receptor_cluster_response_vs_non-response.pdf",
    )
    print(f"Figure written -> {args.figure_dir}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    prepare = sub.add_parser("prepare", help="Score markers and assign microbiome interaction labels.")
    prepare.add_argument("--mdata-h5", type=Path, required=True)
    prepare.add_argument("--micro-h5", type=Path, required=True)
    prepare.add_argument("--coef-file", type=Path, required=True)
    prepare.add_argument("--output-dir", type=Path, required=True)
    prepare.set_defaults(func=cmd_prepare)

    lr_corr = sub.add_parser("lr-corr", help="Compute Pearson LR correlations per sample/cluster.")
    lr_corr.add_argument("--mdata-h5", type=Path, required=True)
    lr_corr.add_argument("--lr-network-file", type=Path, required=True)
    lr_corr.add_argument("--lr-corr-file", type=Path, required=True)
    lr_corr.add_argument("--max-workers", type=int, default=8)
    lr_corr.set_defaults(func=cmd_lr_corr)

    compare = sub.add_parser("compare", help="Responder vs non-responder LR comparison.")
    compare.add_argument("--lr-corr-file", type=Path, required=True)
    compare.add_argument("--output-dir", type=Path, required=True)
    compare.add_argument("--plot-table-file", type=Path, required=True)
    compare.set_defaults(func=cmd_compare)

    wilcoxon_cmd = sub.add_parser("wilcoxon", help="Wilcoxon tests per cluster.")
    wilcoxon_cmd.add_argument("--lr-corr-file", type=Path, required=True)
    wilcoxon_cmd.add_argument("--wilcoxon-file", type=Path, required=True)
    wilcoxon_cmd.set_defaults(func=cmd_wilcoxon)

    spatial = sub.add_parser("spatial-lr", help="Spatially weighted LR correlations.")
    spatial.add_argument("--mdata-h5", type=Path, required=True)
    spatial.add_argument("--lr-network-file", type=Path, required=True)
    spatial.add_argument("--spatial-lr-file", type=Path, required=True)
    spatial.add_argument("--spatial-cluster", default="Microbial Response Malignant")
    spatial.add_argument("--spatial-bandwidth", type=float, default=1e3)
    spatial.add_argument("--spatial-cutoff", type=float, default=0.0)
    spatial.add_argument("--max-workers", type=int, default=30)
    spatial.set_defaults(func=cmd_spatial_lr)

    plot_cmd = sub.add_parser("plot", help="Render Fig 5 LR scatter panel.")
    plot_cmd.add_argument("--plot-table-file", type=Path, required=True)
    plot_cmd.add_argument("--figure-dir", type=Path, required=True)
    plot_cmd.set_defaults(func=cmd_plot)

    return parser


def main() -> None:
    PD1_ROOT = _resolve('1_hd_ffpe/13_PD1')
    H5_DIR = PD1_ROOT / "h5_files"
    DATA_DIR = PD1_ROOT / "data"
    TEMP_DIR = PD1_ROOT / "_temp"
    FIGURE_DIR = PD1_ROOT / "figures/Fig 5."
    TLS_DATA = _resolve('1_hd_ffpe/10_TLS/data')

    MDATA_H5 = H5_DIR / "pd1_merged_clustered_cleaned.h5"
    MICRO_H5 = H5_DIR / "micro_data.h5ad"
    COEF_FILE = DATA_DIR / "microbe_coef_before.csv"
    LR_NETWORK_FILE = TLS_DATA / "lr_network_nichenet.csv"
    LR_CORR_FILE = DATA_DIR / "ligand_receptor_cluster_corr.csv"
    PLOT_TABLE_FILE = TEMP_DIR / "microbiome_ligand_receptor_cluster_response_vs_non-response.csv"
    WILCOXON_FILE = TEMP_DIR / "microbiome_lr_wilcoxon.tsv"
    SPATIAL_LR_FILE = TEMP_DIR / "microbiome_spatial_lr_corr.csv"
    OUTPUT_DIR = TEMP_DIR / "microbiome_lr"
    SPATIAL_CLUSTER = "Microbial Response Malignant"
    MAX_WORKERS = 8
    SPATIAL_BANDWIDTH = 1e3
    SPATIAL_CUTOFF = 0.0

    parser = build_parser()
    for sub in parser._subparsers._actions[0].choices.values():  # type: ignore[attr-defined]
        sub.set_defaults(
            mdata_h5=MDATA_H5,
            micro_h5=MICRO_H5,
            coef_file=COEF_FILE,
            lr_network_file=LR_NETWORK_FILE,
            lr_corr_file=LR_CORR_FILE,
            plot_table_file=PLOT_TABLE_FILE,
            wilcoxon_file=WILCOXON_FILE,
            spatial_lr_file=SPATIAL_LR_FILE,
            output_dir=OUTPUT_DIR,
            figure_dir=FIGURE_DIR,
            max_workers=MAX_WORKERS,
            spatial_cluster=SPATIAL_CLUSTER,
            spatial_bandwidth=SPATIAL_BANDWIDTH,
            spatial_cutoff=SPATIAL_CUTOFF,
        )

    args = _resolve_arg_paths(parser.parse_args())
    args.func(args)


if __name__ == "__main__":
    main()
