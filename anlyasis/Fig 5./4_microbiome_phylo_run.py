#!/usr/bin/env python3
"""Microbiome phylogeny and FAPROTAX pipeline for Figure 5.
"""

from __future__ import annotations

from importlib import import_module

import argparse
import os
from pathlib import Path

_mod_4_microbiome_phylo = import_module("4_microbiome_phylo")
attach_taxonomy_to_wide = _mod_4_microbiome_phylo.attach_taxonomy_to_wide
build_genus_enrichment_sets = _mod_4_microbiome_phylo.build_genus_enrichment_sets
build_region_count_table = _mod_4_microbiome_phylo.build_region_count_table
ensure_dir = _mod_4_microbiome_phylo.ensure_dir
load_chi2_results = _mod_4_microbiome_phylo.load_chi2_results
load_merged_micro_cluster = _mod_4_microbiome_phylo.load_merged_micro_cluster
load_micro_data = _mod_4_microbiome_phylo.load_micro_data
load_taxonomy_table = _mod_4_microbiome_phylo.load_taxonomy_table
prepare_micro_data = _mod_4_microbiome_phylo.prepare_micro_data
prepare_spatial_scatter_df = _mod_4_microbiome_phylo.prepare_spatial_scatter_df
run_faprotax_collapse = _mod_4_microbiome_phylo.run_faprotax_collapse
run_phylo_distance_analysis = _mod_4_microbiome_phylo.run_phylo_distance_analysis
save_phylo_distance_matrix = _mod_4_microbiome_phylo.save_phylo_distance_matrix
subset_distance_matrix = _mod_4_microbiome_phylo.subset_distance_matrix
write_faprotax_input = _mod_4_microbiome_phylo.write_faprotax_input
_mod_4_microbiome_phylo_plot = import_module("4_microbiome_phylo_plot")
spatial_scatter = _mod_4_microbiome_phylo_plot.spatial_scatter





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

    phylo = sub.add_parser("phylo-dist", help="Compute genus phylogenetic distance matrix.")
    phylo.add_argument("--micro-cluster-file", type=Path, required=True)
    phylo.add_argument("--taxonomy-file", type=Path, required=True)
    phylo.add_argument("--output-file", type=Path, required=True)
    phylo.add_argument("--min-count", type=int, default=100)

    faprotax = sub.add_parser("faprotax-prep", help="Build FAPROTAX input count table.")
    faprotax.add_argument("--micro-h5ad", type=Path, required=True)
    faprotax.add_argument("--taxonomy-file", type=Path, required=True)
    faprotax.add_argument("--output-file", type=Path, required=True)
    faprotax.add_argument("--top-n", type=int, default=200)

    collapse = sub.add_parser("faprotax-run", help="Run FAPROTAX collapse_table.py.")
    collapse.add_argument("--input-file", type=Path, required=True)
    collapse.add_argument("--output-file", type=Path, required=True)
    collapse.add_argument("--groups-file", type=Path, required=True)
    collapse.add_argument("--report-file", type=Path, required=True)
    collapse.add_argument("--collapse-script", type=Path, required=True)
    collapse.add_argument("--conda-env", default="scanpy")

    spatial = sub.add_parser("spatial-scatter", help="Plot chi-square enriched genera spatially.")
    spatial.add_argument("--micro-cluster-file", type=Path, required=True)
    spatial.add_argument("--chi2-file", type=Path, required=True)
    spatial.add_argument("--output-file", type=Path, required=True)
    spatial.add_argument("--sig-pvalue", type=float, default=1e-30)

    all_parser = sub.add_parser("all", help="Run phylo distance, FAPROTAX prep, and spatial plot.")
    all_parser.add_argument("--skip-faprotax-run", action="store_true")
    return parser


def main() -> None:
    work_dir = _resolve('1_hd_ffpe/13_PD1')
    taxonomy_file = _resolve('spatial_pipeline/data/kraken_bac_fungi/kraken_silva/data/tax_slv_ssu_138.1.txt')
    micro_cluster_file = work_dir / "data/pd1_merged.micro.cluster.tsv"
    chi2_file = work_dir / "data/chi2_results_df.txt"
    micro_h5ad = work_dir / "h5_files/micro_data.h5ad"
    temp_dir = work_dir / "_temp"
    data_dir = work_dir / "data"
    figures_dir = work_dir / "figures/Fig 5."
    faprotax_script = _resolve('FAPROTAX_1.2.12/collapse_table.py', root=DOWNLOAD_ROOT)
    faprotax_groups = _resolve('FAPROTAX_1.2.12/FAPROTAX.txt', root=DOWNLOAD_ROOT)
    min_genus_count = 100
    top_microbes = 200
    sig_pvalue = 1e-30
    conda_env = "scanpy"

    args = _resolve_arg_paths(build_parser().parse_args())
    ensure_dir(temp_dir)
    ensure_dir(figures_dir)

    if args.step == "phylo-dist":
        result = run_phylo_distance_analysis(
            args.micro_cluster_file,
            args.taxonomy_file,
            min_count=args.min_count,
        )
        save_phylo_distance_matrix(result.dist_df, args.output_file)
    elif args.step == "faprotax-prep":
        micro_data = load_micro_data(args.micro_h5ad)
        _subset, count_df = prepare_micro_data(micro_data, top_n=args.top_n)
        wide_df = build_region_count_table(count_df)
        tax_df = load_taxonomy_table(args.taxonomy_file)
        wide_df = attach_taxonomy_to_wide(wide_df, tax_df)
        write_faprotax_input(wide_df, args.output_file)
    elif args.step == "faprotax-run":
        run_faprotax_collapse(
            input_file=args.input_file,
            output_file=args.output_file,
            groups_file=args.groups_file,
            report_file=args.report_file,
            collapse_script=args.collapse_script,
            conda_env=args.conda_env,
        )
    elif args.step == "spatial-scatter":
        micro_df = load_merged_micro_cluster(args.micro_cluster_file)
        chi2_df = load_chi2_results(args.chi2_file)
        enrichment = build_genus_enrichment_sets(chi2_df, sig_pvalue=args.sig_pvalue)
        scatter_df = prepare_spatial_scatter_df(micro_df, enrichment)
        spatial_scatter(
            scatter_df,
            title="Chi-square enriched microbiome genera",
            output_file=args.output_file,
        )
    elif args.step == "all":
        phylo_output = temp_dir / "pd1_merged.micro.phylo.dist.tsv"
        faprotax_input = data_dir / "chi2_count.txt"
        faprotax_output = data_dir / "chi2_count_collapsed.txt"
        faprotax_report = data_dir / "microbiome_tumor_faprotax_report.txt"
        spatial_output = figures_dir / "5_spatial_scatter_microbiome_phylo_enrichment.pdf"

        result = run_phylo_distance_analysis(
            micro_cluster_file,
            taxonomy_file,
            min_count=min_genus_count,
        )
        save_phylo_distance_matrix(result.dist_df, phylo_output)

        chi2_df = load_chi2_results(chi2_file)
        enrichment = build_genus_enrichment_sets(chi2_df, sig_pvalue=sig_pvalue)
        _ = subset_distance_matrix(result.dist_df, chi2_df["genus"])

        micro_data = load_micro_data(micro_h5ad)
        _subset, count_df = prepare_micro_data(micro_data, top_n=top_microbes)
        wide_df = build_region_count_table(count_df)
        tax_df = load_taxonomy_table(taxonomy_file)
        wide_df = attach_taxonomy_to_wide(wide_df, tax_df)
        write_faprotax_input(wide_df, faprotax_input)

        if not args.skip_faprotax_run:
            run_faprotax_collapse(
                input_file=faprotax_input,
                output_file=faprotax_output,
                groups_file=faprotax_groups,
                report_file=faprotax_report,
                collapse_script=faprotax_script,
                conda_env=conda_env,
            )

        micro_df = load_merged_micro_cluster(micro_cluster_file)
        scatter_df = prepare_spatial_scatter_df(micro_df, enrichment)
        spatial_scatter(
            scatter_df,
            title="Chi-square enriched microbiome genera",
            output_file=spatial_output,
        )

    _ = SCRIPT_DIR


if __name__ == "__main__":
    main()
