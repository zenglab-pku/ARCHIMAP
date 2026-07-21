#!/usr/bin/env python3
"""TBCR benchmarking pipeline.
"""

from __future__ import annotations

from importlib import import_module

import argparse
import os
from pathlib import Path

import pandas as pd
import scanpy as sc

_mod_1_benchmark = import_module("1_benchmark")
IG_SIGNATURE_GENES = _mod_1_benchmark.IG_SIGNATURE_GENES
TR_SIGNATURE_GENES = _mod_1_benchmark.TR_SIGNATURE_GENES
assign_barcode_bins = _mod_1_benchmark.assign_barcode_bins
build_area_comparison_table = _mod_1_benchmark.build_area_comparison_table
compare_gene_umi_with_without = _mod_1_benchmark.compare_gene_umi_with_without
compute_chain_overlap = _mod_1_benchmark.compute_chain_overlap
compute_qc_gene_umi_per_bin = _mod_1_benchmark.compute_qc_gene_umi_per_bin
compute_rescue_counts_for_samples = _mod_1_benchmark.compute_rescue_counts_for_samples
compute_rescue_counts_per_clone = _mod_1_benchmark.compute_rescue_counts_per_clone
compute_signature_counts = _mod_1_benchmark.compute_signature_counts
compute_tbcr_umi_density = _mod_1_benchmark.compute_tbcr_umi_density
compute_tbcr_umi_density_by_sample = _mod_1_benchmark.compute_tbcr_umi_density_by_sample
compute_umi_barcode_ratio_hd = _mod_1_benchmark.compute_umi_barcode_ratio_hd
compute_umi_barcode_ratio_vdj = _mod_1_benchmark.compute_umi_barcode_ratio_vdj
compute_vdj_umi_density = _mod_1_benchmark.compute_vdj_umi_density
count_unique_barcodes_at_resolutions = _mod_1_benchmark.count_unique_barcodes_at_resolutions
ensure_dir = _mod_1_benchmark.ensure_dir
filter_fdata_by_receptor_barcodes = _mod_1_benchmark.filter_fdata_by_receptor_barcodes
gene_umi_regression_stats = _mod_1_benchmark.gene_umi_regression_stats
get_chain_barcode_sets = _mod_1_benchmark.get_chain_barcode_sets
load_clone_table = _mod_1_benchmark.load_clone_table
load_clone_tables_for_samples = _mod_1_benchmark.load_clone_tables_for_samples
load_diameter_dict = _mod_1_benchmark.load_diameter_dict
load_scale_factors_and_diameters = _mod_1_benchmark.load_scale_factors_and_diameters
map_barcodes_to_016um = _mod_1_benchmark.map_barcodes_to_016um
prepare_spatial_clone_scatter_data = _mod_1_benchmark.prepare_spatial_clone_scatter_data
prepare_vdj_clone_matrix = _mod_1_benchmark.prepare_vdj_clone_matrix
prepare_vdj_spatial_metadata = _mod_1_benchmark.prepare_vdj_spatial_metadata
summarize_signature_by_expression = _mod_1_benchmark.summarize_signature_by_expression
top50_mean_sum = _mod_1_benchmark.top50_mean_sum
ttest_high_vs_low = _mod_1_benchmark.ttest_high_vs_low
_mod_1_benchmark_plot = import_module("1_benchmark_plot")
plot_barcode_resolution_comparison = _mod_1_benchmark_plot.plot_barcode_resolution_comparison
plot_chain_overlap_bar = _mod_1_benchmark_plot.plot_chain_overlap_bar
plot_chain_venn = _mod_1_benchmark_plot.plot_chain_venn
plot_gene_umi_per_bin_bar = _mod_1_benchmark_plot.plot_gene_umi_per_bin_bar
plot_gene_umi_per_bin_hist = _mod_1_benchmark_plot.plot_gene_umi_per_bin_hist
plot_gene_umi_scatter = _mod_1_benchmark_plot.plot_gene_umi_scatter
plot_grouped_bar_with_strip = _mod_1_benchmark_plot.plot_grouped_bar_with_strip
plot_rescue_by_sample_bar = _mod_1_benchmark_plot.plot_rescue_by_sample_bar
plot_rescue_per_clone_barh = _mod_1_benchmark_plot.plot_rescue_per_clone_barh
plot_signature_bar = _mod_1_benchmark_plot.plot_signature_bar
plot_spatial_he_categorical = _mod_1_benchmark_plot.plot_spatial_he_categorical
plot_spatial_he_continuous = _mod_1_benchmark_plot.plot_spatial_he_continuous
plot_tbcr_sidebyside_bar = _mod_1_benchmark_plot.plot_tbcr_sidebyside_bar
plot_umi_barcode_ratio_bar = _mod_1_benchmark_plot.plot_umi_barcode_ratio_bar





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
            # Heuristic: VisiumHD / archimap / data/hd live under external mount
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


SAMPLES = [
    "libHDXL001E11",
    "libHDXL002E12",
    "libHDXL003E11",
    "libHDXL004E12",
]

SAMPLE_LIBRARY_MAP = {
    "libHDXL001E11": "H2-RPQCC4B-A1",
    "libHDXL002E12": "H2-RPQCC4B-B1",
    "libHDXL003E11": "H2-8ZTVNGT-A1",
    "libHDXL004E12": "H2-8ZTVNGT-D1",
}


# Single-sample defaults used by individual subcommands (kept out of argparse help)
HD_SAMPLE = "libHD114B12"
SIGNATURE_LIBRARY_ID = "H2-8ZTVNGT-D1"
SIGNATURE_SAMPLE = "libHDXL4E12"
PER_CLONE_SAMPLE = "libHDXL003E11"
WITH_TBCR_SAMPLE = "libHD057C9"
WITHOUT_TBCR_SAMPLE = "libHD056C8"

# Path defaults (relative; resolved after argparse)
# ---------------------------------------------------------------------------
# Notebook defaults (paths and hyperparameters)
# ---------------------------------------------------------------------------

DEFAULT_SPATIAL_PIPELINE_DIR = Path('spatial_pipeline')
DEFAULT_IMAGES_DIR = Path('1_hd_ffpe/14_XL/images')
DEFAULT_H5AD_FILE = Path('1_hd_ffpe/14_XL/h5_files/XL-merge_clustered_15.h5')

DEFAULT_CHAIN_OUTPUT_CSV = Path('1_hd_ffpe/14_XL/data/Fig 1.M 8um.csv')
DEFAULT_CHAIN_PLOT_OUTPUT = SCRIPT_DIR / "chain_overlap_bar.pdf"
DEFAULT_VENN_OUTPUT = SCRIPT_DIR / "chain_venn.pdf"

DEFAULT_WITH_H5 = Path('VisiumHD/hd_spacseq/haorui/new_spaceranger_out') / WITH_TBCR_SAMPLE / 'outs/binned_outputs/square_008um/filtered_feature_bc_matrix.h5'
DEFAULT_WITHOUT_H5 = Path('VisiumHD/hd_spacseq/haorui/new_spaceranger_out') / WITHOUT_TBCR_SAMPLE / 'outs/binned_outputs/square_008um/filtered_feature_bc_matrix.h5'
DEFAULT_SATURATION_RATES = [0.755, 0.917]
DEFAULT_SCATTER_OUTPUT = SCRIPT_DIR / "gene_umi_scatter.pdf"
DEFAULT_BAR_OUTPUT = SCRIPT_DIR / "gene_umi_per_bin_bar.pdf"
DEFAULT_HIST_OUTPUT = SCRIPT_DIR / "gene_umi_per_bin_hist.pdf"

DEFAULT_METADATA_CSV = Path('spatial_vdj/SpatialVDJ_forZenodo/data/breast_cancer/0_integrated/metadata_filtered.csv')
DEFAULT_IG_CLONE_CSV = Path('spatial_vdj/SpatialVDJ_forZenodo/data/breast_cancer/0_integrated/ig_clone_filtered.csv')
DEFAULT_TR_CLONE_CSV = Path('spatial_vdj/SpatialVDJ_forZenodo/data/breast_cancer/0_integrated/tr_clone_filtered.csv')
DEFAULT_COMPARE_OUTPUT_CSV = Path('1_hd_ffpe/14_XL/data/Fig 1.F_area_cancer.csv')
DEFAULT_VDJ_DENSITY_OUTPUT = SCRIPT_DIR / "vdj_umi_density_bar.pdf"
DEFAULT_SIDEBYSIDE_OUTPUT = SCRIPT_DIR / "tbcr_sidebyside_bar.pdf"
DEFAULT_BARCODE_OUTPUT = SCRIPT_DIR / "barcode_counts_bar.pdf"
DEFAULT_TOP50_OUTPUT = SCRIPT_DIR / "top50_clone_bar.pdf"
DEFAULT_RATIO_VDJ_OUTPUT = SCRIPT_DIR / "umi_barcode_ratio_vdj.pdf"
DEFAULT_RATIO_HD_OUTPUT = SCRIPT_DIR / "umi_barcode_ratio_hd.pdf"
DEFAULT_RESOLUTION_OUTPUT = SCRIPT_DIR / "barcode_resolution_bar.pdf"
DEFAULT_SPATIAL_IMAGE = Path('spatial_vdj/SpatialVDJ_forZenodo/data/breast_cancer/5_spatial_GEX/spaceranger_output/V10F24-113_C1/outs/spatial/tissue_hires_image.png')
DEFAULT_SPATIAL_POSITIONS_CSV = Path('spatial_vdj/SpatialVDJ_forZenodo/data/breast_cancer/5_spatial_GEX/spaceranger_output/V10F24-113_C1/outs/spatial/tissue_positions_list.csv')
DEFAULT_SPATIAL_SCALE_FACTOR = 0.1370614
DEFAULT_SPATIAL_CATEGORICAL_OUTPUT = SCRIPT_DIR / "spatial_he_categorical.pdf"
DEFAULT_SPATIAL_CONTINUOUS_OUTPUT = SCRIPT_DIR / "spatial_he_continuous.pdf"

DEFAULT_BCR_CLONE_FILE = Path('archimap/hd_xl/20260211/Beta_Run2_data/tbcr_out/clone') / f'{SIGNATURE_SAMPLE}.redo.bcr.clone.tsv'
DEFAULT_TCR_CLONE_FILE = Path('archimap/hd_xl/20260211/Beta_Run2_data/tbcr_out/clone') / f'{SIGNATURE_SAMPLE}.redo.tcr.clone.tsv'
DEFAULT_BARCODE_MAPPING_FILE = Path('archimap/hd_xl/20260211/Beta_Run2_data') / SIGNATURE_SAMPLE / 'outs/barcode_mappings.parquet'
DEFAULT_SIGNATURE_BCR_CSV = Path(f'1_hd_ffpe/14_XL/data/Fig 1.G BCR_{SIGNATURE_SAMPLE}.csv')
DEFAULT_SIGNATURE_TCR_CSV = Path(f'1_hd_ffpe/14_XL/data/Fig 1.H TCR_{SIGNATURE_SAMPLE}.csv')
DEFAULT_SIGNATURE_BCR_PLOT = SCRIPT_DIR / "signature_bcr_bar.pdf"
DEFAULT_SIGNATURE_TCR_PLOT = SCRIPT_DIR / "signature_tcr_bar.pdf"

DEFAULT_BCR_PER_CLONE_OUTPUT = SCRIPT_DIR / "rescue_bcr_per_clone.pdf"
DEFAULT_TCR_PER_CLONE_OUTPUT = SCRIPT_DIR / "rescue_tcr_per_clone.pdf"
DEFAULT_BCR_SAMPLE_OUTPUT = Path('1_hd_ffpe/10_TLS/figures/1_barplot_rescue_bcr_clone_size.pdf')
DEFAULT_TCR_SAMPLE_OUTPUT = Path('1_hd_ffpe/10_TLS/figures/1_barplot_rescue_tcr_clone_size.pdf')





def cmd_chain(args: argparse.Namespace) -> None:
    overlap_df = compute_chain_overlap(
        args.samples,
        args.sample_library_map,
        args.spatial_pipeline_dir,
        args.images_dir,
        bin_col=args.bin_col,
        factor=args.bin_factor,
    )
    ensure_dir(args.output_csv.parent)
    overlap_df.to_csv(args.output_csv, index=False)

    if args.plot:
        plot_chain_overlap_bar(overlap_df, args.plot_output)

    if args.venn_sample:
        diameters = load_diameter_dict(args.sample_library_map, args.images_dir)
        bcr_df = load_clone_table(
            args.spatial_pipeline_dir / args.venn_sample / f"{args.venn_sample}.redo.bcr.clone.tsv",
            in_tissue_only=False,
        ).dropna(subset=["barcode"])
        tcr_df = load_clone_table(
            args.spatial_pipeline_dir / args.venn_sample / f"{args.venn_sample}.redo.tcr.clone.tsv",
            in_tissue_only=False,
        ).dropna(subset=["barcode"])
        diameter = diameters[args.venn_sample]
        bcr_df = assign_barcode_bins(
            bcr_df,
            diameter,
            bin_sizes=[(args.bin_col, args.bin_factor)],
        )
        tcr_df = assign_barcode_bins(
            tcr_df,
            diameter,
            bin_sizes=[(args.bin_col, args.bin_factor)],
        )
        igh_set, igk_set = get_chain_barcode_sets(bcr_df, "IGH", "IGK", args.bin_col)
        plot_chain_venn(
            igh_set,
            igk_set,
            ("IGH", "IGK"),
            f"IGH ~ IGK\n{args.bin_col.replace('barcode_', '')}",
            args.venn_output,
        )


def cmd_compare_with_without(args: argparse.Namespace) -> None:
    without_data = sc.read_10x_h5(args.without_h5)
    with_data = sc.read_10x_h5(args.with_h5)

    gene_df = compare_gene_umi_with_without(with_data, without_data)
    stats = gene_umi_regression_stats(gene_df)
    qc_df = compute_qc_gene_umi_per_bin(with_data, without_data)

    if args.plot:
        plot_gene_umi_scatter(gene_df, stats, args.scatter_output)
        plot_gene_umi_per_bin_bar(qc_df, args.saturation_rates, args.bar_output)
        plot_gene_umi_per_bin_hist(with_data, without_data, args.hist_output)


def cmd_compare(args: argparse.Namespace) -> None:
    metadata_vdj = pd.read_csv(args.metadata_csv, index_col=0)
    ig_vdj = pd.read_csv(args.ig_clone_csv, index_col=0)
    tr_vdj = pd.read_csv(args.tr_clone_csv, index_col=0)
    ig_df, tr_df = prepare_vdj_clone_matrix(ig_vdj, tr_vdj)

    ig_density, tr_density = compute_vdj_umi_density(metadata_vdj)
    ig_barcode_counts = metadata_vdj[metadata_vdj.nCount_LRIG > 0].groupby("sample").size()
    tr_barcode_counts = metadata_vdj[metadata_vdj.nCount_LRTR > 0].groupby("sample").size()
    top50_ig = top50_mean_sum(ig_df)
    top50_tr = top50_mean_sum(tr_df)
    ratio_vdj = compute_umi_barcode_ratio_vdj(ig_vdj, tr_vdj, metadata_vdj)

    scale_factors, diameters = load_scale_factors_and_diameters(
        args.sample_library_map,
        args.images_dir,
    )
    bcr_dfs, tcr_dfs = load_clone_tables_for_samples(args.samples, args.spatial_pipeline_dir)

    fdata = sc.read_h5ad(args.h5ad_file)
    fdata_bcrs: dict[str, sc.AnnData] = {}
    fdata_tcrs: dict[str, sc.AnnData] = {}

    for sample_prefix, library_id in args.sample_library_map.items():
        bcr_dfs[sample_prefix] = assign_barcode_bins(
            bcr_dfs[sample_prefix],
            diameters[sample_prefix],
            bin_sizes=[("barcode_40um", 20)],
        )
        tcr_dfs[sample_prefix] = assign_barcode_bins(
            tcr_dfs[sample_prefix],
            diameters[sample_prefix],
            bin_sizes=[("barcode_40um", 20)],
        )
        sample_mask = fdata.obs["sample"] == library_id
        row = fdata.obs.loc[sample_mask, "pxl_row_in_fullres"]
        col = fdata.obs.loc[sample_mask, "pxl_col_in_fullres"]
        diameter = diameters[sample_prefix]
        fdata.obs.loc[sample_mask, "barcode_40um"] = (
            (row // (diameter * 20)).astype(int).astype(str)
            + "_"
            + (col // (diameter * 20)).astype(int).astype(str)
        )
        fdata_bcrs[sample_prefix] = filter_fdata_by_receptor_barcodes(
            fdata, bcr_dfs[sample_prefix], library_id
        )
        fdata_tcrs[sample_prefix] = filter_fdata_by_receptor_barcodes(
            fdata, tcr_dfs[sample_prefix], library_id
        )
        sc.pp.calculate_qc_metrics(
            fdata_bcrs[sample_prefix], inplace=True, percent_top=None, log1p=False
        )
        sc.pp.calculate_qc_metrics(
            fdata_tcrs[sample_prefix], inplace=True, percent_top=None, log1p=False
        )

    bcr_means, tcr_means = compute_tbcr_umi_density_by_sample(
        bcr_dfs,
        tcr_dfs,
        normalize_by_gex=args.normalize_by_gex,
        fdata_bcrs=fdata_bcrs if args.normalize_by_gex else None,
        fdata_tcrs=fdata_tcrs if args.normalize_by_gex else None,
    )

    vdj_ig_by_sample = (
        pd.DataFrame({"ig": ig_density, "sample": metadata_vdj[metadata_vdj.nCount_LRIG > 0]["sample"]})
        .groupby("sample")
        .mean()["ig"]
    )
    vdj_tr_by_sample = (
        pd.DataFrame({"tr": tr_density, "sample": metadata_vdj[metadata_vdj.nCount_LRTR > 0]["sample"]})
        .groupby("sample")
        .mean()["tr"]
    )
    area_table = build_area_comparison_table(bcr_means, tcr_means, vdj_ig_by_sample, vdj_tr_by_sample)
    ensure_dir(args.output_csv.parent)
    area_table.to_csv(args.output_csv, index=False)

    if args.plot:
        plot_grouped_bar_with_strip(
            ig_density,
            tr_density,
            ("LRIG", "LRTR"),
            "N UMIs per square mm",
            args.vdj_density_output,
            yscale="log",
        )
        first_sample = args.samples[0]
        arch_ig = compute_tbcr_umi_density(
            bcr_dfs[first_sample],
            fdata_bcrs[first_sample] if args.normalize_by_gex else None,
            normalize_by_gex=args.normalize_by_gex,
        ).tolist()
        arch_tr = compute_tbcr_umi_density(
            tcr_dfs[first_sample],
            fdata_tcrs[first_sample] if args.normalize_by_gex else None,
            normalize_by_gex=args.normalize_by_gex,
        ).tolist()
        plot_tbcr_sidebyside_bar(arch_ig, arch_tr, ig_density, tr_density, args.sidebyside_output)
        plot_grouped_bar_with_strip(
            ig_barcode_counts.tolist(),
            tr_barcode_counts.tolist(),
            ("LRIG", "LRTR"),
            "N 55um Barcodes with UMI",
            args.barcode_output,
            yscale="symlog",
            ylim=(0, 1e4),
        )
        plot_grouped_bar_with_strip(
            top50_ig,
            top50_tr,
            ("LRIG", "LRTR"),
            "N umi in clone",
            args.top50_output,
            yscale="symlog",
            ylim=(0, 4e3),
        )
        plot_umi_barcode_ratio_bar(ratio_vdj, args.ratio_vdj_output)

        if args.hd_sample:
            bcr_hd = load_clone_table(
                args.spatial_pipeline_dir / args.hd_sample / f"{args.hd_sample}.redo.bcr.clone.tsv"
            )
            tcr_hd = load_clone_table(
                args.spatial_pipeline_dir / args.hd_sample / f"{args.hd_sample}.redo.tcr.clone.tsv"
            )
            bcr_hd = assign_barcode_bins(bcr_hd, diameters.get(args.hd_sample, diameters[args.samples[0]]))
            tcr_hd = assign_barcode_bins(tcr_hd, diameters.get(args.hd_sample, diameters[args.samples[0]]))
            ratio_hd = compute_umi_barcode_ratio_hd(bcr_hd, tcr_hd, fdata)
            plot_umi_barcode_ratio_bar(ratio_hd, args.ratio_hd_output)
            counts = count_unique_barcodes_at_resolutions(bcr_hd, tcr_hd)
            plot_barcode_resolution_comparison(
                [counts["bcr_native"], counts["bcr_8um"], counts["bcr_40um"]],
                [counts["tcr_native"], counts["tcr_8um"], counts["tcr_40um"]],
                args.resolution_output,
            )

        if args.spatial_image and args.spatial_positions_csv:
            spatial_df = pd.read_csv(args.spatial_positions_csv, header=None)
            spatial_df.rename(
                columns={
                    0: "barcode",
                    1: "in_tissue",
                    2: "array_row",
                    3: "array_col",
                    4: "pxl_row_in_fullres",
                    5: "pxl_col_in_fullres",
                },
                inplace=True,
            )
            spatial_df.set_index("barcode", inplace=True)
            sample_meta = prepare_vdj_spatial_metadata(metadata_vdj, spatial_df, args.vdj_spatial_sample)
            plot_spatial_he_categorical(
                args.spatial_image,
                sample_meta,
                scale_factor=args.spatial_scale_factor,
                output_file=args.spatial_categorical_output,
            )

        if args.spatial_image and args.hd_sample and args.spatial_clone_id:
            bcr_hd = load_clone_table(
                args.spatial_pipeline_dir / args.hd_sample / f"{args.hd_sample}.redo.bcr.clone.tsv"
            )
            diameter = diameters.get(args.hd_sample, diameters[args.samples[0]])
            scatter_df = prepare_spatial_clone_scatter_data(
                bcr_hd,
                args.spatial_clone_id,
                diameter,
            )
            plot_spatial_he_continuous(
                args.spatial_image,
                scatter_df,
                scale_factor=args.spatial_scale_factor,
                title=args.spatial_clone_id,
                output_file=args.spatial_continuous_output,
            )


def cmd_signature(args: argparse.Namespace) -> None:
    fdata = sc.read_h5ad(args.h5ad_file)
    fdata_sample = fdata[fdata.obs["sample"] == args.library_id].copy()
    bcr_df = pd.read_csv(args.bcr_clone_file, sep="\t", index_col=0)
    tcr_df = pd.read_csv(args.tcr_clone_file, sep="\t", index_col=0)

    tissue_positions = pd.read_parquet(args.barcode_mapping_file).set_index("square_002um")
    bcr_df = map_barcodes_to_016um(bcr_df, tissue_positions)
    tcr_df = map_barcodes_to_016um(tcr_df, tissue_positions)

    ig_count_df = compute_signature_counts(
        fdata_sample,
        bcr_df,
        IG_SIGNATURE_GENES,
        barcode_prefix=args.barcode_prefix,
        count_col="n_bcr",
    )
    ig_count_df["expression_high"] = ig_count_df.signature > ig_count_df.signature.quantile(0.5)
    ig_count_df["expression_label"] = ig_count_df.expression_high.map({True: "High", False: "Low"})
    ig_summary = summarize_signature_by_expression(ig_count_df, count_col="n_bcr")
    _, ig_p = ttest_high_vs_low(ig_count_df, value_col="n_bcr")

    tcr_count_df = compute_signature_counts(
        fdata_sample,
        tcr_df,
        TR_SIGNATURE_GENES,
        barcode_prefix=args.barcode_prefix,
        count_col="n_tcr",
    )
    tcr_count_df["expression_high"] = tcr_count_df.signature > tcr_count_df.signature.quantile(0.5)
    tcr_count_df["expression_label"] = tcr_count_df.expression_high.map({True: "High", False: "Low"})
    tr_summary = summarize_signature_by_expression(tcr_count_df, count_col="n_tcr")
    _, tr_p = ttest_high_vs_low(tcr_count_df, value_col="n_tcr")

    ensure_dir(args.bcr_output_csv.parent)
    ig_summary.assign(sample=args.library_id).to_csv(args.bcr_output_csv, index=False)
    tr_summary.assign(sample=args.library_id).to_csv(args.tcr_output_csv, index=False)

    if args.plot:
        plot_signature_bar(ig_count_df, value_col="n_bcr", p_value=ig_p, output_file=args.bcr_plot_output)
        plot_signature_bar(
            tcr_count_df,
            value_col="n_tcr",
            p_value=tr_p,
            output_file=args.tcr_plot_output,
        )


def cmd_rescue(args: argparse.Namespace) -> None:
    bcr_dfs, tcr_dfs = load_clone_tables_for_samples(args.samples, args.spatial_pipeline_dir)

    if args.plot_per_clone:
        bcr_rescue = compute_rescue_counts_per_clone(
            bcr_dfs[args.per_clone_sample],
            min_clone_size=args.min_clone_size,
            min_rescued=args.min_rescued_bcr,
        )
        tcr_rescue = compute_rescue_counts_per_clone(
            tcr_dfs[args.per_clone_sample],
            min_clone_size=args.min_clone_size,
            min_rescued=args.min_rescued_tcr,
        )
        plot_rescue_per_clone_barh(bcr_rescue, "UMIs per BCR clone", args.bcr_per_clone_output)
        plot_rescue_per_clone_barh(tcr_rescue, "UMIs per TCR clone", args.tcr_per_clone_output)

    bcr_sample_df = compute_rescue_counts_for_samples(args.samples, bcr_dfs, min_clone_size=args.min_clone_size)
    tcr_sample_df = compute_rescue_counts_for_samples(args.samples, tcr_dfs, min_clone_size=args.min_clone_size)

    if args.plot:
        plot_rescue_by_sample_bar(bcr_sample_df, args.bcr_sample_output)
        plot_rescue_by_sample_bar(tcr_sample_df, args.tcr_sample_output)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    chain = subparsers.add_parser("chain", help="Chain-pair spatial overlap (Dice).")
    chain.add_argument("--samples", nargs="+", default=None)
    chain.add_argument("--sample-library-map", default=None)
    chain.add_argument("--spatial-pipeline-dir", type=Path, default=DEFAULT_SPATIAL_PIPELINE_DIR)
    chain.add_argument("--images-dir", type=Path, default=DEFAULT_IMAGES_DIR)
    chain.add_argument("--bin-col", default="barcode_8um")
    chain.add_argument("--bin-factor", type=int, default=4)
    chain.add_argument("--output-csv", type=Path, default=DEFAULT_CHAIN_OUTPUT_CSV)
    chain.add_argument("--plot", action="store_true")
    chain.add_argument("--plot-output", type=Path, default=DEFAULT_CHAIN_PLOT_OUTPUT)
    chain.add_argument("--venn-sample", default=None)
    chain.add_argument("--venn-output", type=Path, default=DEFAULT_VENN_OUTPUT)
    chain.set_defaults(func=cmd_chain)

    compare_ww = subparsers.add_parser("compare-with-without", help="Gene UMI with vs without TBCR.")
    compare_ww.add_argument("--with-h5", type=Path, default=None)
    compare_ww.add_argument("--without-h5", type=Path, default=None)
    compare_ww.add_argument("--saturation-rates", type=float, nargs=2, default=DEFAULT_SATURATION_RATES)
    compare_ww.add_argument("--plot", action="store_true")
    compare_ww.add_argument("--scatter-output", type=Path, default=DEFAULT_SCATTER_OUTPUT)
    compare_ww.add_argument("--bar-output", type=Path, default=DEFAULT_BAR_OUTPUT)
    compare_ww.add_argument("--hist-output", type=Path, default=DEFAULT_HIST_OUTPUT)
    compare_ww.set_defaults(func=cmd_compare_with_without)

    compare = subparsers.add_parser("compare", help="ARCHIMAP vs SpatialVDJ benchmarking.")
    compare.add_argument("--samples", nargs="+", default=None)
    compare.add_argument("--sample-library-map", default=None)
    compare.add_argument("--spatial-pipeline-dir", type=Path, default=DEFAULT_SPATIAL_PIPELINE_DIR)
    compare.add_argument("--images-dir", type=Path, default=DEFAULT_IMAGES_DIR)
    compare.add_argument("--h5ad-file", type=Path, default=DEFAULT_H5AD_FILE)
    compare.add_argument("--metadata-csv", type=Path, default=DEFAULT_METADATA_CSV)
    compare.add_argument("--ig-clone-csv", type=Path, default=DEFAULT_IG_CLONE_CSV)
    compare.add_argument("--tr-clone-csv", type=Path, default=DEFAULT_TR_CLONE_CSV)
    compare.add_argument("--output-csv", type=Path, default=DEFAULT_COMPARE_OUTPUT_CSV)
    compare.add_argument("--normalize-by-gex", action=argparse.BooleanOptionalAction, default=True)
    compare.add_argument("--hd-sample", default=None)
    compare.add_argument("--spatial-image", type=Path, default=DEFAULT_SPATIAL_IMAGE)
    compare.add_argument("--spatial-positions-csv", type=Path, default=DEFAULT_SPATIAL_POSITIONS_CSV)
    compare.add_argument("--spatial-scale-factor", type=float, default=DEFAULT_SPATIAL_SCALE_FACTOR)
    compare.add_argument("--vdj-spatial-sample", default="D1")
    compare.add_argument("--spatial-clone-id", default="IGKJ2_30")
    compare.add_argument("--plot", action="store_true")
    compare.add_argument("--vdj-density-output", type=Path, default=DEFAULT_VDJ_DENSITY_OUTPUT)
    compare.add_argument("--sidebyside-output", type=Path, default=DEFAULT_SIDEBYSIDE_OUTPUT)
    compare.add_argument("--barcode-output", type=Path, default=DEFAULT_BARCODE_OUTPUT)
    compare.add_argument("--top50-output", type=Path, default=DEFAULT_TOP50_OUTPUT)
    compare.add_argument("--ratio-vdj-output", type=Path, default=DEFAULT_RATIO_VDJ_OUTPUT)
    compare.add_argument("--ratio-hd-output", type=Path, default=DEFAULT_RATIO_HD_OUTPUT)
    compare.add_argument("--resolution-output", type=Path, default=DEFAULT_RESOLUTION_OUTPUT)
    compare.add_argument("--spatial-categorical-output", type=Path, default=DEFAULT_SPATIAL_CATEGORICAL_OUTPUT)
    compare.add_argument("--spatial-continuous-output", type=Path, default=DEFAULT_SPATIAL_CONTINUOUS_OUTPUT)
    compare.set_defaults(func=cmd_compare)

    signature = subparsers.add_parser("signature", help="IG/TR signature vs BCR/TCR enrichment.")
    signature.add_argument("--h5ad-file", type=Path, default=DEFAULT_H5AD_FILE)
    signature.add_argument("--library-id", default=None)
    signature.add_argument("--bcr-clone-file", type=Path, default=None)
    signature.add_argument("--tcr-clone-file", type=Path, default=None)
    signature.add_argument("--barcode-mapping-file", type=Path, default=None)
    signature.add_argument("--barcode-prefix", default="4_")
    signature.add_argument("--bcr-output-csv", type=Path, default=None)
    signature.add_argument("--tcr-output-csv", type=Path, default=None)
    signature.add_argument("--plot", action="store_true")
    signature.add_argument("--bcr-plot-output", type=Path, default=DEFAULT_SIGNATURE_BCR_PLOT)
    signature.add_argument("--tcr-plot-output", type=Path, default=DEFAULT_SIGNATURE_TCR_PLOT)
    signature.set_defaults(func=cmd_signature)

    rescue = subparsers.add_parser("rescue", help="CDR3 imputation rescue benchmarking.")
    rescue.add_argument("--samples", nargs="+", default=None)
    rescue.add_argument("--spatial-pipeline-dir", type=Path, default=DEFAULT_SPATIAL_PIPELINE_DIR)
    rescue.add_argument("--min-clone-size", type=int, default=4)
    rescue.add_argument("--min-rescued-bcr", type=int, default=200)
    rescue.add_argument("--min-rescued-tcr", type=int, default=3)
    rescue.add_argument("--per-clone-sample", default=None)
    rescue.add_argument("--plot", action="store_true")
    rescue.add_argument("--plot-per-clone", action="store_true")
    rescue.add_argument("--bcr-per-clone-output", type=Path, default=DEFAULT_BCR_PER_CLONE_OUTPUT)
    rescue.add_argument("--tcr-per-clone-output", type=Path, default=DEFAULT_TCR_PER_CLONE_OUTPUT)
    rescue.add_argument("--bcr-sample-output", type=Path, default=DEFAULT_BCR_SAMPLE_OUTPUT)
    rescue.add_argument("--tcr-sample-output", type=Path, default=DEFAULT_TCR_SAMPLE_OUTPUT)
    rescue.set_defaults(func=cmd_rescue)

    return parser




def _fill_sample_defaults(args: argparse.Namespace) -> argparse.Namespace:
    """Apply Local-config sample IDs / sample paths when CLI omitted them."""
    if getattr(args, "samples", None) is None and hasattr(args, "samples"):
        args.samples = list(SAMPLES)
    if getattr(args, "sample_library_map", None) is None and hasattr(args, "sample_library_map"):
        args.sample_library_map = dict(SAMPLE_LIBRARY_MAP)
    if getattr(args, "hd_sample", None) is None and hasattr(args, "hd_sample"):
        args.hd_sample = HD_SAMPLE
    if getattr(args, "library_id", None) is None and hasattr(args, "library_id"):
        args.library_id = SIGNATURE_LIBRARY_ID
    if getattr(args, "per_clone_sample", None) is None and hasattr(args, "per_clone_sample"):
        args.per_clone_sample = PER_CLONE_SAMPLE
    for attr, value in {
        "with_h5": DEFAULT_WITH_H5,
        "without_h5": DEFAULT_WITHOUT_H5,
        "bcr_clone_file": DEFAULT_BCR_CLONE_FILE,
        "tcr_clone_file": DEFAULT_TCR_CLONE_FILE,
        "barcode_mapping_file": DEFAULT_BARCODE_MAPPING_FILE,
        "bcr_output_csv": DEFAULT_SIGNATURE_BCR_CSV,
        "tcr_output_csv": DEFAULT_SIGNATURE_TCR_CSV,
    }.items():
        if hasattr(args, attr) and getattr(args, attr) is None:
            setattr(args, attr, value)
    return args

def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = _resolve_arg_paths(_fill_sample_defaults(parser.parse_args(argv)))
    args.func(args)

if __name__ == "__main__":
    main()
