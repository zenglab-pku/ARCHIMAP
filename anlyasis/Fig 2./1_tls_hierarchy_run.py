#!/usr/bin/env python3
"""TLS hierarchy pipeline for Figure 2.
"""

from __future__ import annotations

from importlib import import_module

import argparse
import os
from pathlib import Path

import geopandas as gpd
import pandas as pd
import scanpy as sc

_mod_1_tls_hierarchy_plot = import_module("1_tls_hierarchy_plot")
plot_infiltration_quadrants = _mod_1_tls_hierarchy_plot.plot_infiltration_quadrants
plot_max_tls_clustermap = _mod_1_tls_hierarchy_plot.plot_max_tls_clustermap
plot_proportion_boxplot = _mod_1_tls_hierarchy_plot.plot_proportion_boxplot
plot_proportion_clustermap = _mod_1_tls_hierarchy_plot.plot_proportion_clustermap
plot_spatial_scatter = _mod_1_tls_hierarchy_plot.plot_spatial_scatter
plot_spatial_tls_overlay = _mod_1_tls_hierarchy_plot.plot_spatial_tls_overlay
plot_tls_destination_barplot = _mod_1_tls_hierarchy_plot.plot_tls_destination_barplot
plot_tls_distance_boxplot = _mod_1_tls_hierarchy_plot.plot_tls_distance_boxplot
plot_tls_pie_grid = _mod_1_tls_hierarchy_plot.plot_tls_pie_grid
_mod_1_tls_hierarchy = import_module("1_tls_hierarchy")
SAMPLE_LIST = _mod_1_tls_hierarchy.SAMPLE_LIST
add_barcode_columns = _mod_1_tls_hierarchy.add_barcode_columns
aggregate_um = _mod_1_tls_hierarchy.aggregate_um
build_largest_cluster_polygon = _mod_1_tls_hierarchy.build_largest_cluster_polygon
build_tls_polygons = _mod_1_tls_hierarchy.build_tls_polygons
collect_tls_clone_label_counts = _mod_1_tls_hierarchy.collect_tls_clone_label_counts
compute_clone_cluster_proportions = _mod_1_tls_hierarchy.compute_clone_cluster_proportions
compute_clone_tls_proportions = _mod_1_tls_hierarchy.compute_clone_tls_proportions
compute_max_tls = _mod_1_tls_hierarchy.compute_max_tls
compute_max_tls_from_proportions = _mod_1_tls_hierarchy.compute_max_tls_from_proportions
compute_tls_distances = _mod_1_tls_hierarchy.compute_tls_distances
hierarchy_cluster_and_label = _mod_1_tls_hierarchy.hierarchy_cluster_and_label
load_proportion_labels = _mod_1_tls_hierarchy.load_proportion_labels
load_spatial_metadata = _mod_1_tls_hierarchy.load_spatial_metadata
merge_proportion_labels = _mod_1_tls_hierarchy.merge_proportion_labels
prepare_labeled_plot_data = _mod_1_tls_hierarchy.prepare_labeled_plot_data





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



SAMPLE = "libHD078C8"
MERGED_H5 = _resolve("1_hd_ffpe/10_TLS/h5_files/tls_merged_clustered.h5")
TABLES_DIR = _resolve("1_hd_ffpe/10_TLS/tables")
FIGURES_DIR = _resolve("1_hd_ffpe/10_TLS/figures/Figure_2")
DATA_DIR = _resolve("1_hd_ffpe/10_TLS/data")
SPATIAL_PIPELINE_ROOT = _resolve("spatial_pipeline")
SPACERANGER_ROOT = _resolve(
    "VisiumHD/hd_spacseq/haorui/new_spaceranger_out/chang_hd_out/spaceranger",
    root=EXTERNAL_DATA_ROOT,
)
MATURE_TLS = {"TLS_1_4", "TLS_2_1", "TLS_6_2"}
TLS_BBOXES = [
    [[800, 1300], [1000, 1400]],
    [[4000, 4400], [900, 1300]],
    [[4000, 4200], [600, 900]],
    [[4500, 5000], [2400, 3000]],
    [[3800, 4400], [2600, 3200]],
    [[3400, 3800], [3200, 3600]],
    [[1400, 1700], [1800, 2300]],
]
N_HIERARCHY_CLUSTERS = 4
FISHER_PVAL_THRESHOLD = 0.2
MIN_CLONE_CELLS = 3
TLS_CLUSTER = 8


def _fill_sample_defaults(args: argparse.Namespace) -> argparse.Namespace:
    """Apply Local-config sample IDs when CLI omitted them."""
    if hasattr(args, "sample") and args.sample is None:
        args.sample = SAMPLE
    return args


def main() -> None:
    sample_list = SAMPLE_LIST
    merged_h5 = MERGED_H5
    tables_dir = TABLES_DIR
    figures_dir = FIGURES_DIR
    data_dir = DATA_DIR
    spatial_pipeline_root = SPATIAL_PIPELINE_ROOT
    spaceranger_root = SPACERANGER_ROOT
    mature_tls = MATURE_TLS
    tls_bboxes = TLS_BBOXES
    n_hierarchy_clusters = N_HIERARCHY_CLUSTERS
    fisher_pval_threshold = FISHER_PVAL_THRESHOLD
    min_clone_cells = MIN_CLONE_CELLS
    tls_cluster = TLS_CLUSTER

    parser = argparse.ArgumentParser(description="TLS hierarchy Figure 2 pipeline")
    subparsers = parser.add_subparsers(dest="command", required=True)

    hierarchy_parser = subparsers.add_parser(
        "hierarchy", help="Compute clone infiltration hierarchy for one sample"
    )
    hierarchy_parser.add_argument("--sample", default=None)
    hierarchy_parser.add_argument("--receptor", choices=["bcr", "tcr"], default="bcr")
    hierarchy_parser.add_argument("--output-tsv", type=Path, default=None)
    hierarchy_parser.add_argument("--plot-clustermap", action="store_true")
    hierarchy_parser.add_argument("--plot-quadrants", action="store_true")

    polygons_parser = subparsers.add_parser(
        "polygons", help="Build TLS polygons for one sample"
    )
    polygons_parser.add_argument("--sample", default=None)
    polygons_parser.add_argument("--output-geojson", type=Path, default=None)

    distance_parser = subparsers.add_parser(
        "distance", help="Compute TLS-to-tumor distances across samples"
    )
    distance_parser.add_argument("--output-csv", type=Path, default=data_dir / "2_boxplot_distance_to_tumor_tls.csv")
    distance_parser.add_argument("--plot", action="store_true")

    destination_parser = subparsers.add_parser(
        "destination", help="Summarize clone-label composition in TLS regions"
    )
    destination_parser.add_argument("--output-pdf", type=Path, default=figures_dir / "2_barplot_proportion_tls_destination_clone.pdf")
    destination_parser.add_argument("--plot", action="store_true")

    max_tls_parser = subparsers.add_parser(
        "max-tls", help="Assign dominant TLS per clone for one sample"
    )
    max_tls_parser.add_argument("--sample", default=None)
    max_tls_parser.add_argument("--plot-clustermap", action="store_true")
    max_tls_parser.add_argument("--plot-pie", action="store_true")

    plot_parser = subparsers.add_parser("plot", help="Generate multi-sample hierarchy plots")
    plot_parser.add_argument("--receptor", choices=["bcr", "tcr"], default="bcr")
    plot_parser.add_argument("--sample", default=None)

    args = _resolve_arg_paths(_fill_sample_defaults(parser.parse_args()))
    figures_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)

    if args.command == "hierarchy":
        _run_hierarchy(
            args.sample,
            receptor=args.receptor,
            merged_h5=merged_h5,
            tables_dir=tables_dir,
            spatial_pipeline_root=spatial_pipeline_root,
            spaceranger_root=spaceranger_root,
            n_clusters=n_hierarchy_clusters,
            min_clone_cells=min_clone_cells,
            output_tsv=args.output_tsv,
            plot_clustermap=args.plot_clustermap,
            plot_quadrants=args.plot_quadrants,
            figures_dir=figures_dir,
        )
    elif args.command == "polygons":
        _run_polygons(
            args.sample,
            merged_h5=merged_h5,
            tables_dir=tables_dir,
            spatial_pipeline_root=spatial_pipeline_root,
            spaceranger_root=spaceranger_root,
            tls_bboxes=tls_bboxes,
            output_geojson=args.output_geojson or tables_dir / f"{args.sample}.tls_poly.geojson",
        )
    elif args.command == "distance":
        _run_distance(
            sample_list,
            merged_h5=merged_h5,
            tables_dir=tables_dir,
            spatial_pipeline_root=spatial_pipeline_root,
            spaceranger_root=spaceranger_root,
            output_csv=args.output_csv,
            plot=args.plot,
            figures_dir=figures_dir,
        )
    elif args.command == "destination":
        _run_destination(
            sample_list,
            merged_h5=merged_h5,
            tables_dir=tables_dir,
            spatial_pipeline_root=spatial_pipeline_root,
            spaceranger_root=spaceranger_root,
            mature_tls=mature_tls,
            output_pdf=args.output_pdf,
            plot=args.plot,
        )
    elif args.command == "max-tls":
        _run_max_tls(
            args.sample,
            merged_h5=merged_h5,
            tables_dir=tables_dir,
            spatial_pipeline_root=spatial_pipeline_root,
            spaceranger_root=spaceranger_root,
            fisher_pval_threshold=fisher_pval_threshold,
            tls_cluster=tls_cluster,
            plot_clustermap=args.plot_clustermap,
            plot_pie=args.plot_pie,
            figures_dir=figures_dir,
        )
    elif args.command == "plot":
        merged_df = merge_proportion_labels(sample_list, tables_dir=tables_dir, receptor=args.receptor)
        plot_proportion_boxplot(
            merged_df,
            args.sample,
            output_path=figures_dir / f"2_boxplot_{args.receptor}_in_cluster_proportion_{args.sample}.pdf",
        )
        plot_proportion_clustermap(
            merged_df,
            sample=None,
            output_path=figures_dir / f"2_clustermap_{args.receptor}_proportion_all.pdf",
        )


def _run_hierarchy(
    sample: str,
    *,
    receptor: str,
    merged_h5: Path,
    tables_dir: Path,
    spatial_pipeline_root: Path,
    spaceranger_root: str,
    n_clusters: int,
    min_clone_cells: int,
    output_tsv: Path | None,
    plot_clustermap: bool,
    plot_quadrants: bool,
    figures_dir: Path,
) -> None:
    meta = load_spatial_metadata(sample, spaceranger_root=spaceranger_root)
    fdata = sc.read_h5ad(merged_h5)
    fdata = fdata[fdata.obs["sample"] == sample].copy()
    clone_path = spatial_pipeline_root / sample / f"{sample}.redo.{receptor}.clone.tsv"
    tbcr_df = pd.read_csv(clone_path, sep="\t", index_col=0)
    merge_df = aggregate_um(fdata, tbcr_df, diameter=meta["diameter"] * 8)
    merge_df = add_barcode_columns(merge_df, meta["diameter"])
    proportion_df = compute_clone_cluster_proportions(
        merge_df, min_clone_cells=min_clone_cells
    )
    proportion_df_clustered, cluster_to_label, ordered_indices = hierarchy_cluster_and_label(
        proportion_df, n_clusters=n_clusters
    )
    output_path = output_tsv or tables_dir / f"{sample}.{receptor}.proportion_labels.tsv"
    proportion_df_clustered.to_csv(output_path, sep="\t")

    if plot_clustermap:
        plot_max_tls_clustermap(
            proportion_df.loc[ordered_indices],
            proportion_df_clustered.loc[ordered_indices, "cluster_label"].astype(str),
            output_path=figures_dir / f"2_clustermap_{receptor}_hierarchy_{sample}.pdf",
        )
    if plot_quadrants and receptor == "bcr":
        labeled = prepare_labeled_plot_data(
            fdata, tbcr_df, proportion_df_clustered, meta["diameter"]
        )
        from PIL import Image

        image_path = (
            Path(spaceranger_root)
            / sample
            / "outs/binned_outputs/square_002um/spatial/tissue_hires_image.png"
        )
        plot_infiltration_quadrants(
            fdata,
            labeled,
            image=Image.open(image_path),
            scale_factor=meta["scale_factor"],
            cluster_to_label=cluster_to_label,
            output_path=figures_dir / f"2_spatial_infiltration_quadrants_{sample}.pdf",
        )


def _run_polygons(
    sample: str,
    *,
    merged_h5: Path,
    tables_dir: Path,
    spatial_pipeline_root: Path,
    spaceranger_root: str,
    tls_bboxes: list,
    output_geojson: Path,
) -> None:
    meta = load_spatial_metadata(sample, spaceranger_root=spaceranger_root)
    proportion_df = load_proportion_labels(sample, tables_dir=tables_dir)
    fdata = sc.read_h5ad(merged_h5)
    fdata = fdata[fdata.obs["sample"] == sample].copy()
    bcr_df = pd.read_csv(
        spatial_pipeline_root / sample / f"{sample}.redo.bcr.clone.tsv",
        sep="\t",
        index_col=0,
    )
    plot_data = prepare_labeled_plot_data(fdata, bcr_df, proportion_df, meta["diameter"])
    gdf = build_tls_polygons(
        plot_data,
        tls_bboxes,
        scale_factor=meta["scale_factor"],
    )
    gdf.to_file(output_geojson, driver="GeoJSON")


def _run_distance(
    sample_list: list[str],
    *,
    merged_h5: Path,
    tables_dir: Path,
    spatial_pipeline_root: Path,
    spaceranger_root: str,
    output_csv: Path,
    plot: bool,
    figures_dir: Path,
) -> None:
    mdata = sc.read_h5ad(merged_h5)
    tls_polys = {
        sample: gpd.read_file(tables_dir / f"{sample}.tls_poly.geojson", driver="GeoJSON")
        for sample in sample_list
    }
    diameter_dict = {
        sample: load_spatial_metadata(sample, spaceranger_root=spaceranger_root)["diameter"]
        for sample in sample_list
    }
    largest_cluster_poly = {
        sample: build_largest_cluster_polygon(mdata.obs[mdata.obs["sample"] == sample])
        for sample in sample_list
    }
    plot_df = compute_tls_distances(tls_polys, largest_cluster_poly, diameter_dict, sample_list)
    plot_df.to_csv(output_csv, sep=",", index=False)
    if plot:
        plot_tls_distance_boxplot(
            plot_df,
            output_path=figures_dir / "2_boxplot_distance_to_tumor_tls.pdf",
        )


def _run_destination(
    sample_list: list[str],
    *,
    merged_h5: Path,
    tables_dir: Path,
    spatial_pipeline_root: Path,
    spaceranger_root: str,
    mature_tls: set[str],
    output_pdf: Path,
    plot: bool,
) -> None:
    mdata = sc.read_h5ad(merged_h5)
    tls_polys = {
        sample: gpd.read_file(tables_dir / f"{sample}.tls_poly.geojson", driver="GeoJSON")
        for sample in sample_list
    }
    scale_factor_dict = {
        sample: load_spatial_metadata(sample, spaceranger_root=spaceranger_root)["scale_factor"]
        for sample in sample_list
    }
    plot_data_list = []
    for sample in sample_list:
        proportion_df = load_proportion_labels(sample, tables_dir=tables_dir)
        fdata = mdata[mdata.obs["sample"] == sample].copy()
        bcr_df = pd.read_csv(
            spatial_pipeline_root / sample / f"{sample}.redo.bcr.clone.tsv",
            sep="\t",
            index_col=0,
        )
        diameter = load_spatial_metadata(sample, spaceranger_root=spaceranger_root)["diameter"]
        plot_data_list.append(
            prepare_labeled_plot_data(fdata, bcr_df, proportion_df, diameter)
        )
    all_tls_counts_df, _, _ = collect_tls_clone_label_counts(
        plot_data_list, tls_polys, sample_list, scale_factor_dict
    )
    if "Lymphoid structure" in all_tls_counts_df.columns:
        all_tls_counts_df = all_tls_counts_df.drop(columns=["Lymphoid structure"])
    if plot:
        plot_tls_destination_barplot(
            all_tls_counts_df,
            mature_tls=mature_tls,
            output_path=output_pdf,
        )


def _run_max_tls(
    sample: str,
    *,
    merged_h5: Path,
    tables_dir: Path,
    spatial_pipeline_root: Path,
    spaceranger_root: str,
    fisher_pval_threshold: float,
    tls_cluster: int,
    plot_clustermap: bool,
    plot_pie: bool,
    figures_dir: Path,
) -> None:
    meta = load_spatial_metadata(sample, spaceranger_root=spaceranger_root)
    proportion_df = load_proportion_labels(sample, tables_dir=tables_dir)
    fdata = sc.read_h5ad(merged_h5)
    fdata = fdata[fdata.obs["sample"] == sample].copy()
    bcr_df = pd.read_csv(
        spatial_pipeline_root / sample / f"{sample}.redo.bcr.clone.tsv",
        sep="\t",
        index_col=0,
    )
    plot_data = prepare_labeled_plot_data(fdata, bcr_df, proportion_df, meta["diameter"])
    tls_polys = gpd.read_file(tables_dir / f"{sample}.tls_poly.geojson", driver="GeoJSON")
    clone_tls_prop = compute_clone_tls_proportions(
        plot_data, tls_polys, scale_factor=meta["scale_factor"], tls_cluster=tls_cluster
    )
    clone_tls_count = clone_tls_prop.mul(
        plot_data.groupby("clone")["8um_barcode"].nunique(), axis=0
    ).fillna(0)
    max_tls, _ = compute_max_tls(
        clone_tls_count, pval_threshold=fisher_pval_threshold
    )
    if plot_clustermap:
        plot_max_tls_clustermap(
            clone_tls_prop,
            compute_max_tls_from_proportions(clone_tls_prop),
            output_path=figures_dir / f"2_clustermap_max_tls_{sample}.pdf",
        )
    if plot_pie:
        plot_tls_pie_grid(
            plot_data,
            tls_polys,
            max_tls,
            sample=sample,
            scale_factor=meta["scale_factor"],
            output_path=figures_dir / f"2_pieplot_clone_in_TLS_{sample}.pdf",
        )


if __name__ == "__main__":
    main()
