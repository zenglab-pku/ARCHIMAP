#!/usr/bin/env python3
"""TLS DEG and phenotype pipeline for Figure 2.
"""

from __future__ import annotations

from importlib import import_module

import argparse
import json
import os
from pathlib import Path

import geopandas as gpd
import pandas as pd
import scanpy as sc

_mod_2_tls_deg_phenotype_plot = import_module("2_tls_deg_phenotype_plot")
plot_cell_type_boxplot = _mod_2_tls_deg_phenotype_plot.plot_cell_type_boxplot
plot_gene_spatial_scatter = _mod_2_tls_deg_phenotype_plot.plot_gene_spatial_scatter
plot_lr_heatmap = _mod_2_tls_deg_phenotype_plot.plot_lr_heatmap
plot_max_tls_clustermap = _mod_2_tls_deg_phenotype_plot.plot_max_tls_clustermap
plot_phenotype_boxplot = _mod_2_tls_deg_phenotype_plot.plot_phenotype_boxplot
plot_tls_maturity_spatial = _mod_2_tls_deg_phenotype_plot.plot_tls_maturity_spatial
plot_volcano = _mod_2_tls_deg_phenotype_plot.plot_volcano
_mod_2_tls_deg_phenotype = import_module("2_tls_deg_phenotype")
B_MARKERS = _mod_2_tls_deg_phenotype.B_MARKERS
SAMPLE_LIST = _mod_2_tls_deg_phenotype.SAMPLE_LIST
add_barcode_columns = _mod_2_tls_deg_phenotype.add_barcode_columns
aggregate_um = _mod_2_tls_deg_phenotype.aggregate_um
build_phenotype_plot_df = _mod_2_tls_deg_phenotype.build_phenotype_plot_df
compute_cell_type_stats = _mod_2_tls_deg_phenotype.compute_cell_type_stats
compute_clone_tls_counts = _mod_2_tls_deg_phenotype.compute_clone_tls_counts
compute_lr_matrix = _mod_2_tls_deg_phenotype.compute_lr_matrix
compute_max_tls = _mod_2_tls_deg_phenotype.compute_max_tls
extract_deg_table = _mod_2_tls_deg_phenotype.extract_deg_table
extract_max_tls_anndata = _mod_2_tls_deg_phenotype.extract_max_tls_anndata
run_rank_genes = _mod_2_tls_deg_phenotype.run_rank_genes
score_b_cell_markers = _mod_2_tls_deg_phenotype.score_b_cell_markers
volcano_plot_data = _mod_2_tls_deg_phenotype.volcano_plot_data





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
DEG_TLS_SAMPLES = ["libHD078C8", "libHD079C9"]
MATURE_TLS_BY_SAMPLE = {
    "libHD078C8": "TLS_4",
    "libHD079C9": "TLS_1",
    "libHD085B5": "TLS_2",
}
MERGED_H5 = _resolve("1_hd_ffpe/10_TLS/h5_files/tls_merged_clustered.h5")
TABLES_DIR = _resolve("1_hd_ffpe/10_TLS/tables")
FIGURES_DIR = _resolve("1_hd_ffpe/10_TLS/figures/Figure_2")
DATA_DIR = _resolve("1_hd_ffpe/10_TLS/data")
SPATIAL_PIPELINE_ROOT = _resolve("spatial_pipeline")
SPACERANGER_ROOT = _resolve(
    "VisiumHD/hd_spacseq/haorui/new_spaceranger_out/chang_hd_out/spaceranger",
    root=EXTERNAL_DATA_ROOT,
)
LR_NETWORK_CSV = DATA_DIR / "lr_network_nichenet.csv"
FISHER_PVAL_THRESHOLD = 0.2
TUMOR_CLUSTERS = [4, 6, 7]
INTEREST_GENE = "CXCL14"
LR_BANDWIDTH = 1e1
LR_CUTOFF = 0.0
TLS_H5_FILES = [
    _resolve(f"1_hd_ffpe/10_TLS/h5_files/{sid}.tls.h5") for sid in DEG_TLS_SAMPLES
]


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
    lr_network_csv = LR_NETWORK_CSV
    fisher_pval_threshold = FISHER_PVAL_THRESHOLD
    tumor_clusters = TUMOR_CLUSTERS
    interest_gene = INTEREST_GENE
    lr_bandwidth = LR_BANDWIDTH
    lr_cutoff = LR_CUTOFF

    parser = argparse.ArgumentParser(description="TLS DEG and phenotype Figure 2 pipeline")
    subparsers = parser.add_subparsers(dest="command", required=True)

    max_tls_parser = subparsers.add_parser("max-tls", help="Assign dominant TLS and run DEG")
    max_tls_parser.add_argument("--sample", default=None)
    max_tls_parser.add_argument("--plot-volcano", action="store_true")
    max_tls_parser.add_argument("--plot-spatial", action="store_true")

    deg_parser = subparsers.add_parser("deg", help="Run TLS mature vs developing DEG")
    deg_parser.add_argument("--output-mature", type=Path, default=data_dir / "lymph_typing_deg.mature.csv")
    deg_parser.add_argument("--output-develop", type=Path, default=data_dir / "lymph_typing_deg.develop.csv")
    deg_parser.add_argument("--plot-volcano", action="store_true")

    lr_parser = subparsers.add_parser("ligand-receptor", help="Compute LR spatial correlations")
    lr_parser.add_argument("--sample", default=None)
    lr_parser.add_argument("--output-csv", type=Path, default=None)
    lr_parser.add_argument("--plot-heatmap", action="store_true")

    phenotype_parser = subparsers.add_parser("phenotype", help="Plot B-cell phenotype by TLS maturity")
    phenotype_parser.add_argument("--sample", default=None)
    phenotype_parser.add_argument("--plot", action="store_true")

    celltype_parser = subparsers.add_parser("celltype", help="Plot cell-type composition by TLS maturity")
    celltype_parser.add_argument("--plot", action="store_true")
    celltype_parser.add_argument("--output-csv", type=Path, default=data_dir / "Fig S4.D subtype_mature_vs_immature_tls.csv")

    cxcl14_parser = subparsers.add_parser("cxcl14", help="Plot CXCL14 spatial expression")
    cxcl14_parser.add_argument("--sample", default=None)
    cxcl14_parser.add_argument("--plot", action="store_true")

    args = _resolve_arg_paths(_fill_sample_defaults(parser.parse_args()))
    figures_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)

    if args.command == "max-tls":
        _run_max_tls_deg(
            args.sample,
            merged_h5=merged_h5,
            tables_dir=tables_dir,
            spatial_pipeline_root=spatial_pipeline_root,
            spaceranger_root=spaceranger_root,
            fisher_pval_threshold=fisher_pval_threshold,
            tumor_clusters=tumor_clusters,
            plot_volcano=args.plot_volcano,
            plot_spatial=args.plot_spatial,
            figures_dir=figures_dir,
        )
    elif args.command == "deg":
        _run_tls_deg(
            output_mature=args.output_mature,
            output_develop=args.output_develop,
            plot_volcano=args.plot_volcano,
            figures_dir=figures_dir,
        )
    elif args.command == "ligand-receptor":
        _run_ligand_receptor(
            args.sample,
            merged_h5=merged_h5,
            lr_network_csv=lr_network_csv,
            spaceranger_root=spaceranger_root,
            lr_bandwidth=lr_bandwidth,
            lr_cutoff=lr_cutoff,
            output_csv=args.output_csv,
            plot_heatmap=args.plot_heatmap,
            figures_dir=figures_dir,
        )
    elif args.command == "phenotype":
        _run_phenotype(
            args.sample,
            merged_h5=merged_h5,
            tables_dir=tables_dir,
            spatial_pipeline_root=spatial_pipeline_root,
            spaceranger_root=spaceranger_root,
            fisher_pval_threshold=fisher_pval_threshold,
            plot=args.plot,
            figures_dir=figures_dir,
            data_dir=data_dir,
        )
    elif args.command == "celltype":
        _run_celltype(
            plot=args.plot,
            output_csv=args.output_csv,
            figures_dir=figures_dir,
            data_dir=data_dir,
        )
    elif args.command == "cxcl14":
        _run_cxcl14(
            args.sample,
            merged_h5=merged_h5,
            spaceranger_root=spaceranger_root,
            interest_gene=interest_gene,
            plot=args.plot,
            figures_dir=figures_dir,
        )


def _load_spatial_metadata(sample: str, spaceranger_root: str) -> dict[str, float]:
    json_path = (
        Path(spaceranger_root)
        / sample
        / "outs/binned_outputs/square_002um/spatial/scalefactors_json.json"
    )
    with open(json_path) as handle:
        meta = json.load(handle)
    return {"scale_factor": meta["tissue_hires_scalef"], "diameter": meta["spot_diameter_fullres"]}


def _prepare_plot_data(
    sample: str,
    *,
    merged_h5: Path,
    tables_dir: Path,
    spatial_pipeline_root: Path,
    spaceranger_root: str,
) -> tuple[sc.AnnData, pd.DataFrame, gpd.GeoDataFrame, dict[str, float]]:
    meta = _load_spatial_metadata(sample, spaceranger_root)
    proportion_df = pd.read_csv(
        tables_dir / f"{sample}.bcr.proportion_labels.tsv", sep="\t", index_col=0
    )
    fdata = sc.read_h5ad(merged_h5)
    fdata = fdata[fdata.obs["sample"] == sample].copy()
    bcr_df = pd.read_csv(
        spatial_pipeline_root / sample / f"{sample}.redo.bcr.clone.tsv",
        sep="\t",
        index_col=0,
    )
    merge_df = aggregate_um(fdata, bcr_df, diameter=meta["diameter"] * 4)
    merge_df = add_barcode_columns(merge_df, meta["diameter"])
    cluster_to_label = {
        cluster_id: label
        for cluster_id, label in zip(
            proportion_df["cluster_label"].unique(),
            ["Tumor infiltrating", "Tumor border", "Lymphoid structure", "Mucosal response"],
        )
    }
    merge_df["clone_label"] = merge_df["clone"].map(
        proportion_df["cluster_label"].map(cluster_to_label)
    )
    plot_data = merge_df.dropna().copy()
    tls_polys = gpd.read_file(tables_dir / f"{sample}.tls_poly.geojson", driver="GeoJSON")
    return fdata, plot_data, tls_polys, meta


def _run_max_tls_deg(
    sample: str,
    *,
    merged_h5: Path,
    tables_dir: Path,
    spatial_pipeline_root: Path,
    spaceranger_root: str,
    fisher_pval_threshold: float,
    tumor_clusters: list[int],
    plot_volcano: bool,
    plot_spatial: bool,
    figures_dir: Path,
) -> None:
    fdata, plot_data, tls_polys, meta = _prepare_plot_data(
        sample,
        merged_h5=merged_h5,
        tables_dir=tables_dir,
        spatial_pipeline_root=spatial_pipeline_root,
        spaceranger_root=spaceranger_root,
    )
    count_df = compute_clone_tls_counts(
        plot_data,
        tls_polys,
        scale_factor=meta["scale_factor"],
    )
    max_tls, _ = compute_max_tls(count_df, pval_threshold=fisher_pval_threshold)
    proportion_df = count_df.div(count_df.sum(axis=1), axis=0)
    plot_max_tls_clustermap(
        proportion_df,
        max_tls,
        output_path=figures_dir / f"2_clustermap_max_tls_deg_{sample}.pdf" if plot_volcano else None,
    )

    mature_tls = MATURE_TLS_BY_SAMPLE.get(sample)
    max_data_dict = extract_max_tls_anndata(
        fdata,
        plot_data,
        max_tls,
        tumor_clusters=tumor_clusters,
        mature_tls=mature_tls,
    )
    if not max_data_dict:
        return
    max_data = sc.concat(list(max_data_dict.values()))
    max_data.obs_names_make_unique()
    if plot_spatial:
        plot_tls_maturity_spatial(
            max_data,
            scale_factor=meta["scale_factor"],
            output_path=figures_dir / f"2_spatial_max_tls_{sample}.pdf",
        )
    max_data = run_rank_genes(max_data, groupby="TLS")
    if plot_volcano:
        volcano_df = volcano_plot_data(max_data, "Mature")
        plot_volcano(
            volcano_df,
            output_path=figures_dir / f"2_volcano_deg_tumor_region_{sample}.pdf",
        )


def _run_tls_deg(
    *,
    output_mature: Path,
    output_develop: Path,
    plot_volcano: bool,
    figures_dir: Path,
) -> None:
    tls_data = sc.concat([sc.read_h5ad(path) for path in TLS_H5_FILES])
    tls_data = tls_data[:, ~tls_data.var_names.str.startswith("MT-")].copy()
    sc.pp.normalize_total(tls_data, target_sum=1e4, inplace=True)
    sc.tl.rank_genes_groups(tls_data, groupby="tls_type", method="t-test")
    extract_deg_table(tls_data, "mature").to_csv(output_mature)
    extract_deg_table(tls_data, "develop").to_csv(output_develop)
    if plot_volcano:
        volcano_df = volcano_plot_data(tls_data, "mature")
        plot_volcano(
            volcano_df,
            group_label_up="Up in mature",
            group_label_down="Up in developing",
            invert_x=False,
            output_path=figures_dir / "deg.pdf",
        )


def _run_ligand_receptor(
    sample: str,
    *,
    merged_h5: Path,
    lr_network_csv: Path,
    spaceranger_root: str,
    lr_bandwidth: float,
    lr_cutoff: float,
    output_csv: Path | None,
    plot_heatmap: bool,
    figures_dir: Path,
) -> None:
    fdata = sc.read_h5ad(merged_h5)
    fdata = fdata[fdata.obs["sample"] == sample].copy()
    sc.pp.normalize_total(fdata, target_sum=1e4)
    lr_network = pd.read_csv(lr_network_csv, index_col=0)
    lr_df = compute_lr_matrix(
        fdata, lr_network, l=lr_bandwidth, cut_off=lr_cutoff
    )
    out = output_csv or figures_dir / f"lr_corr_{sample}.csv"
    lr_df.to_csv(out, index=False)
    if plot_heatmap and not lr_df.empty:
        pivot_df = lr_df.pivot(index="ligand", columns="receptor", values="score")
        plot_lr_heatmap(pivot_df, output_path=figures_dir / f"2_lr_heatmap_{sample}.pdf")


def _run_phenotype(
    sample: str,
    *,
    merged_h5: Path,
    tables_dir: Path,
    spatial_pipeline_root: Path,
    spaceranger_root: str,
    fisher_pval_threshold: float,
    plot: bool,
    figures_dir: Path,
    data_dir: Path,
) -> None:
    fdata, plot_data, tls_polys, meta = _prepare_plot_data(
        sample,
        merged_h5=merged_h5,
        tables_dir=tables_dir,
        spatial_pipeline_root=spatial_pipeline_root,
        spaceranger_root=spaceranger_root,
    )
    score_b_cell_markers(fdata)
    count_df = compute_clone_tls_counts(plot_data, tls_polys, scale_factor=meta["scale_factor"])
    max_tls, _ = compute_max_tls(count_df, pval_threshold=fisher_pval_threshold)
    phenotype_cols = [col for col in B_MARKERS if col in plot_data.columns]
    if not phenotype_cols:
        phenotype_cols = [col for col in plot_data.columns if col in B_MARKERS]
    plot_df = build_phenotype_plot_df(plot_data, max_tls, sample, phenotype_cols)
    phenotype_csv = data_dir / f"Fig S4 G phenotype_{sample}.csv"
    plot_df.to_csv(phenotype_csv, sep=",", index=False)
    if plot:
        plot_phenotype_boxplot(
            plot_df,
            output_path=figures_dir / f"2_phenotype_boxplot_{sample}.pdf",
        )


def _run_celltype(
    *,
    plot: bool,
    output_csv: Path,
    figures_dir: Path,
    data_dir: Path,
) -> None:
    plot_df = pd.read_csv(data_dir / "Fig S4.C BCR.csv")
    plot_df_norm, pvals = compute_cell_type_stats(plot_df)
    mean_vals = plot_df_norm.groupby(["index", "TLS"])["value"].mean().unstack()
    mean_vals.to_csv(output_csv)
    if plot:
        plot_cell_type_boxplot(
            plot_df_norm,
            pvals,
            output_path=figures_dir / "2_boxplot_subtype_mature_vs_immature_tls.pdf",
        )


def _run_cxcl14(
    sample: str,
    *,
    merged_h5: Path,
    spaceranger_root: str,
    interest_gene: str,
    plot: bool,
    figures_dir: Path,
) -> None:
    meta = _load_spatial_metadata(sample, spaceranger_root)
    fdata = sc.read_h5ad(merged_h5)
    fdata = fdata[fdata.obs["sample"] == sample].copy()
    if plot and interest_gene in fdata.var_names:
        from PIL import Image

        image_path = (
            Path(spaceranger_root)
            / sample
            / "outs/binned_outputs/square_002um/spatial/tissue_hires_image.png"
        )
        plot_gene_spatial_scatter(
            fdata,
            interest_gene,
            image=Image.open(image_path),
            scale_factor=meta["scale_factor"],
            output_path=figures_dir / f"2_spatial_{interest_gene}_{sample}.pdf",
        )


if __name__ == "__main__":
    main()
