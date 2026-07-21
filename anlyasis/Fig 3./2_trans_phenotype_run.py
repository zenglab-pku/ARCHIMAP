#!/usr/bin/env python3
"""Microbiome BCR/TCR phenotype pipeline for Figure 3.
"""

from __future__ import annotations

from importlib import import_module

import argparse
import os
from pathlib import Path

import pandas as pd
import scanpy as sc

_mod_2_microbiome_phenotype = import_module("2_trans_phenotype")
CloneGroupSpec = _mod_2_microbiome_phenotype.CloneGroupSpec
KeptOthersDegConfig = _mod_2_microbiome_phenotype.KeptOthersDegConfig
NicheDegConfig = _mod_2_microbiome_phenotype.NicheDegConfig
annotate_plot_df_with_fibro = _mod_2_microbiome_phenotype.annotate_plot_df_with_fibro
annotate_prepost_deg_groups = _mod_2_microbiome_phenotype.annotate_prepost_deg_groups
build_fibro_markers = _mod_2_microbiome_phenotype.build_fibro_markers
build_fibro_myofibro_crosstab = _mod_2_microbiome_phenotype.build_fibro_myofibro_crosstab
ensure_dir = _mod_2_microbiome_phenotype.ensure_dir
filter_expand_clones = _mod_2_microbiome_phenotype.filter_expand_clones
join_prepost_tables = _mod_2_microbiome_phenotype.join_prepost_tables
load_json_dict = _mod_2_microbiome_phenotype.load_json_dict
load_merged_adata = _mod_2_microbiome_phenotype.load_merged_adata
load_receptor_tables = _mod_2_microbiome_phenotype.load_receptor_tables
prepare_stacked_bar_data = _mod_2_microbiome_phenotype.prepare_stacked_bar_data
run_kept_others_deg = _mod_2_microbiome_phenotype.run_kept_others_deg
run_niche_deg = _mod_2_microbiome_phenotype.run_niche_deg
save_deg_outputs = _mod_2_microbiome_phenotype.save_deg_outputs
score_fibro_clusters = _mod_2_microbiome_phenotype.score_fibro_clusters
compute_fibro_counts = _mod_2_microbiome_phenotype.compute_fibro_counts
build_clone_plot_df = _mod_2_microbiome_phenotype.build_clone_plot_df
_mod_2_microbiome_phenotype_plot = import_module("2_microbiome_phenotype_plot")
plot_fibro_heatmap = _mod_2_microbiome_phenotype_plot.plot_fibro_heatmap
plot_fibro_spatial = _mod_2_microbiome_phenotype_plot.plot_fibro_spatial
plot_fibro_stacked_bar = _mod_2_microbiome_phenotype_plot.plot_fibro_stacked_bar
plot_prepost_deg_scatter = _mod_2_microbiome_phenotype_plot.plot_prepost_deg_scatter
plot_volcano = _mod_2_microbiome_phenotype_plot.plot_volcano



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



def main() -> None:
    work_dir = _resolve('1_hd_ffpe/13_PD1')
    h5ad = work_dir / "h5_files/pd1_merged_clustered_cleaned.h5"
    data_dir = work_dir / "data"
    temp_dir = work_dir / "_temp"
    figures_dir = work_dir / "figures"
    figures_other = figures_dir / "Other"
    zhang_deg = data_dir / "zemin_zhang_fibro_deg.csv"
    diameter_json = data_dir / "diameter_dict.json"
    go_gene_set_2021 = "GO_Biological_Process_2021"
    go_gene_set_2023 = "GO_Biological_Process_2023"
    spatial_samples = {
        "libHD119B11": {
            "full_roi": (21000, 8500, 4000, 4000),
            "roi_xlim": (21000, 25000),
            "roi_ylim": (8500, 12500),
        },
        "libHD126C8": {
            "full_roi": (16000, 13500, 4000, 4000),
            "roi_xlim": (16000, 20000),
            "roi_ylim": (13500, 17500),
        },
    }

    parser = argparse.ArgumentParser(description="Microbiome phenotype Figure 3 pipeline")
    subparsers = parser.add_subparsers(dest="command", required=True)

    niche_parser = subparsers.add_parser("niche-deg", help="Run niche clone-group DEG")
    niche_parser.add_argument("--comparison", required=True)
    niche_parser.add_argument("--plot-volcano", action="store_true")
    niche_parser.add_argument("--run-go", action="store_true")

    trace_parser = subparsers.add_parser("trace-deg", help="Run fibroblast trace DEG")
    trace_parser.add_argument("--comparison", required=True)
    trace_parser.add_argument("--run-go", action="store_true")

    prepost_parser = subparsers.add_parser(
        "prepost-scatter", help="Plot before/after DEG concordance"
    )
    prepost_parser.add_argument("--mode", choices=["kept_others", "response"], default="kept_others")
    prepost_parser.add_argument("--plot", action="store_true")

    fibro_parser = subparsers.add_parser("fibro-classify", help="Score fibroblast subtypes")
    fibro_parser.add_argument("--output-h5ad", type=Path, default=None)

    bars_parser = subparsers.add_parser("fibro-bars", help="Plot fibroblast stacked bars")
    bars_parser.add_argument(
        "--mode",
        choices=["normalized_total", "count", "proportion"],
        default="normalized_total",
    )
    bars_parser.add_argument("--plot", action="store_true")

    spatial_parser = subparsers.add_parser("fibro-spatial", help="Plot fibro spatial maps")
    spatial_parser.add_argument("--sample", required=True)
    spatial_parser.add_argument("--view", choices=["full", "roi"], default="full")
    spatial_parser.add_argument("--plot", action="store_true")

    heatmap_parser = subparsers.add_parser("fibro-heatmap", help="Plot myofibro heatmaps")
    heatmap_parser.add_argument("--timepoint", choices=["merged", "before", "after"], default="merged")
    heatmap_parser.add_argument("--plot", action="store_true")

    all_parser = subparsers.add_parser("all", help="Run primary exported panels")
    all_parser.add_argument("--skip-go", action="store_true")

    args = parser.parse_args()
    ensure_dir(temp_dir)
    ensure_dir(figures_other)

    diameter_dict = load_json_dict(diameter_json)
    mdata = load_merged_adata(h5ad)

    if args.command == "niche-deg":
        _run_niche_deg_command(
            args.comparison,
            mdata,
            data_dir,
            diameter_dict,
            temp_dir,
            figures_dir,
            plot_volcano=args.plot_volcano,
            run_go=args.run_go,
            go_gene_set=go_gene_set_2021,
        )
    elif args.command == "trace-deg":
        _run_trace_deg_command(
            args.comparison,
            mdata,
            data_dir,
            diameter_dict,
            temp_dir,
            run_go=args.run_go,
            go_gene_set=go_gene_set_2023,
        )
    elif args.command == "prepost-scatter":
        _run_prepost_scatter(args.mode, temp_dir, figures_other, plot=args.plot)
    elif args.command == "fibro-classify":
        _run_fibro_classify(mdata, zhang_deg, args.output_h5ad)
    elif args.command == "fibro-bars":
        _run_fibro_bars(mdata, zhang_deg, figures_other, mode=args.mode, plot=args.plot)
    elif args.command == "fibro-spatial":
        _run_fibro_spatial(
            mdata,
            data_dir,
            spatial_samples,
            figures_other,
            sample=args.sample,
            view=args.view,
            plot=args.plot,
        )
    elif args.command == "fibro-heatmap":
        _run_fibro_heatmap(mdata, data_dir, figures_other, timepoint=args.timepoint, plot=args.plot)
    elif args.command == "all":
        _run_all(
            mdata,
            data_dir,
            diameter_dict,
            temp_dir,
            figures_dir,
            figures_other,
            zhang_deg,
            spatial_samples,
            skip_go=args.skip_go,
            go_gene_set_2021=go_gene_set_2021,
            go_gene_set_2023=go_gene_set_2023,
        )

def _niche_deg_configs() -> dict[str, NicheDegConfig]:
    """Return named niche DEG configurations from the phenotype notebook."""
    shared_pre = CloneGroupSpec("Pre-Only", expand_values=["Pre-Only"], timepoint="before")
    shared_post = CloneGroupSpec(
        "Shared",
        expand_values=["Post", "Shared", "Pre"],
        timepoint="before",
    )
    return {
        "microbial_bcr_response": NicheDegConfig(
            name="microbial_bcr_response",
            receptor="bcr",
            niches=["Microbial Infiltrated Malignant"],
            cluster_name="Microbial Response Malignant",
            groups=[
                CloneGroupSpec("response", timepoint="before", response="response"),
                CloneGroupSpec("non-response", timepoint="before", response="non-response"),
            ],
            ref_group="response",
            output_stem="deg_microbial_malignant_bcr_response_vs_non_response",
        ),
        "microbial_bcr_pre_shared": NicheDegConfig(
            name="microbial_bcr_pre_shared",
            receptor="bcr",
            niches=["Microbial Infiltrated Malignant"],
            cluster_name="Microbial Response Malignant",
            groups=[shared_pre, shared_post],
            ref_group="Shared",
            exclude_ig_genes=True,
            output_stem="deg_microbial_malignant_bcr_pre_vs_shared",
        ),
        "mucosal_bcr_pre_shared": NicheDegConfig(
            name="mucosal_bcr_pre_shared",
            receptor="bcr",
            niches=["Mucosal Epithelial"],
            cluster_name="Mucosal Epithelial",
            groups=[shared_pre, shared_post],
            ref_group="Shared",
            exclude_ig_genes=True,
            output_stem="deg_mucosal_epithelial_bcr_pre_vs_shared",
        ),
        "stressed_tcr_pre_shared": NicheDegConfig(
            name="stressed_tcr_pre_shared",
            receptor="tcr",
            niches=["Stressed Malignant"],
            cluster_name="Stressed Malignant",
            groups=[shared_pre, shared_post],
            ref_group="Shared",
            output_stem="deg_stressed_malignant_tcr_pre_vs_shared",
        ),
        "fibro_tcr_pre_shared": NicheDegConfig(
            name="fibro_tcr_pre_shared",
            receptor="tcr",
            niches=["Fibroblasts"],
            cluster_contains="Fibroblasts",
            groups=[shared_pre, shared_post],
            ref_group="Shared",
            output_stem="deg_before_fibroblasts_tcr_Shared_vs_Only",
        ),
    }


def _trace_deg_configs() -> dict[str, KeptOthersDegConfig]:
    """Return named trace/fibro DEG configurations."""
    kept = CloneGroupSpec("Kept", expand_type_values=["Kept"])
    lost = CloneGroupSpec("Lost", expand_type_values=["Lost"])
    new = CloneGroupSpec("New", expand_type_values=["Lost"], timepoint="after")
    return {
        "after_kept_vs_new": KeptOthersDegConfig(
            name="after_kept_vs_new",
            receptor="tcr",
            niches=["Fibroblasts"],
            groups=[new, kept],
            comparison_mode="pairwise",
            ref_group="Kept",
            output_stem="deg_after_fibroblasts_tcr_Kept_vs_New",
        ),
        "after_kept_vs_others": KeptOthersDegConfig(
            name="after_kept_vs_others",
            receptor="tcr",
            niches=["Fibroblasts"],
            groups=[lost, kept],
            comparison_mode="kept_vs_others",
            ref_group="Kept",
            output_stem="deg_after_fibroblasts_tcr_Kept_vs_Others",
        ),
        "before_kept_vs_lost": KeptOthersDegConfig(
            name="before_kept_vs_lost",
            receptor="tcr",
            niches=["Fibroblasts"],
            groups=[lost, kept],
            comparison_mode="pairwise",
            ref_group="Kept",
            output_stem="deg_before_fibroblasts_tcr_Kept_vs_Lost",
        ),
        "before_kept_vs_others": KeptOthersDegConfig(
            name="before_kept_vs_others",
            receptor="tcr",
            niches=["Fibroblasts"],
            groups=[lost, kept],
            comparison_mode="kept_vs_others",
            ref_group="Kept",
            output_stem="deg_before_fibroblasts_tcr_Kept_vs_Others",
        ),
    }


def _run_niche_deg_command(
    comparison: str,
    mdata: sc.AnnData,
    data_dir: Path,
    diameter_dict: dict,
    temp_dir: Path,
    figures_dir: Path,
    *,
    plot_volcano: bool,
    run_go: bool,
    go_gene_set: str,
) -> None:
    configs = _niche_deg_configs()
    if comparison not in configs:
        raise SystemExit(f"Unknown comparison: {comparison}")
    config = configs[comparison]
    tables = load_receptor_tables(data_dir, config.receptor)
    adata, deg_df = run_niche_deg(mdata, tables, diameter_dict, config)
    stem = config.output_stem or config.name
    csv_path = temp_dir / f"{stem}.csv"
    save_deg_outputs(
        deg_df,
        csv_path,
        run_go=run_go,
        go_prefix=temp_dir / stem,
        gene_set=go_gene_set,
    )
    if plot_volcano:
        ref = config.ref_group or config.groups[-1].label
        plot_volcano(
            deg_df,
            ref_group=ref,
            up_label=f"Up in {ref}",
            down_label=f"Up in other",
            output_path=str(figures_dir / f"3_volcano_{stem}.pdf"),
        )


def _run_trace_deg_command(
    comparison: str,
    mdata: sc.AnnData,
    data_dir: Path,
    diameter_dict: dict,
    temp_dir: Path,
    *,
    run_go: bool,
    go_gene_set: str,
) -> None:
    configs = _trace_deg_configs()
    if comparison not in configs:
        raise SystemExit(f"Unknown comparison: {comparison}")
    config = configs[comparison]
    tables = load_receptor_tables(data_dir, config.receptor)
    _adata, deg_df, _plot_df = run_kept_others_deg(mdata, tables, diameter_dict, config)
    stem = config.output_stem or config.name
    save_deg_outputs(
        deg_df,
        temp_dir / f"{stem}.csv",
        run_go=run_go,
        go_prefix=temp_dir / stem,
        gene_set=go_gene_set,
    )


def _run_prepost_scatter(
    mode: str,
    temp_dir: Path,
    figures_other: Path,
    *,
    plot: bool,
) -> pd.DataFrame:
    if mode == "kept_others":
        before_df = pd.read_csv(temp_dir / "deg_before_fibroblasts_tcr_Kept_vs_Others.csv", index_col=0)
        after_df = pd.read_csv(temp_dir / "deg_after_fibroblasts_tcr_Kept_vs_Others.csv", index_col=0)
        plot_df = join_prepost_tables(before_df, after_df)
        plot_df = plot_df[(plot_df["logfc_before"].abs() < 10) & (plot_df["logfc_after"].abs() < 10)]
        plot_df = annotate_prepost_deg_groups(plot_df, mode="logfc")
        out_csv = temp_dir / "deg_fibroblasts_tcr_Kept_vs_Others_before_vs_after.csv"
        out_pdf = figures_other / "Fibroblasts_kept_others_DEGs_scatter.pdf"
    else:
        before_df = pd.read_csv(
            figures_other / "Fibroblasts_non-response_vs_response_all_bins.csv", index_col=0
        )
        after_df = pd.read_csv(
            figures_other / "Fibroblasts_after_non-response_vs_response_all_bins.csv", index_col=0
        )
        before_df = before_df.set_index("names")
        after_df = after_df.set_index("names")
        plot_df = join_prepost_tables(
            before_df,
            after_df,
            suffixes=("_before", "_after"),
        )
        plot_df = plot_df[plot_df["logfoldchanges_before"].abs() < 10]
        plot_df = annotate_prepost_deg_groups(
            plot_df,
            mode="score",
            logfc_before_col="logfoldchanges_before",
            logfc_after_col="logfoldchanges_after",
            padj_before_col="pvals_adj_before",
            padj_after_col="pvals_adj_after",
            score_before_col="scores_before",
            score_after_col="scores_after",
        )
        out_csv = figures_other / "Fibroblasts_non-response_vs_response_all_bins_before_after.csv"
        out_pdf = figures_other / "Fibroblasts_before_after_DEGs_scatter.pdf"
    plot_df.to_csv(out_csv)
    if plot:
        if mode == "kept_others":
            plot_prepost_deg_scatter(
                plot_df,
                x_col="logfc_before",
                y_col="logfc_after",
                output_path=str(out_pdf),
            )
        else:
            plot_prepost_deg_scatter(
                plot_df,
                x_col="logfoldchanges_before",
                y_col="logfoldchanges_after",
                xlim=(-4, 4),
                ylim=(-3, 5),
                highlight_gene=None,
                output_path=str(out_pdf),
            )
    return plot_df


def _run_fibro_classify(
    mdata: sc.AnnData,
    zhang_deg: Path,
    output_h5ad: Path | None,
) -> sc.AnnData:
    markers = build_fibro_markers(zhang_deg)
    scored = score_fibro_clusters(mdata, markers)
    if output_h5ad is not None:
        scored.write(output_h5ad)
    return scored


def _run_fibro_bars(
    mdata: sc.AnnData,
    zhang_deg: Path,
    figures_other: Path,
    *,
    mode: str,
    plot: bool,
) -> None:
    scored = score_fibro_clusters(mdata, build_fibro_markers(zhang_deg))
    counts = compute_fibro_counts(scored, fibro_only=(mode == "normalized_total"))
    if mode == "normalized_total":
        bar_data = prepare_stacked_bar_data(counts, scored, mode="normalized_total")
        ylabel = "Cell Proportion (to Total Cells)"
        out_csv = figures_other / "stacked_bar_fibro_class_normalized_by_slide_size.csv"
        out_pdf = figures_other / "stacked_bar_fibro_class_normalized_by_slide_size.pdf"
    elif mode == "count":
        bar_data = prepare_stacked_bar_data(counts, scored, mode="count")
        ylabel = "Cell Count"
        out_csv = figures_other / "stacked_bar_fibro_counts.csv"
        out_pdf = figures_other / "stacked_bar_fibro_class_count.pdf"
    else:
        bar_data = prepare_stacked_bar_data(counts, scored, mode="proportion")
        ylabel = "Proportion"
        out_csv = figures_other / "stacked_bar_fibro_proportion.csv"
        out_pdf = figures_other / "stacked_bar_fibro_class_proportion.pdf"
    bar_data.values.to_csv(out_csv)
    if plot:
        plot_fibro_stacked_bar(
            bar_data,
            ylabel=ylabel,
            mode_label="",
            output_path=str(out_pdf),
        )


def _build_fibro_plot_df(mdata: sc.AnnData, data_dir: Path) -> pd.DataFrame:
    tables = load_receptor_tables(data_dir, "tcr")
    expand_df = tables["expand_df"]
    cluster_df = tables["cluster_df"]
    receptor_df = tables["receptor_df"]
    group_clone_map = {
        "Lost": filter_expand_clones(
            expand_df,
            cluster_df,
            niches=["Fibroblasts"],
            spec=CloneGroupSpec("Lost", expand_type_values=["Lost"]),
        ),
        "Kept": filter_expand_clones(
            expand_df,
            cluster_df,
            niches=["Fibroblasts"],
            spec=CloneGroupSpec("Kept", expand_type_values=["Kept"]),
        ),
    }
    plot_df = build_clone_plot_df(receptor_df, group_clone_map)
    return annotate_plot_df_with_fibro(plot_df, mdata)


def _run_fibro_spatial(
    mdata: sc.AnnData,
    data_dir: Path,
    spatial_samples: dict,
    figures_other: Path,
    *,
    sample: str,
    view: str,
    plot: bool,
) -> None:
    scored = score_fibro_clusters(mdata, build_fibro_markers(data_dir / "zemin_zhang_fibro_deg.csv"))
    plot_df = _build_fibro_plot_df(scored, data_dir)
    cfg = spatial_samples.get(sample)
    if cfg is None:
        raise SystemExit(f"No spatial config for sample {sample}")
    if view == "full":
        out_pdf = figures_other / f"class_fibro_tcr_{sample}_full_view.pdf"
        plot_fibro_spatial(
            scored,
            plot_df,
            sample=sample,
            clone_groups=["Kept", "Lost"],
            roi_rect=cfg["full_roi"],
            output_path=str(out_pdf) if plot else None,
        )
    else:
        out_pdf = figures_other / f"class_fibro_tcr_{sample}_roi_view.pdf"
        plot_fibro_spatial(
            scored,
            plot_df,
            sample=sample,
            clone_groups=["Kept"],
            xlim=cfg["roi_xlim"],
            ylim=cfg["roi_ylim"],
            figsize=(2.95, 3),
            fibro_size=6,
            clone_size=10,
            clone_marker="o",
            output_path=str(out_pdf) if plot else None,
        )


def _run_fibro_heatmap(
    mdata: sc.AnnData,
    data_dir: Path,
    figures_other: Path,
    *,
    timepoint: str,
    plot: bool,
) -> None:
    scored = score_fibro_clusters(mdata, build_fibro_markers(data_dir / "zemin_zhang_fibro_deg.csv"))
    plot_df = _build_fibro_plot_df(scored, data_dir)
    if timepoint == "merged":
        _crosstab, heatmap, chi2, pval, dof = build_fibro_myofibro_crosstab(plot_df)
        title = f"Chi-square p-value: {pval:.2e}"
        out_pdf = figures_other / "class_fibro_tcr_before_after_merged_heatmap.pdf"
        if plot:
            plot_fibro_heatmap(heatmap, title=title, output_path=str(out_pdf))
    else:
        _crosstab, heatmap, chi2, pval, dof = build_fibro_myofibro_crosstab(
            plot_df, timepoint=timepoint
        )
        title = f"\nTimepoint: {timepoint.capitalize()}\nChi-square p-value: {pval:.2e}"
        out_pdf = figures_other / f"class_fibro_tcr_before_after_merged_heatmap_{timepoint}.pdf"
        if plot:
            plot_fibro_heatmap(heatmap, title=title, output_path=str(out_pdf))


def _run_all(
    mdata: sc.AnnData,
    data_dir: Path,
    diameter_dict: dict,
    temp_dir: Path,
    figures_dir: Path,
    figures_other: Path,
    zhang_deg: Path,
    spatial_samples: dict,
    *,
    skip_go: bool,
    go_gene_set_2021: str,
    go_gene_set_2023: str,
) -> None:
    """Run the primary exported panels from all four notebooks."""
    _run_niche_deg_command(
        "microbial_bcr_response",
        mdata,
        data_dir,
        diameter_dict,
        temp_dir,
        figures_dir,
        plot_volcano=True,
        run_go=not skip_go,
        go_gene_set=go_gene_set_2021,
    )
    _run_niche_deg_command(
        "microbial_bcr_pre_shared",
        mdata,
        data_dir,
        diameter_dict,
        temp_dir,
        figures_dir,
        plot_volcano=True,
        run_go=not skip_go,
        go_gene_set=go_gene_set_2021,
    )
    for comparison in _trace_deg_configs():
        _run_trace_deg_command(
            comparison,
            mdata,
            data_dir,
            diameter_dict,
            temp_dir,
            run_go=not skip_go,
            go_gene_set=go_gene_set_2023,
        )
    _run_prepost_scatter("kept_others", temp_dir, figures_other, plot=True)
    _run_fibro_bars(mdata, zhang_deg, figures_other, mode="normalized_total", plot=True)
    _run_fibro_bars(mdata, zhang_deg, figures_other, mode="count", plot=True)
    _run_fibro_bars(mdata, zhang_deg, figures_other, mode="proportion", plot=True)
    for sample, _cfg in spatial_samples.items():
        _run_fibro_spatial(
            mdata, data_dir, spatial_samples, figures_other, sample=sample, view="full", plot=True
        )
        _run_fibro_spatial(
            mdata, data_dir, spatial_samples, figures_other, sample=sample, view="roi", plot=True
        )
    _run_fibro_heatmap(mdata, data_dir, figures_other, timepoint="merged", plot=True)
    for tpoint in ("before", "after"):
        _run_fibro_heatmap(mdata, data_dir, figures_other, timepoint=tpoint, plot=True)


if __name__ == "__main__":
    main()
