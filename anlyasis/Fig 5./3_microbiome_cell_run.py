#!/usr/bin/env python3
"""Microbiome–cell niche pipeline for Figure 5.
"""

from __future__ import annotations

from importlib import import_module

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
import scanpy as sc

_mod_3_microbiome_cell = import_module("3_microbiome_cell")
aggregate_condition_sum_df = _mod_3_microbiome_cell.aggregate_condition_sum_df
aggregate_tumor_region_counts = _mod_3_microbiome_cell.aggregate_tumor_region_counts
build_avail_micro_df = _mod_3_microbiome_cell.build_avail_micro_df
build_micro_adata_from_tsv = _mod_3_microbiome_cell.build_micro_adata_from_tsv
build_niche_sum_matrix = _mod_3_microbiome_cell.build_niche_sum_matrix
build_prepost_count_df = _mod_3_microbiome_cell.build_prepost_count_df
build_pseudo_bulk = _mod_3_microbiome_cell.build_pseudo_bulk
chi2_genus_l2fc = _mod_3_microbiome_cell.chi2_genus_l2fc
chi2_niche_distribution = _mod_3_microbiome_cell.chi2_niche_distribution
compare_tumor_regions = _mod_3_microbiome_cell.compare_tumor_regions
cluster_order_from_clustermap = _mod_3_microbiome_cell.cluster_order_from_clustermap
cluster_total_count_stats = _mod_3_microbiome_cell.cluster_total_count_stats
compute_microbe_niche_enrichment = _mod_3_microbiome_cell.compute_microbe_niche_enrichment
compute_niche_prepost_dot_df = _mod_3_microbiome_cell.compute_niche_prepost_dot_df
compute_prepost_de_ranked = _mod_3_microbiome_cell.compute_prepost_de_ranked
compute_sample_total_counts = _mod_3_microbiome_cell.compute_sample_total_counts
ensure_dir = _mod_3_microbiome_cell.ensure_dir
fit_lda_response_before = _mod_3_microbiome_cell.fit_lda_response_before
kruskal_mannwhitney_lda = _mod_3_microbiome_cell.kruskal_mannwhitney_lda
lda_projection_ttest = _mod_3_microbiome_cell.lda_projection_ttest
load_micro_data = _mod_3_microbiome_cell.load_micro_data
malignant_lach_correlation_data = _mod_3_microbiome_cell.malignant_lach_correlation_data
prepare_micro_data = _mod_3_microbiome_cell.prepare_micro_data
pseudo_bulk_response_de = _mod_3_microbiome_cell.pseudo_bulk_response_de
rank_genes_by_response = _mod_3_microbiome_cell.rank_genes_by_response
rank_genes_groups_to_df = _mod_3_microbiome_cell.rank_genes_groups_to_df
rank_genes_timepoint = _mod_3_microbiome_cell.rank_genes_timepoint
run_niche_de_micro = _mod_3_microbiome_cell.run_niche_de_micro
select_de_features_from_niche_tables = _mod_3_microbiome_cell.select_de_features_from_niche_tables
spatial_positive_mask = _mod_3_microbiome_cell.spatial_positive_mask
split_avail_micro_by_condition = _mod_3_microbiome_cell.split_avail_micro_by_condition
two_way_anova_total_microbiome = _mod_3_microbiome_cell.two_way_anova_total_microbiome
_mod_3_microbiome_cell_plot = import_module("3_microbiome_cell_plot")
plot_anova_total_microbiome = _mod_3_microbiome_cell_plot.plot_anova_total_microbiome
plot_cluster_dotplot = _mod_3_microbiome_cell_plot.plot_cluster_dotplot
plot_dual_genus_spatial = _mod_3_microbiome_cell_plot.plot_dual_genus_spatial
plot_genus_bubble = _mod_3_microbiome_cell_plot.plot_genus_bubble
plot_lda_effect_bar = _mod_3_microbiome_cell_plot.plot_lda_effect_bar
plot_lda_response_panel = _mod_3_microbiome_cell_plot.plot_lda_response_panel
plot_malignant_lach_scatter = _mod_3_microbiome_cell_plot.plot_malignant_lach_scatter
plot_niche_de_heatmap = _mod_3_microbiome_cell_plot.plot_niche_de_heatmap
plot_niche_distribution_heatmap = _mod_3_microbiome_cell_plot.plot_niche_distribution_heatmap
plot_niche_fold_change_arrows = _mod_3_microbiome_cell_plot.plot_niche_fold_change_arrows
plot_niche_fold_change_bubble = _mod_3_microbiome_cell_plot.plot_niche_fold_change_bubble
plot_niche_stacked_bar = _mod_3_microbiome_cell_plot.plot_niche_stacked_bar
plot_prepost_de_scatter = _mod_3_microbiome_cell_plot.plot_prepost_de_scatter
plot_prepost_paired_boxplot = _mod_3_microbiome_cell_plot.plot_prepost_paired_boxplot
plot_tumor_region_boxplot = _mod_3_microbiome_cell_plot.plot_tumor_region_boxplot
plot_volcano = _mod_3_microbiome_cell_plot.plot_volcano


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



SAMPLE_BEFORE = "P02_before_response"
SAMPLE_AFTER = "P02_after_response"


def build_parser() -> argparse.ArgumentParser:
    """Return CLI subcommands for the Figure 5 pipeline."""
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="step", required=True)

    build = sub.add_parser("build-micro-h5ad", help="Build aligned microbiome AnnData.")
    build.add_argument("--micro-tsv", type=Path, required=True)
    build.add_argument("--merged-h5", type=Path, required=True)
    build.add_argument("--output-h5ad", type=Path, required=True)

    anova = sub.add_parser("total-anova", help="Two-way ANOVA of total microbiome counts.")
    anova.add_argument("--micro-h5ad", type=Path, required=True)
    anova.add_argument("--output-pdf", type=Path, required=True)

    tumor = sub.add_parser("tumor-bubble", help="Genus bubble plot Tumor vs Non-Tumor.")
    tumor.add_argument("--micro-h5ad", type=Path, required=True)
    tumor.add_argument("--output-pdf", type=Path, required=True)
    tumor.add_argument("--top-n", type=int, default=200)

    niche = sub.add_parser("niche-heatmap", help="Niche distribution heatmap.")
    niche.add_argument("--micro-h5ad", type=Path, required=True)
    niche.add_argument("--subset", choices=["all", "before", "after"], default="all")
    niche.add_argument("--output-pdf", type=Path, required=True)

    fuso = sub.add_parser("fuso-stacked-bar", help="Fusobacterium before/after stacked bar.")
    fuso.add_argument("--micro-h5ad", type=Path, required=True)
    fuso.add_argument("--response", choices=["response", "non-response"], required=True)
    fuso.add_argument("--output-pdf", type=Path, required=True)

    spatial = sub.add_parser("spatial-dual", help="Spatial scatter of Lach and Fuso for dual timepoints.")
    spatial.add_argument("--micro-h5ad", type=Path, required=True)
    spatial.add_argument("--sample-before", default=None)
    spatial.add_argument("--sample-after", default=None)
    spatial.add_argument("--output-pdf", type=Path, required=True)

    prepost = sub.add_parser("prepost-scatter", help="Pre/post DE scatter for one response group.")
    prepost.add_argument("--micro-h5ad", type=Path, required=True)
    prepost.add_argument("--response", choices=["response", "non-response"], required=True)
    prepost.add_argument("--output-pdf", type=Path, required=True)

    all_cmd = sub.add_parser("all", help="Run primary exported Figure 5 panels.")
    all_cmd.add_argument("--micro-h5ad", type=Path, default=None)
    all_cmd.add_argument("--figures-dir", type=Path, default=None)
    all_cmd.add_argument("--data-dir", type=Path, default=None)
    return parser


def _fill_sample_defaults(args: argparse.Namespace) -> argparse.Namespace:
    """Apply Local-config sample IDs when CLI omitted them."""
    if hasattr(args, "sample_before") and args.sample_before is None:
        args.sample_before = SAMPLE_BEFORE
    if hasattr(args, "sample_after") and args.sample_after is None:
        args.sample_after = SAMPLE_AFTER
    return args


def _load_prepared(micro_h5ad: Path) -> sc.AnnData:
    return prepare_micro_data(load_micro_data(micro_h5ad))


def _genus_cols(avail_df: pd.DataFrame) -> list[str]:
    """Return microbe columns from an avail_micro cell table."""
    meta = {"sample_id", "cluster_name", "tumor_region", "timepoint", "response", "patient", "sum"}
    return [c for c in avail_df.columns if c not in meta]


def _subset_key(response: str, timepoint: str) -> str:
    """Map response/timepoint to ``split_avail_micro_by_condition`` keys."""
    return f"{response.replace('-', '_')}_{timepoint}"


def _enrichment_for_subset(
    avail_df: pd.DataFrame,
    microbiome: str,
    subset: pd.DataFrame,
) -> pd.DataFrame:
    result = compute_microbe_niche_enrichment(subset, microbiome, proportional_fc=False)
    return result.results


def main() -> None:
    WORK_DIR = _resolve('1_hd_ffpe/13_PD1')
    MICRO_TSV = WORK_DIR / "data/pd1_merged.micro.tsv"
    MERGED_H5 = WORK_DIR / "h5_files/pd1_merged_clustered_cleaned.h5"
    MICRO_H5AD = WORK_DIR / "h5_files/micro_data.h5ad"
    FIG_DIR = WORK_DIR / "figures/Fig 5."
    DATA_DIR = WORK_DIR / "data"
    TOP_N_MICROBES = 200
    LACH_GENUS = "Lachnospiraceae UCG-008"
    FUSO_GENUS = "Fusobacterium"
    NICHE_DE_BEFORE = _resolve('1_hd_ffpe/11_B_lymphoma/data/pd1_before_niche_de_micro.csv')
    NICHE_DE_AFTER = _resolve('1_hd_ffpe/11_B_lymphoma/data/pd1_after_niche_de_micro.csv')

    args = _resolve_arg_paths(_fill_sample_defaults(build_parser().parse_args()))

    if args.step == "build-micro-h5ad":
        ensure_dir(args.output_h5ad.parent)
        build_micro_adata_from_tsv(args.micro_tsv, args.merged_h5, output_h5ad=args.output_h5ad)
        return

    if args.step == "all":
        micro_h5ad = args.micro_h5ad or MICRO_H5AD
        fig_dir = args.figures_dir or FIG_DIR
        data_dir = args.data_dir or DATA_DIR
        ensure_dir(fig_dir)
        ensure_dir(data_dir)
        _run_all(
            micro_h5ad,
            fig_dir,
            data_dir,
            top_n=TOP_N_MICROBES,
            lach_genus=LACH_GENUS,
            fuso_genus=FUSO_GENUS,
            niche_de_before=NICHE_DE_BEFORE,
            niche_de_after=NICHE_DE_AFTER,
        )
        return

    micro_data = _load_prepared(args.micro_h5ad)

    if args.step == "total-anova":
        ensure_dir(args.output_pdf.parent)
        sample_counts = compute_sample_total_counts(micro_data)
        anova = two_way_anova_total_microbiome(sample_counts)
        plot_anova_total_microbiome(
            anova.table,
            p_timepoint=anova.p_timepoint,
            p_response=anova.p_response,
            p_interaction=anova.p_interaction,
            output_path=str(args.output_pdf),
        )
    elif args.step == "tumor-bubble":
        ensure_dir(args.output_pdf.parent)
        avail_df = build_avail_micro_df(micro_data, n_top=args.top_n)
        genus_cols = _genus_cols(avail_df)
        tumor_sum = aggregate_tumor_region_counts(avail_df, genus_cols)
        chi2 = chi2_genus_l2fc(tumor_sum)
        plot_genus_bubble(
            chi2.results,
            region1=chi2.region1,
            region2=chi2.region2,
            output_path=str(args.output_pdf),
        )
    elif args.step == "niche-heatmap":
        ensure_dir(args.output_pdf.parent)
        avail_df = build_avail_micro_df(micro_data, n_top=TOP_N_MICROBES)
        niche_sum = build_niche_sum_matrix(avail_df)
        if args.subset == "before":
            niche_sum = niche_sum[niche_sum["timepoint"] == "before"]
            result = chi2_niche_distribution(
                niche_sum, group_col="response", group_values=("non-response", "response")
            )
            title = "Before"
        elif args.subset == "after":
            niche_sum = niche_sum[niche_sum["timepoint"] == "after"]
            result = chi2_niche_distribution(
                niche_sum, group_col="response", group_values=("non-response", "response")
            )
            title = "After"
        else:
            result = chi2_niche_distribution(
                niche_sum, group_col="response", group_values=("non-response", "response")
            )
            title = "All"
        plot_niche_distribution_heatmap(result, title=title, output_path=str(args.output_pdf))
    elif args.step == "fuso-stacked-bar":
        ensure_dir(args.output_pdf.parent)
        avail_df = build_avail_micro_df(micro_data, n_top=TOP_N_MICROBES)
        subsets = split_avail_micro_by_condition(avail_df)
        before = _enrichment_for_subset(avail_df, FUSO_GENUS, subsets[_subset_key(args.response, "before")])
        after = _enrichment_for_subset(avail_df, FUSO_GENUS, subsets[_subset_key(args.response, "after")])
        plot_niche_stacked_bar(before, after, output_path=str(args.output_pdf))
    elif args.step == "spatial-dual":
        ensure_dir(args.output_pdf.parent)
        lach_before = spatial_positive_mask(micro_data, LACH_GENUS, args.sample_before)
        fuso_before = spatial_positive_mask(micro_data, FUSO_GENUS, args.sample_before)
        lach_after = spatial_positive_mask(micro_data, LACH_GENUS, args.sample_after)
        fuso_after = spatial_positive_mask(micro_data, FUSO_GENUS, args.sample_after)
        plot_dual_genus_spatial(lach_before, fuso_before, sample_id=args.sample_before)
        plot_dual_genus_spatial(lach_after, fuso_after, sample_id=args.sample_after, output_path=str(args.output_pdf))
    elif args.step == "prepost-scatter":
        ensure_dir(args.output_pdf.parent)
        subset = rank_genes_timepoint(micro_data, response=args.response)
        de_df = compute_prepost_de_ranked(subset)
        plot_prepost_de_scatter(de_df, output_path=str(args.output_pdf))


def _run_all(
    micro_h5ad: Path,
    fig_dir: Path,
    data_dir: Path,
    *,
    top_n: int,
    lach_genus: str,
    fuso_genus: str,
    niche_de_before: Path,
    niche_de_after: Path,
) -> None:
    """Run primary exported panels from all three source notebooks."""
    micro_data = _load_prepared(micro_h5ad)
    avail_df = build_avail_micro_df(micro_data, n_top=top_n)
    genus_cols = _genus_cols(avail_df)

    sample_counts = compute_sample_total_counts(micro_data)
    anova = two_way_anova_total_microbiome(sample_counts)
    plot_anova_total_microbiome(
        anova.table,
        p_timepoint=anova.p_timepoint,
        p_response=anova.p_response,
        p_interaction=anova.p_interaction,
        output_path=str(fig_dir / "5_boxplot_total_microbiome.pdf"),
    )

    tumor_sum = aggregate_tumor_region_counts(avail_df, genus_cols)
    t_stat, t_pval = compare_tumor_regions(tumor_sum)
    plot_tumor_region_boxplot(tumor_sum, t_stat=t_stat, t_pval=t_pval)

    chi2 = chi2_genus_l2fc(tumor_sum)
    chi2.results.to_csv(data_dir / "chi2_results_df.txt", sep="\t", index=False)
    plot_genus_bubble(
        chi2.results,
        region1=chi2.region1,
        region2=chi2.region2,
        output_path=str(fig_dir / "5_bubble_plot_microbiome_tumor_vs_non_tumor.pdf"),
    )

    effect_df = kruskal_mannwhitney_lda(
        avail_df.drop(columns=["sample_id"]).groupby(["tumor_region", "patient"]).sum().reset_index().drop(columns=["patient"])
    )
    plot_lda_effect_bar(effect_df)

    stats_df = cluster_total_count_stats(micro_data)
    sample_order, cluster_order = cluster_order_from_clustermap(micro_data)
    plot_cluster_dotplot(stats_df, sample_order=sample_order, cluster_order=cluster_order)

    lda, coef, proj_df = fit_lda_response_before(micro_data)
    t_stat, t_pval = lda_projection_ttest(proj_df)
    plot_lda_response_panel(proj_df, coef, micro_data.var_names.tolist(), t_stat=t_stat, t_pval=t_pval)

    for timepoint in ("before", "after"):
        ranked = rank_genes_by_response(micro_data, timepoint=timepoint)
        result = ranked.uns["rank_genes_groups"]
        genes = result["names"]["non-response"]
        logfc = np.clip(result["logfoldchanges"]["non-response"], -10, 10)
        padj = np.clip(result["pvals_adj"]["non-response"], 1e-300, 1)
        plot_volcano(genes, logfc, padj)

    before_de = run_niche_de_micro(micro_data, timepoint="before")
    after_de = run_niche_de_micro(micro_data, timepoint="after")
    if not before_de.empty:
        before_de.to_csv(niche_de_before, index=False)
        plot_niche_de_heatmap(before_de, title="Response ~ Non-response\nPre-treatment", min_sig_cols=2)
    if not after_de.empty:
        after_de.to_csv(niche_de_after, index=False)
        plot_niche_de_heatmap(after_de, title="Response ~ Non-response\nPost-treatment", min_sig_cols=1)

    niche_sum = build_niche_sum_matrix(avail_df)
    for subset, stem, title in (
        ("all", "all", "All"),
        ("after", "after", "After"),
        ("before", "before", "Before"),
    ):
        if subset == "all":
            sub = niche_sum
        else:
            sub = niche_sum[niche_sum["timepoint"] == subset]
        result = chi2_niche_distribution(sub, group_col="response", group_values=("non-response", "response"))
        plot_niche_distribution_heatmap(
            result,
            title=title,
            output_path=str(fig_dir / f"5_heatmap_niche_distribution_{stem}.pdf"),
        )

    lach_enrich = compute_microbe_niche_enrichment(avail_df, lach_genus)
    plot_niche_fold_change_bubble(lach_enrich.results, microbiome=lach_genus)

    subsets = split_avail_micro_by_condition(avail_df)
    for response_key, stem in (("non-response", "non-response"), ("response", "response")):
        before = _enrichment_for_subset(avail_df, fuso_genus, subsets[_subset_key(response_key, "before")])
        after = _enrichment_for_subset(avail_df, fuso_genus, subsets[_subset_key(response_key, "after")])
        plot_niche_stacked_bar(
            before,
            after,
            output_path=str(fig_dir / f"5_barplot_niche_distribution_chi_fuso_{stem}_before_after.pdf"),
        )
        plot_niche_fold_change_arrows(
            before,
            after,
            microbiome=fuso_genus,
            title_suffix=f"{response_key}, before→after",
        )

    _ = compute_niche_prepost_dot_df(niche_sum)

    if niche_de_before.exists() and niche_de_after.exists():
        before_df = pd.read_csv(niche_de_before, index_col=0)
        after_df = pd.read_csv(niche_de_after, index_col=0)
        before_high, after_high = select_de_features_from_niche_tables(before_df, after_df)
        response_data = micro_data[micro_data.obs["response"] == "response"].copy()
        non_response_data = micro_data[micro_data.obs["response"] == "non-response"].copy()
        if before_high:
            count_df = build_prepost_count_df(
                micro_data, before_high, response_data=response_data, non_response_data=non_response_data
            )
            plot_prepost_paired_boxplot(count_df)
        if after_high:
            count_df = build_prepost_count_df(
                micro_data, after_high, response_data=response_data, non_response_data=non_response_data
            )
            plot_prepost_paired_boxplot(count_df)

    for response in ("response", "non-response"):
        subset = rank_genes_timepoint(micro_data, response=response)
        de_df = compute_prepost_de_ranked(subset)
        plot_prepost_de_scatter(de_df)

    bulk = build_pseudo_bulk(micro_data, timepoint="before")
    pseudo_bulk_response_de(bulk)

    corr_df = malignant_lach_correlation_data(micro_data, genus=lach_genus)
    plot_malignant_lach_scatter(corr_df)

    lach_before = spatial_positive_mask(micro_data, lach_genus, SAMPLE_BEFORE)
    fuso_before = spatial_positive_mask(micro_data, fuso_genus, SAMPLE_BEFORE)
    plot_dual_genus_spatial(lach_before, fuso_before, sample_id=SAMPLE_BEFORE)

    condition_sum = aggregate_condition_sum_df(avail_df, genus_cols)
    condition_sum[condition_sum["timepoint"] == "before"][["tumor_region", "response", "sum"]].to_csv(
        data_dir / "condition_sum_before.csv", sep="\t", index=False
    )
    condition_sum[condition_sum["timepoint"] == "after"][["tumor_region", "response", "sum"]].to_csv(
        data_dir / "condition_sum_after.csv", sep="\t", index=False
    )


if __name__ == "__main__":
    main()
