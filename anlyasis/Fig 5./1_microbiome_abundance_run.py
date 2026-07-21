#!/usr/bin/env python3
"""Microbiome abundance analysis pipeline (Fig 5).

Stages:
  load         – build genus table and write merged TSV
  sample-bar   – stacked relative abundance barplot
  cluster      – merge microbiome reads with spatial clusters
  summary      – genus richness boxplot and cluster UMI panels
  lda          – response-vs-non-response LDA by niche scope
  pca          – sample PCA with confidence ellipses
  niche        – heatmaps, barplots, volcano, and pre/post grids
  clustermap   – taxa-by-cluster clustermap
  plot-all     – render the main Fig 5 panels

For individual figures, import ``plot_microbiome_abundance`` directly.
"""

from __future__ import annotations

from importlib import import_module

import argparse
import os
from pathlib import Path

import pandas as pd

_mod_1_microbiome_abundance = import_module("1_microbiome_abundance")
AFTER_LIBRARY_SAMPLES = _mod_1_microbiome_abundance.AFTER_LIBRARY_SAMPLES
BEFORE_LIBRARY_SAMPLES = _mod_1_microbiome_abundance.BEFORE_LIBRARY_SAMPLES
DEFAULT_SAMPLE_MAP = _mod_1_microbiome_abundance.DEFAULT_SAMPLE_MAP
assign_taxon_coef_sign = _mod_1_microbiome_abundance.assign_taxon_coef_sign
build_cluster_micro_counts = _mod_1_microbiome_abundance.build_cluster_micro_counts
build_genus_dataframe = _mod_1_microbiome_abundance.build_genus_dataframe
build_micro_cluster_matrix = _mod_1_microbiome_abundance.build_micro_cluster_matrix
build_niche_proportion_table = _mod_1_microbiome_abundance.build_niche_proportion_table
build_relative_abundance_plot_df = _mod_1_microbiome_abundance.build_relative_abundance_plot_df
build_sample_count_matrix = _mod_1_microbiome_abundance.build_sample_count_matrix
build_sample_meta = _mod_1_microbiome_abundance.build_sample_meta
ensure_dir = _mod_1_microbiome_abundance.ensure_dir
filter_taxa_by_total = _mod_1_microbiome_abundance.filter_taxa_by_total
load_json_dict = _mod_1_microbiome_abundance.load_json_dict
merge_micro_with_clusters = _mod_1_microbiome_abundance.merge_micro_with_clusters
run_fusobacterium_proportion_test = _mod_1_microbiome_abundance.run_fusobacterium_proportion_test
run_lda_discrimination = _mod_1_microbiome_abundance.run_lda_discrimination
run_niche_volcano = _mod_1_microbiome_abundance.run_niche_volcano
run_pca_on_samples = _mod_1_microbiome_abundance.run_pca_on_samples
run_taxa_sign_barplot_stats = _mod_1_microbiome_abundance.run_taxa_sign_barplot_stats
save_merged_micro_table = _mod_1_microbiome_abundance.save_merged_micro_table
summarize_cluster_umi_per_sample = _mod_1_microbiome_abundance.summarize_cluster_umi_per_sample
summarize_sample_microbiome = _mod_1_microbiome_abundance.summarize_sample_microbiome
summarize_total_umi_per_cluster = _mod_1_microbiome_abundance.summarize_total_umi_per_cluster
_mod_1_microbiome_abundance_plot = import_module("1_microbiome_abundance_plot")
plot_cluster_umi_bar = _mod_1_microbiome_abundance_plot.plot_cluster_umi_bar
plot_cluster_umi_box = _mod_1_microbiome_abundance_plot.plot_cluster_umi_box
plot_fusobacterium_proportion_box = _mod_1_microbiome_abundance_plot.plot_fusobacterium_proportion_box
plot_genus_abundance_bar = _mod_1_microbiome_abundance_plot.plot_genus_abundance_bar
plot_lda_response = _mod_1_microbiome_abundance_plot.plot_lda_response
plot_micro_cluster_clustermap = _mod_1_microbiome_abundance_plot.plot_micro_cluster_clustermap
plot_microbe_genus_count_box = _mod_1_microbiome_abundance_plot.plot_microbe_genus_count_box
plot_niche_coef_heatmap = _mod_1_microbiome_abundance_plot.plot_niche_coef_heatmap
plot_niche_volcano = _mod_1_microbiome_abundance_plot.plot_niche_volcano
plot_pca_ellipse = _mod_1_microbiome_abundance_plot.plot_pca_ellipse
plot_prepost_dot_grid = _mod_1_microbiome_abundance_plot.plot_prepost_dot_grid
plot_taxa_sign_bar = _mod_1_microbiome_abundance_plot.plot_taxa_sign_bar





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



def cmd_load(args: argparse.Namespace) -> None:
    scale_factor_dict = load_json_dict(args.scale_factor_json)
    genus_df = build_genus_dataframe(
        taxonomy_file=args.taxonomy_file,
        microbiome_dir=args.microbiome_dir,
        before_samples=BEFORE_LIBRARY_SAMPLES,
        after_samples=AFTER_LIBRARY_SAMPLES,
        sample_map=DEFAULT_SAMPLE_MAP,
        scale_factor_dict=scale_factor_dict,
    )
    save_merged_micro_table(genus_df, args.merged_micro_file)
    print(f"Wrote {len(genus_df)} genus reads -> {args.merged_micro_file}")


def cmd_sample_bar(args: argparse.Namespace) -> None:
    genus_df = pd.read_csv(args.merged_micro_file, sep="\t")
    sample_count_df = build_sample_count_matrix(genus_df, top_n=50)
    plot_df = build_relative_abundance_plot_df(sample_count_df, top_n=args.top_n_taxa)
    ensure_dir(args.figure_dir)
    plot_genus_abundance_bar(plot_df, args.figure_dir / "5_barplot_genus_abundance_sample_pd1.pdf")
    print(f"Sample abundance bar -> {args.figure_dir}")


def cmd_cluster(args: argparse.Namespace) -> None:
    genus_df = pd.read_csv(args.merged_micro_file, sep="\t")
    diameter_dict = load_json_dict(args.diameter_json)
    bcr_data = merge_micro_with_clusters(
        genus_df,
        args.h5ad_file,
        diameter_dict=diameter_dict,
        sample_map=DEFAULT_SAMPLE_MAP,
    )
    ensure_dir(args.cluster_data_file.parent)
    bcr_data.to_csv(args.cluster_data_file, sep="\t")
    print(f"Wrote cluster-merged microbiome table -> {args.cluster_data_file}")


def _load_bcr_data(args: argparse.Namespace) -> pd.DataFrame:
    if args.cluster_data_file.exists():
        return pd.read_csv(args.cluster_data_file, sep="\t", index_col=0)
    genus_df = pd.read_csv(args.merged_micro_file, sep="\t")
    diameter_dict = load_json_dict(args.diameter_json)
    return merge_micro_with_clusters(
        genus_df,
        args.h5ad_file,
        diameter_dict=diameter_dict,
        sample_map=DEFAULT_SAMPLE_MAP,
    )


def cmd_summary(args: argparse.Namespace) -> None:
    genus_df = pd.read_csv(args.merged_micro_file, sep="\t")
    bcr_data = _load_bcr_data(args)
    ensure_dir(args.figure_dir)
    plot_microbe_genus_count_box(
        summarize_sample_microbiome(genus_df),
        args.figure_dir / "5_boxplot_microbe_count_all_pd1.pdf",
    )
    plot_cluster_umi_box(
        summarize_cluster_umi_per_sample(bcr_data),
        args.figure_dir / "5_boxplot_microbe_cluster_umis_per_sample_pd1.pdf",
    )
    plot_cluster_umi_bar(
        summarize_total_umi_per_cluster(bcr_data),
        args.figure_dir / "5_barplot_microbe_cluster_umis_pd1.pdf",
    )
    print(f"Summary figures -> {args.figure_dir}")


def cmd_lda(args: argparse.Namespace) -> None:
    bcr_data = _load_bcr_data(args)
    count_df = build_cluster_micro_counts(
        bcr_data,
        scope=args.scope,
        cluster_name=args.cluster_name,
    )
    taxa = filter_taxa_by_total(count_df, min_total=args.min_total, top_n=args.top_n_taxa)
    ensure_dir(args.output_dir)
    for time_scope in args.time_scopes:
        result = run_lda_discrimination(
            count_df,
            scope=args.scope,
            time_scope=time_scope,
            group_name=time_scope,
            taxa=taxa,
            coef_scale=args.coef_scale,
            pval_cutoff=args.pval_cutoff,
            top_coef_n=args.top_coef_n,
            taxon_pval_test=args.taxon_pval_test,
        )
        stem = f"5_lda_microbe_{args.scope}_{time_scope}"
        plot_lda_response(result, args.figure_dir / f"{stem}.pdf")
        result.coef_df.sort_values("abs_coef", ascending=False).to_csv(
            args.output_dir / f"cluster_{args.scope}_{time_scope}.csv",
            index=False,
        )
    print(f"LDA outputs -> {args.figure_dir} and {args.output_dir}")


def cmd_pca(args: argparse.Namespace) -> None:
    bcr_data = _load_bcr_data(args)
    count_df = build_cluster_micro_counts(bcr_data, scope="all")
    plot_df = run_pca_on_samples(count_df, n_components=args.n_components)
    ensure_dir(args.figure_dir)
    plot_pca_ellipse(plot_df, args.figure_dir / "5_scatter_pca_sample_ellipse.pdf")
    print(f"PCA figure -> {args.figure_dir}")


def cmd_niche(args: argparse.Namespace) -> None:
    bcr_data = _load_bcr_data(args)
    count_df = build_cluster_micro_counts(bcr_data, scope=args.lda_scope)
    taxa = filter_taxa_by_total(count_df, min_total=args.min_total)
    before_result = run_lda_discrimination(
        count_df,
        scope=args.lda_scope,
        time_scope="before",
        group_name="before",
        taxa=taxa,
    )
    tagged_df = assign_taxon_coef_sign(bcr_data, before_result.sig_coef_df)
    sample_meta = build_sample_meta(bcr_data["sample_id"].unique())
    proportion_df = build_niche_proportion_table(tagged_df, normalize_rows=False)
    ensure_dir(args.figure_dir)

    plot_niche_coef_heatmap(
        proportion_df,
        sample_meta,
        timepoint="before",
        output_file=args.figure_dir / "5_heatmap_microbe_abundance_before_positive_vs_negative_niche_pd1.pdf",
    )
    for cluster_name, stem in [
        ("Microbial Response Malignant", "microbial_malignant_before"),
        ("IL1B Macrophages", "il1b_macrophages"),
    ]:
        bar_result = run_taxa_sign_barplot_stats(proportion_df, cluster_name=cluster_name)
        plot_taxa_sign_bar(bar_result, args.figure_dir / f"5_barplot_{stem}_abundance_pd1.pdf")

    for timepoint in ["before", "after"]:
        for coef_sign in ["Negative", "Positive"]:
            if coef_sign not in proportion_df.columns.get_level_values(1):
                continue
            volcano = run_niche_volcano(
                proportion_df,
                sample_meta,
                timepoint=timepoint,
                coef_sign=coef_sign,
                test="mannwhitneyu" if timepoint == "before" else "chi2",
            )
            plot_niche_volcano(
                volcano,
                args.figure_dir / f"5_volcano_{timepoint}_{coef_sign.lower()}_niche_pd1.pdf",
            )

    prop_norm = build_niche_proportion_table(tagged_df, normalize_rows=True)
    for response_group, stem in [("response", "response"), ("non-response", "nonresponse")]:
        plot_prepost_dot_grid(
            prop_norm,
            sample_meta,
            response_group=response_group,
            output_file=args.figure_dir / f"5_dotgrid_{stem}_prepost_niche_pd1.pdf",
        )

    fusobacterium = run_fusobacterium_proportion_test(bcr_data)
    plot_fusobacterium_proportion_box(
        fusobacterium,
        args.figure_dir / "5_boxplot_fusobacterium_il1b_macrophages_pd1.pdf",
    )
    print(f"Niche figures -> {args.figure_dir}")


def cmd_clustermap(args: argparse.Namespace) -> None:
    genus_df = pd.read_csv(args.merged_micro_file, sep="\t")
    cnt_df = build_micro_cluster_matrix(
        genus_df,
        args.h5ad_file,
        min_total=args.min_total,
    )
    ensure_dir(args.figure_dir)
    plot_micro_cluster_clustermap(
        cnt_df,
        args.figure_dir / "5_microbiome_abundance_cluster.pdf",
        vmax=args.vmax,
    )
    print(f"Clustermap -> {args.figure_dir}")


def cmd_plot_all(args: argparse.Namespace) -> None:
    cmd_sample_bar(args)
    cmd_summary(args)
    cmd_pca(args)
    cmd_lda(args)
    cmd_niche(args)
    cmd_clustermap(args)
    print(f"All Fig 5 panels written -> {args.figure_dir}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    p_load = sub.add_parser("load", help="Build genus table from spatial microbiome TSVs.")
    p_load.add_argument("--taxonomy-file", type=Path)
    p_load.add_argument("--microbiome-dir", type=Path)
    p_load.add_argument("--scale-factor-json", type=Path)
    p_load.add_argument("--merged-micro-file", type=Path)
    p_load.set_defaults(func=cmd_load)

    p_bar = sub.add_parser("sample-bar", help="Plot sample-wise genus relative abundance.")
    p_bar.add_argument("--merged-micro-file", type=Path)
    p_bar.add_argument("--figure-dir", type=Path)
    p_bar.add_argument("--top-n-taxa", type=int, default=19)
    p_bar.set_defaults(func=cmd_sample_bar)

    p_cluster = sub.add_parser("cluster", help="Merge microbiome reads with spatial clusters.")
    p_cluster.add_argument("--merged-micro-file", type=Path)
    p_cluster.add_argument("--h5ad-file", type=Path)
    p_cluster.add_argument("--diameter-json", type=Path)
    p_cluster.add_argument("--cluster-data-file", type=Path)
    p_cluster.set_defaults(func=cmd_cluster)

    p_summary = sub.add_parser("summary", help="Plot genus richness and cluster UMI summaries.")
    p_summary.add_argument("--merged-micro-file", type=Path)
    p_summary.add_argument("--cluster-data-file", type=Path)
    p_summary.add_argument("--h5ad-file", type=Path)
    p_summary.add_argument("--diameter-json", type=Path)
    p_summary.add_argument("--figure-dir", type=Path)
    p_summary.set_defaults(func=cmd_summary)

    p_lda = sub.add_parser("lda", help="Run LDA for response vs non-response.")
    p_lda.add_argument("--merged-micro-file", type=Path)
    p_lda.add_argument("--cluster-data-file", type=Path)
    p_lda.add_argument("--h5ad-file", type=Path)
    p_lda.add_argument("--diameter-json", type=Path)
    p_lda.add_argument("--figure-dir", type=Path)
    p_lda.add_argument("--output-dir", type=Path)
    p_lda.add_argument("--scope", choices=["all", "malignant", "normal", "cluster"], default="all")
    p_lda.add_argument("--cluster-name", default=None)
    p_lda.add_argument("--time-scopes", nargs="+", default=["before", "after", "all"])
    p_lda.add_argument("--min-total", type=float, default=1e4)
    p_lda.add_argument("--top-n-taxa", type=int, default=None)
    p_lda.add_argument("--coef-scale", choices=["raw", "abundance"], default="abundance")
    p_lda.add_argument("--pval-cutoff", type=float, default=1.0)
    p_lda.add_argument("--top-coef-n", type=int, default=20)
    p_lda.add_argument("--taxon-pval-test", choices=["mannwhitneyu", "ttest"], default="mannwhitneyu")
    p_lda.set_defaults(func=cmd_lda)

    p_pca = sub.add_parser("pca", help="Run sample PCA on relative abundance.")
    p_pca.add_argument("--merged-micro-file", type=Path)
    p_pca.add_argument("--cluster-data-file", type=Path)
    p_pca.add_argument("--h5ad-file", type=Path)
    p_pca.add_argument("--diameter-json", type=Path)
    p_pca.add_argument("--figure-dir", type=Path)
    p_pca.add_argument("--n-components", type=int, default=10)
    p_pca.set_defaults(func=cmd_pca)

    p_niche = sub.add_parser("niche", help="Plot niche-resolved +/- LDA taxa panels.")
    p_niche.add_argument("--merged-micro-file", type=Path)
    p_niche.add_argument("--cluster-data-file", type=Path)
    p_niche.add_argument("--h5ad-file", type=Path)
    p_niche.add_argument("--diameter-json", type=Path)
    p_niche.add_argument("--figure-dir", type=Path)
    p_niche.add_argument("--lda-scope", choices=["all", "malignant", "normal"], default="all")
    p_niche.add_argument("--min-total", type=float, default=1e4)
    p_niche.set_defaults(func=cmd_niche)

    p_clustermap = sub.add_parser("clustermap", help="Plot taxa-by-cluster clustermap.")
    p_clustermap.add_argument("--merged-micro-file", type=Path)
    p_clustermap.add_argument("--h5ad-file", type=Path)
    p_clustermap.add_argument("--figure-dir", type=Path)
    p_clustermap.add_argument("--min-total", type=float, default=1e4)
    p_clustermap.add_argument("--vmax", type=float, default=1e4)
    p_clustermap.set_defaults(func=cmd_clustermap)

    p_all = sub.add_parser("plot-all", help="Run the main Fig 5 rendering chain.")
    p_all.add_argument("--merged-micro-file", type=Path)
    p_all.add_argument("--cluster-data-file", type=Path)
    p_all.add_argument("--h5ad-file", type=Path)
    p_all.add_argument("--diameter-json", type=Path)
    p_all.add_argument("--scale-factor-json", type=Path)
    p_all.add_argument("--taxonomy-file", type=Path)
    p_all.add_argument("--microbiome-dir", type=Path)
    p_all.add_argument("--figure-dir", type=Path)
    p_all.add_argument("--output-dir", type=Path)
    p_all.add_argument("--top-n-taxa", type=int, default=19)
    p_all.add_argument("--scope", choices=["all", "malignant", "normal", "cluster"], default="all")
    p_all.add_argument("--time-scopes", nargs="+", default=["before", "after"])
    p_all.add_argument("--min-total", type=float, default=1e4)
    p_all.add_argument("--coef-scale", choices=["raw", "abundance"], default="abundance")
    p_all.add_argument("--pval-cutoff", type=float, default=1.0)
    p_all.add_argument("--top-coef-n", type=int, default=20)
    p_all.add_argument("--taxon-pval-test", choices=["mannwhitneyu", "ttest"], default="mannwhitneyu")
    p_all.add_argument("--lda-scope", choices=["all", "malignant", "normal"], default="all")
    p_all.add_argument("--n-components", type=int, default=10)
    p_all.add_argument("--vmax", type=float, default=1e4)
    p_all.set_defaults(func=cmd_plot_all)

    return parser


def main() -> None:
    # Runtime constants (override defaults here rather than in library modules).
    PD1_ROOT = _resolve('1_hd_ffpe/13_PD1')
    PD1_DATA = PD1_ROOT / "data"
    PD1_FIGURES = PD1_ROOT / "figures/Fig 5."
    PD1_TEMP = PD1_ROOT / "_temp"
    TAXONOMY_FILE = _resolve('spatial_pipeline/data/kraken_bac_fungi/kraken_silva/data/tax_slv_ssu_138.1.txt')
    MICROBIOME_DIR = _resolve('VisiumHD/hd_spacseq/haorui/tbcr_out/microbiome', root=EXTERNAL_DATA_ROOT)
    H5AD_FILE = PD1_ROOT / "h5_files/pd1_merged_clustered_cleaned.h5"
    MERGED_MICRO_FILE = PD1_DATA / "pd1_merged.micro.tsv"
    CLUSTER_DATA_FILE = PD1_TEMP / "pd1_merged.micro.cluster.tsv"
    SCALE_FACTOR_JSON = PD1_DATA / "scale_factor_dict.json"
    DIAMETER_JSON = PD1_DATA / "diameter_dict.json"

    LDA = {
        "scope": "all",
        "time_scopes": ["before", "after", "all"],
        "min_total": 1e4,
        "coef_scale": "abundance",
        "pval_cutoff": 1.0,
        "top_coef_n": 20,
        "taxon_pval_test": "mannwhitneyu",
    }
    SAMPLE_BAR = {"top_n_taxa": 19}
    CLUSTERMAP = {"min_total": 1e4, "vmax": 1e4}
    PCA = {"n_components": 10}
    NICHE = {"lda_scope": "all", "min_total": 1e4}

    parser = build_parser()
    shared = dict(
        taxonomy_file=TAXONOMY_FILE,
        microbiome_dir=MICROBIOME_DIR,
        merged_micro_file=MERGED_MICRO_FILE,
        cluster_data_file=CLUSTER_DATA_FILE,
        h5ad_file=H5AD_FILE,
        scale_factor_json=SCALE_FACTOR_JSON,
        diameter_json=DIAMETER_JSON,
        figure_dir=PD1_FIGURES,
        output_dir=PD1_DATA,
    )
    for name, sub in parser._subparsers._actions[0].choices.items():  # type: ignore[attr-defined]
        sub.set_defaults(**shared)
        if name in {"sample-bar", "plot-all"}:
            sub.set_defaults(top_n_taxa=SAMPLE_BAR["top_n_taxa"])
        if name in {"lda", "plot-all"}:
            sub.set_defaults(
                scope=LDA["scope"],
                time_scopes=LDA["time_scopes"],
                min_total=LDA["min_total"],
                coef_scale=LDA["coef_scale"],
                pval_cutoff=LDA["pval_cutoff"],
                top_coef_n=LDA["top_coef_n"],
                taxon_pval_test=LDA["taxon_pval_test"],
            )
        if name in {"pca", "plot-all"}:
            sub.set_defaults(n_components=PCA["n_components"])
        if name in {"niche", "plot-all"}:
            sub.set_defaults(lda_scope=NICHE["lda_scope"], min_total=NICHE["min_total"])
        if name in {"clustermap", "plot-all"}:
            sub.set_defaults(min_total=CLUSTERMAP["min_total"], vmax=CLUSTERMAP["vmax"])

    args = _resolve_arg_paths(parser.parse_args())
    args.func(args)


if __name__ == "__main__":
    main()
