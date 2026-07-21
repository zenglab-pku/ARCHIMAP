"""CLI entry point for PD-1 pre/post expansion analysis."""

from __future__ import annotations

from importlib import import_module

import argparse
import os
from pathlib import Path

core = import_module("1_pre_post_expansion")
plot = import_module("1_pre_post_expansion_plot")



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



def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="PD-1 pre/post clone expansion pipeline")
    parser.add_argument(
        "--step",
        choices=[
            "expansion",
            "summarize",
            "niche",
            "transitions",
            "hierarchy",
            "phenotype",
            "spatial",
            "all",
        ],
        default="all",
        help="Pipeline step to run",
    )
    parser.add_argument("--receptor", choices=["bcr", "tcr", "both"], default="both")
    parser.add_argument("--data-dir", type=Path, default=None, help="Override DATA_DIR")
    parser.add_argument("--figure-dir", type=Path, default=None, help="Override FIGURE_DIR")
    parser.add_argument("--h5ad", type=Path, default=None, help="Override H5AD path")
    parser.add_argument("--no-show", action="store_true", help="Save figures instead of showing")
    return parser.parse_args()


def main() -> None:
    # ------------------------------------------------------------------
    # Constants (paths, thresholds, sample lists)
    # ------------------------------------------------------------------
    PROJECT_DIR = _resolve('1_hd_ffpe/13_PD1')
    DATA_DIR = PROJECT_DIR / "data"
    FIGURE_DIR = PROJECT_DIR / "figures"
    H5AD_PATH = PROJECT_DIR / "h5_files/pd1_merged_clustered_cleaned.h5"
    SPACERANGER_ROOT = _resolve('VisiumHD/hd_spacseq/haorui/new_spaceranger_out', root=EXTERNAL_DATA_ROOT)

    FISHER_ALPHA = 0.05
    BCR_PRE_FRAC, BCR_POST_FRAC = 0.39, 0.60
    TCR_PRE_FRAC, TCR_POST_FRAC = 0.41, 0.58

    BEFORE_SAMPLES = [
        "P01_before_response",
        "P02_before_response",
        "P03_before_response",
        "P04_before_response",
        "P05_before_response",
        "P06_before_non-response",
        "P07_before_non-response",
        "P08_before_non-response",
        "P09_before_non-response",
        "P10_before_non-response",
    ]
    AFTER_SAMPLES = [
        "P01_after_response",
        "P02_after_response",
        "P03_after_response",
        "P04_after_response",
        "P05_after_response",
        "P06_after_non-response",
        "P07_after_non-response",
        "P08_after_non-response",
        "P09_after_non-response",
        "P10_after_non-response",
    ]

    SAMPLE_MAP = {
        "libHD057C9": "P01_before_response",
        "libHD113B11": "P01_after_response",
        "libHD124C4-1": "P02_before_response",
        "libHD124C4-2": "P03_before_response",
        "libHD114B12": "P02_after_response",
        "libHD116B10": "P03_after_response",
        "libHD120B12": "P04_before_response",
        "libHD115B9": "P04_after_response",
        "libHD121C2": "P05_before_response",
        "libHD125C5": "P05_after_response",
        "libHD123C9-1": "P06_before_non-response",
        "libHD123C9-2": "P07_before_non-response",
        "libHD129C6": "P06_after_non-response",
        "libHD117B11": "P07_after_non-response",
        "libHD122C3-1": "P08_before_non-response",
        "libHD122C3-2": "P09_before_non-response",
        "libHD118B12": "P08_after_non-response",
        "libHD130C7": "P09_after_non-response",
        "libHD119B11": "P10_before_non-response",
        "libHD126C8": "P10_after_non-response",
    }

    MATURE_TLS_GENES = [
        "FCER2", "CR2", "MS4A1", "CD79A", "IGHD", "CD22",
        "LRMP", "TCL1A", "CD74", "HIST1H1B",
    ]
    ACTIVATED_B_MARKERS = ["CD69", "CD83", "NR4A2", "FCRL5", "ITGAX", "TBX21", "CXCR3", "CCR1", "HCK"]
    NAIVE_B_MARKERS = ["IL4R", "TCL1A", "FCER2", "FCMR", "SELL", "CD72"]
    B_OTHER_MARKERS = ["CXCR5", "CXCR4", "CCR7", "IGHA1", "IGHA2", "IGHM", "IGHG1", "IGHG3"]
    TPEX_MARKERS = ["TCF7", "IL7R", "SELL", "KLF2", "SLAMF6"]
    TEX_MARKERS = ["LAG3", "HAVCR2", "CTLA4", "TIGIT", "PDCD1"]
    T_OTHER_MARKERS = ["CXCL13", "CCL21"]

    NICHE_LANE_PAIRS = [
        ("Pre-Only", "Pre/Shared/Post-Before"),
        ("Pre/Shared/Post-After", "Post-Only"),
    ]

    args = _parse_args()
    data_dir = args.data_dir or DATA_DIR
    figure_dir = args.figure_dir or FIGURE_DIR
    h5ad_path = args.h5ad or H5AD_PATH
    core.ensure_dir(figure_dir)
    save = args.no_show

    def fig_path(name: str) -> Path | None:
        return figure_dir / name if save else None

    receptors = ["bcr", "tcr"] if args.receptor == "both" else [args.receptor]
    diameter_dict, scale_factor_dict = core.load_spatial_dicts(data_dir)
    sample_df = core.build_sample_df(SAMPLE_MAP)

    # ------------------------------------------------------------------
    # Step: expansion classification
    # ------------------------------------------------------------------
    if args.step in {"expansion", "all"}:
        for receptor in receptors:
            merge_df = core.load_merged_tbcr(data_dir, receptor)  # type: ignore[arg-type]
            pre_frac, post_frac = (
                (BCR_PRE_FRAC, BCR_POST_FRAC) if receptor == "bcr" else (TCR_PRE_FRAC, TCR_POST_FRAC)
            )
            expand_df = core.compute_expansion_all_pairs(
                merge_df,
                BEFORE_SAMPLES,
                AFTER_SAMPLES,
                receptor,  # type: ignore[arg-type]
                pre_fraction=pre_frac,
                post_fraction=post_frac,
                alpha=FISHER_ALPHA,
            )
            out_path = data_dir / f"pd1_merged.{receptor}.expansion.tsv"
            expand_df.to_csv(out_path, sep="\t")
            print(f"Wrote {out_path}")

    # ------------------------------------------------------------------
    # Step: summarize + expansion plots
    # ------------------------------------------------------------------
    if args.step in {"summarize", "all"}:
        for receptor in receptors:
            expand_df = core.load_expansion_table(data_dir, receptor)  # type: ignore[arg-type]
            fractions = core.summarize_expansion_by_response(expand_df)
            plot.plot_expansion_fraction_barplot(
                fractions,
                output=fig_path(f"3_barplot_{receptor}_expansion_response_clone.pdf"),
            )
            plot.plot_expansion_count_scatter(
                expand_df,
                output=fig_path(f"3_scatter_{receptor}_expansion_clone_pd1.pdf"),
            )
            plot.plot_expansion_response_scatter(
                expand_df,
                output=fig_path(f"3_scatter_{receptor}_expansion_response_clone_pd1.pdf"),
            )
            for value, vmax, suffix in [
                ("clone_count", 1000 if receptor == "bcr" else 100, "expand"),
                ("cell_count", 1000 if receptor == "bcr" else 100, "cell_expand"),
            ]:
                heatmap = core.pivot_expansion_heatmap(expand_df, value=value)  # type: ignore[arg-type]
                heatmap.to_csv(data_dir / f"pd1_merged.{receptor}.{suffix}.tsv", sep="\t")
                plot.plot_expansion_heatmap(
                    heatmap,
                    vmax=vmax,
                    cbar_label=f"{receptor.upper()} Count",
                    output=fig_path(f"3_heatmap_expand_{receptor}_{suffix}_pd1.pdf"),
                )

            cluster_df = core.load_cluster_labels(data_dir, receptor)  # type: ignore[arg-type]
            expand_niche = core.attach_niche_labels(expand_df, cluster_df)
            plot.plot_niche_colored_scatter(
                expand_niche,
                output=fig_path(f"3_scatter_{receptor}_expansion_cluster_clone_pd1.pdf"),
            )

    # ------------------------------------------------------------------
    # Step: niche distribution
    # ------------------------------------------------------------------
    if args.step in {"niche", "all"}:
        for receptor in receptors:
            expand_df = core.load_expansion_table(data_dir, receptor)  # type: ignore[arg-type]
            cluster_df = core.load_cluster_labels(data_dir, receptor)  # type: ignore[arg-type]
            expand_df = core.attach_niche_labels(expand_df, cluster_df)
            raw, frac = core.compute_niche_distribution(expand_df)
            plot.plot_niche_distribution_heatmap(
                raw,
                normalize_display=False,
                annotate_fmt="d",
                output=fig_path(f"3_heatmap_{receptor}_niche_expand_count.pdf"),
            )
            plot.plot_niche_distribution_heatmap(
                frac,
                normalize_display=True,
                show_chi2=True,
                raw_distribution=raw,
                lane_pairs=NICHE_LANE_PAIRS,
                output=fig_path(f"3_heatmap_{receptor}_niche_expand_fraction.pdf"),
            )
            plot.plot_niche_bubble_chart(
                frac.loc[["Pre-Only", "Pre/Shared/Post-Before"]],
                raw,
                NICHE_LANE_PAIRS[0],
                output=fig_path(f"3_bubble_{receptor}_niche_expand_pre.pdf"),
            )
            plot.plot_niche_bubble_chart(
                frac.loc[["Pre/Shared/Post-After", "Post-Only"]],
                raw,
                NICHE_LANE_PAIRS[1],
                output=fig_path(f"3_bubble_{receptor}_niche_expand_post.pdf"),
            )

    # ------------------------------------------------------------------
    # Step: niche transitions
    # ------------------------------------------------------------------
    if args.step in {"transitions", "all"}:
        for receptor in receptors:
            expand_df = core.load_expansion_table(data_dir, receptor)  # type: ignore[arg-type]
            cluster_df = core.load_cluster_labels(data_dir, receptor)  # type: ignore[arg-type]
            expand_df = core.attach_niche_labels(expand_df, cluster_df)
            transitions = core.build_niche_transition_matrix(expand_df)
            plot.plot_transition_heatmap(
                transitions,
                output=fig_path(f"3_heatmap_{receptor}_niche_transition.pdf"),
            )
            plot.plot_sankey_niche_transition(
                transitions,
                output_html=figure_dir / f"3_sankey_{receptor}_niche_transition.html" if save else None,
            )

    # ------------------------------------------------------------------
    # Step: clone hierarchy (Shannon entropy)
    # ------------------------------------------------------------------
    if args.step in {"hierarchy", "all"}:
        for receptor in receptors:
            cluster_labels = core.load_cluster_labels(data_dir, receptor)  # type: ignore[arg-type]
            for niche, tag in [("TLS Like Aggregates", "tls_like"), ("B Cell Aggregates", "b_aggregates")]:
                entropy_df = core.compute_tls_shannon_entropy(cluster_labels, niche=niche)
                entropy_df.to_csv(data_dir / f"3_boxplot_{tag}_{receptor}_shannon_entropy.csv")
                tests = core.pairwise_group_tests(entropy_df, "shannon_entropy")
                plot.plot_shannon_entropy_boxplot(
                    entropy_df,
                    ylabel=f"Shannon Entropy ({niche})",
                    pairwise_tests=tests,
                    output=fig_path(f"3_boxplot_{tag}_{receptor}_shannon_entropy.pdf"),
                )

    # ------------------------------------------------------------------
    # Step: phenotype (Tpex, B scores, mature TLS)
    # ------------------------------------------------------------------
    if args.step in {"phenotype", "all"}:
        mdata = core.load_h5ad(h5ad_path)
        mature = core.score_tls_mature_genes(mdata, gene_list=MATURE_TLS_GENES)
        mature.to_csv(data_dir / "3_boxplot_mature_score_tls_aggregates_pd1.csv", index=False)
        plot.plot_mature_score_boxplot(
            mature,
            output=fig_path("3_boxplot_mature_score_tls_aggregates_pd1.pdf"),
        )

        bcr_df = core.load_merged_tbcr(data_dir, "bcr")
        bcr_data = core.aggregate_tbcr_all_samples(
            mdata,
            bcr_df,
            sample_df,
            diameter_dict,
            genes_to_include=ACTIVATED_B_MARKERS + NAIVE_B_MARKERS + B_OTHER_MARKERS,
        )
        bcr_data = core.compute_b_phenotype_scores(
            bcr_data,
            activated_markers=ACTIVATED_B_MARKERS,
            naive_markers=NAIVE_B_MARKERS,
            other_markers=B_OTHER_MARKERS,
        )
        for score_col, ylabel, fname in [
            ("Ba_score", "Activated B score", "b_activated_score"),
            ("Bn_score", "Naive B score", "b_naive_score"),
        ]:
            score_table = core.prepare_barplot_score_table(bcr_data, score_col)
            tukey = core.run_tukey_pairwise(score_table, score_col)
            plot.plot_phenotype_barplot(
                score_table,
                score_col,
                ylabel=ylabel,
                tukey_result=tukey,
                output=fig_path(f"3_barplot_{fname}_bcr_pd1.pdf"),
            )

        shannon_b = core.compute_shannon_entropy_by_niche(bcr_data)
        _, _, coef_b = core.fit_lda_response(shannon_b)
        plot.plot_lda_coefficients_barplot(
            coef_b,
            output=fig_path("3_barplot_lda_coef_shannon_entropy_response_pd1.pdf"),
        )

        tcr_df = core.load_merged_tbcr(data_dir, "tcr")
        tcr_data = core.aggregate_tbcr_all_samples(
            mdata,
            tcr_df,
            sample_df,
            diameter_dict,
            genes_to_include=TPEX_MARKERS + TEX_MARKERS + T_OTHER_MARKERS,
        )
        tcr_data = core.compute_t_phenotype_scores(
            tcr_data,
            tpex_markers=TPEX_MARKERS,
            tex_markers=TEX_MARKERS,
            other_markers=T_OTHER_MARKERS,
        )
        for score_col, ylabel, fname in [
            ("Tpex_score", "Tpex score", "tpex_score"),
            ("Tex_score", "Tex score", "tex_score"),
        ]:
            score_table = core.prepare_barplot_score_table(tcr_data, score_col)
            tukey = core.run_tukey_pairwise(score_table, score_col)
            plot.plot_phenotype_barplot(
                score_table,
                score_col,
                ylabel=ylabel,
                tukey_result=tukey,
                output=fig_path(f"3_barplot_{fname}_tcr_pd1.pdf"),
            )

    # ------------------------------------------------------------------
    # Step: spatial scatter
    # ------------------------------------------------------------------
    if args.step in {"spatial", "all"}:
        bcr_merge = core.load_merged_tbcr(data_dir, "bcr")
        expand_map = core.load_expansion_table(data_dir, "bcr")
        bcr_merge = bcr_merge.copy()
        if "expand" not in bcr_merge.columns:
            key = expand_map.set_index(["sample_id", "clone"])["expand"]
            bcr_merge["expand"] = bcr_merge.set_index(["sample_id", "clone"]).index.map(key)

        for sample_prefix in bcr_merge["sample"].unique():
            lib_name = sample_prefix.split("-")[0]
            image_path = (
                SPACERANGER_ROOT
                / lib_name
                / "outs/binned_outputs/square_002um/spatial/tissue_hires_image.png"
            )
            scatter_df = core.prepare_spatial_scatter(
                bcr_merge,
                sample_prefix,
                scale_factor_dict,
            )
            plot.spatial_scatter(
                scatter_df,
                image_path=image_path if image_path.exists() else None,
                title=sample_prefix,
                output=fig_path(f"3_spatial_bcr_expansion_{sample_prefix}.pdf") if save else None,
            )


if __name__ == "__main__":
    main()
