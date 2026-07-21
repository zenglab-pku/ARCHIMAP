#!/usr/bin/env python3
"""Run Fig3 NMF, BCR lineage, and TCR response analysis + plotting."""

from __future__ import annotations

from importlib import import_module

import pickle
import os
from pathlib import Path

import numpy as np

_mod_3_nmf_lineage_response = import_module("3_nmf_lineage_response")
LINEAGE_NICHES = _mod_3_nmf_lineage_response.LINEAGE_NICHES
PROGRAM_NAMES = _mod_3_nmf_lineage_response.PROGRAM_NAMES
assign_tcr_expand_types = _mod_3_nmf_lineage_response.assign_tcr_expand_types
build_chi_contingency = _mod_3_nmf_lineage_response.build_chi_contingency
build_lineage_distance_pivot = _mod_3_nmf_lineage_response.build_lineage_distance_pivot
build_program_cluster_order = _mod_3_nmf_lineage_response.build_program_cluster_order
build_program_scores_df = _mod_3_nmf_lineage_response.build_program_scores_df
build_shared_lineage_df = _mod_3_nmf_lineage_response.build_shared_lineage_df
build_tcr_merged_df = _mod_3_nmf_lineage_response.build_tcr_merged_df
compute_h_correlation_matrix = _mod_3_nmf_lineage_response.compute_h_correlation_matrix
ensure_dir = _mod_3_nmf_lineage_response.ensure_dir
fit_consensus_clustering = _mod_3_nmf_lineage_response.fit_consensus_clustering
get_dendrogram_order = _mod_3_nmf_lineage_response.get_dendrogram_order
lineage_panel_table = _mod_3_nmf_lineage_response.lineage_panel_table
load_bcr_lineage_tables = _mod_3_nmf_lineage_response.load_bcr_lineage_tables
load_json_dict = _mod_3_nmf_lineage_response.load_json_dict
load_tcr_response_tables = _mod_3_nmf_lineage_response.load_tcr_response_tables
matched_shared_tcr_bins = _mod_3_nmf_lineage_response.matched_shared_tcr_bins
niche_distribution_props = _mod_3_nmf_lineage_response.niche_distribution_props
prepare_program_spatial_scatter = _mod_3_nmf_lineage_response.prepare_program_spatial_scatter
prepare_t_cell_hvg_data = _mod_3_nmf_lineage_response.prepare_t_cell_hvg_data
program_distribution_props = _mod_3_nmf_lineage_response.program_distribution_props
program_niche_heatmap_table = _mod_3_nmf_lineage_response.program_niche_heatmap_table
response_bin_indices = _mod_3_nmf_lineage_response.response_bin_indices
run_nmf_decomposition = _mod_3_nmf_lineage_response.run_nmf_decomposition
run_program_umap = _mod_3_nmf_lineage_response.run_program_umap
summarize_niche_chi_tests = _mod_3_nmf_lineage_response.summarize_niche_chi_tests
top_genes_per_program = _mod_3_nmf_lineage_response.top_genes_per_program
_mod_3_nmf_lineage_response_plot = import_module("3_nmf_lineage_response_plot")
PROGRAM_PALETTE = _mod_3_nmf_lineage_response_plot.PROGRAM_PALETTE
plot_all_clusters_response_panel = _mod_3_nmf_lineage_response_plot.plot_all_clusters_response_panel
plot_chi_heatmap = _mod_3_nmf_lineage_response_plot.plot_chi_heatmap
plot_flow_barplot = _mod_3_nmf_lineage_response_plot.plot_flow_barplot
plot_lineage_niche_panel = _mod_3_nmf_lineage_response_plot.plot_lineage_niche_panel
plot_nmf_corr_heatmap = _mod_3_nmf_lineage_response_plot.plot_nmf_corr_heatmap
plot_program_cluster_boxplot = _mod_3_nmf_lineage_response_plot.plot_program_cluster_boxplot
plot_program_gene_rank = _mod_3_nmf_lineage_response_plot.plot_program_gene_rank
plot_program_niche_heatmap = _mod_3_nmf_lineage_response_plot.plot_program_niche_heatmap
plot_umap_colored = _mod_3_nmf_lineage_response_plot.plot_umap_colored
plot_umap_niche = _mod_3_nmf_lineage_response_plot.plot_umap_niche
plot_umap_response_density = _mod_3_nmf_lineage_response_plot.plot_umap_response_density
spatial_scatter = _mod_3_nmf_lineage_response_plot.spatial_scatter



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


def main() -> None:
    # Paths
    base = _resolve('1_hd_ffpe/13_PD1')
    h5_path = base / "h5_files/pd1_merged_clustered_cleaned.h5"
    tcr_path = base / "data/pd1_merged.tcr.tsv"
    tcr_expand_path = base / "data/pd1_merged.tcr.expansion.tsv"
    tcr_cluster_path = base / "data/pd1_merged.tcr.cluster_label.redo.tsv"
    bcr_path = base / "data/pd1_merged.bcr.tsv"
    cdr1_path = base / "data/pd1_merge.cdr1.tsv"
    cdr2_path = base / "data/pd1_merge.cdr2.tsv"
    bcr_cluster_path = base / "data/pd1_merged.bcr.cluster_label.redo.tsv"
    bcr_expand_path = base / "data/pd1_merged.bcr.expansion.tsv"
    ref_cdr_path = _resolve('spatial_pipeline/scripts/sequences_cdr.txt')
    diameter_json = base / "data/diameter_dict.json"
    scale_json = base / "data/scale_factor_dict.json"

    temp_dir = ensure_dir(base / "_temp")
    data_dir = ensure_dir(base / "data")
    fig_dir = ensure_dir(base / "figures")
    fig_other = ensure_dir(base / "figures/Other")
    hvg_cache = base / "h5_files/t_hvg_data.h5ad"

    # NMF parameters
    n_components = 40
    n_top_genes = 5000
    random_state = 0
    rerun_nmf = False
    spatial_sample_id = "P01_before_response"
    spatial_program = "Program 1"

    # Lineage panel parameters
    lineage_niches = LINEAGE_NICHES
    lineage_nonresponse_expand = ["Post", "Shared", "Pre"]
    lineage_response_expand = ["Post", "Shared"]

    # Output toggles
    run_nmf = True
    run_lineage = True
    run_response = True

    diameter_dict = load_json_dict(diameter_json)
    scale_factor_dict = load_json_dict(scale_json)

    # ------------------------------------------------------------------
    # G: NMF on T-cell bins
    # ------------------------------------------------------------------
    if run_nmf:
        print("Preparing T-cell HVG data...")
        if hvg_cache.exists() and not rerun_nmf:
            import scanpy as sc

            hvg_data = sc.read_h5ad(hvg_cache)
        else:
            hvg_data = prepare_t_cell_hvg_data(
                h5_path,
                tcr_path,
                diameter_dict,
                n_top_genes=n_top_genes,
            )
            hvg_data.write_h5ad(hvg_cache)

        w_path = temp_dir / "W_40_pd1.npy"
        h_path = temp_dir / "H_40_pd1.npy"
        consensus_path = temp_dir / "consensus_model_pd1.pkl"

        if rerun_nmf or not w_path.exists() or not h_path.exists():
            print(f"Running NMF ({n_components} components)...")
            w, h, model = run_nmf_decomposition(
                hvg_data,
                n_components=n_components,
                random_state=random_state,
            )
            np.save(w_path, w)
            np.save(h_path, h)
            corr_matrix = compute_h_correlation_matrix(h)
            consensus = fit_consensus_clustering(corr_matrix)
            with open(consensus_path, "wb") as fh:
                pickle.dump(consensus, fh)
        else:
            w = np.load(w_path)
            h = np.load(h_path)
            corr_matrix = compute_h_correlation_matrix(h)
            with open(consensus_path, "rb") as fh:
                consensus = pickle.load(fh)

        order = get_dendrogram_order(corr_matrix)
        cluster_order = build_program_cluster_order(order)
        w_df = build_program_scores_df(w, hvg_data, cluster_order)
        umap_coords = run_program_umap(w_df, random_state=random_state)
        gene_lists = top_genes_per_program(h, hvg_data, cluster_order)

        mean_h_values = []
        for group in cluster_order:
            idx = np.argsort(h[list(group)].mean(axis=0))[::-1][:5000]
            mean_h_values.append(h[list(group)].mean(axis=0)[idx])

        print("Plotting NMF outputs...")
        plot_program_gene_rank(
            gene_lists,
            mean_h_values,
            output=fig_dir / "3_scatter_nmf_feature_genes_rank_pd1.pdf",
        )
        plot_program_cluster_boxplot(
            w_df,
            output=fig_dir / "3_boxplot_nmf_feature_cluster_score_pd1.pdf",
        )
        for i, program in enumerate(PROGRAM_NAMES, start=1):
            plot_umap_colored(
                umap_coords,
                w_df[program].values,
                output=fig_dir / f"3_scatter_umap_program_{i}.pdf",
            )
        plot_umap_colored(
            umap_coords,
            w_df["Program 4"].values,
            vmax=0.15,
            output=fig_dir / "3_scatter_umap_program_4_pd1.pdf",
        )
        plot_umap_niche(
            umap_coords,
            w_df["niche"].astype(str),
            output=fig_dir / "3_scatter_umap_cluster_pd1.pdf",
        )

        matched_bins = matched_shared_tcr_bins(tcr_expand_path, tcr_path)
        for timepoint, stem in [("before", "before"), ("after", "after")]:
            idx_map = {
                "response": response_bin_indices(w_df, matched_bins, timepoint=timepoint, response="response"),
                "non-response": response_bin_indices(
                    w_df, matched_bins, timepoint=timepoint, response="non-response"
                ),
            }
            plot_umap_response_density(
                umap_coords,
                idx_map,
                output=fig_dir / f"3_scatter_umap_response_non_response_density_{stem}_pd1.pdf",
            )

        for response, stem in [("response", "response"), ("non-response", "non_response")]:
            props = program_distribution_props(w_df, response=response)
            plot_flow_barplot(
                props,
                palette=PROGRAM_PALETTE,
                title=f"Program distribution: before vs after ({response})",
                legend_title="Program",
                output=fig_dir / f"3_barplot_program_distribution_before_vs_after_{stem}.pdf",
            )

        niche_palette = {
            "Plasma-Fibroblasts": plt_cm_tab20b(5),
            "Keratinization Malignant": plt_cm_tab20b(1),
            "Smooth Muscle": plt_cm_tab20b(10),
            "Normal mucosa": plt_cm_tab20b(18),
            "B cell aggregates": plt_cm_tab20b(15),
            "TLS like aggregates": plt_cm_tab20b(12),
            "SPP1 Macrophages": plt_cm_tab20b(14),
            "Stressed Malignant": plt_cm_tab20b(0),
            "Tissue remodeling": plt_cm_tab20b(8),
            "IL1B Macrophages": plt_cm_tab20b(13),
            "Fibrosis": plt_cm_tab20b(6),
            "Microbiota-malignant": plt_cm_tab20b(2),
        }
        for response, stem in [("response", "response"), ("non-response", "non_response")]:
            props = niche_distribution_props(w_df, response=response)
            palette = {k: niche_palette.get(k, (0.5, 0.5, 0.5, 1.0)) for k in props.index}
            plot_flow_barplot(
                props,
                palette=palette,
                title=f"Niche distribution: before vs after ({response})",
                legend_title="Niche",
                output=fig_dir / f"3_barplot_niche_distribution_before_vs_after_{stem}.pdf",
            )

        plot_program_niche_heatmap(
            program_niche_heatmap_table(w_df),
            output=fig_dir / "3_heatmap_program_niche_pd1.pdf",
        )
        plot_nmf_corr_heatmap(
            corr_matrix,
            cluster_order,
            order,
            output=fig_dir / "3_heatmap_nmf_t_cell_bins_corr_pd1.pdf",
        )

        scatter_df = prepare_program_spatial_scatter(
            hvg_data,
            w_df,
            sample_id=spatial_sample_id,
            value_col=spatial_program,
            scale_factor_dict=scale_factor_dict,
        )
        spatial_scatter(
            scatter_df,
            continuous=True,
            title=f"{spatial_program} on {spatial_sample_id}",
            output=fig_dir / f"3_spatial_scatter_{spatial_program.replace(' ', '_').lower()}_{spatial_sample_id}.pdf",
        )

        w_df.to_csv(data_dir / "nmf_t_cell_program_scores.tsv", sep="\t")

    # ------------------------------------------------------------------
    # H: BCR lineage germline distance
    # ------------------------------------------------------------------
    if run_lineage:
        print("Running BCR lineage analysis...")
        tables = load_bcr_lineage_tables(
            bcr_path,
            cdr1_path,
            cdr2_path,
            bcr_cluster_path,
            bcr_expand_path,
            ref_cdr_path,
            diameter_dict,
        )
        shared_df = build_shared_lineage_df(tables)
        distance_pivot = build_lineage_distance_pivot(shared_df, tables["bcr_expand_df"])

        nonresponse_panel = lineage_panel_table(
            distance_pivot,
            shared_df,
            response="non-response",
            expand_values=lineage_nonresponse_expand,
            niches=lineage_niches,
        )
        response_panel = lineage_panel_table(
            distance_pivot,
            shared_df,
            response="response",
            expand_values=lineage_response_expand,
            niches=lineage_niches,
        )

        plot_lineage_niche_panel(
            nonresponse_panel,
            lineage_niches,
            response="non-response",
            colors=("lightskyblue", "royalblue"),
            output=fig_dir / "3_boxplot_niche_lineage_pre_post_max_non-response_pd1.pdf",
        )
        plot_lineage_niche_panel(
            response_panel,
            lineage_niches,
            response="response",
            colors=("lightcoral", "tomato"),
            output=fig_dir / "3_boxplot_niche_lineage_pre_post_max_response_pd1.pdf",
        )
        distance_pivot.to_csv(data_dir / "bcr_lineage_distance_pivot.tsv", sep="\t", index=False)

    # ------------------------------------------------------------------
    # M: TCR shared-clone response tests
    # ------------------------------------------------------------------
    if run_response:
        print("Running TCR response analysis...")
        tcr_expand_df, tcr_proportion_df = load_tcr_response_tables(tcr_expand_path, tcr_cluster_path)
        tcr_df = build_tcr_merged_df(tcr_expand_df, tcr_proportion_df)
        assigned_tcr_df = assign_tcr_expand_types(tcr_df)

        depleted_summary = summarize_niche_chi_tests(
            tcr_df,
            shared_values=("Post", "Pre", "Shared"),
            depleted_values=("Pre-Only",),
            compare_response=True,
        )
        newly_summary = summarize_niche_chi_tests(
            tcr_df,
            shared_values=("Post", "Pre", "Shared"),
            depleted_values=("Post-Only",),
            compare_response=True,
        )

        plot_all_clusters_response_panel(
            depleted_summary,
            prop_cols=["shared_nr", "depleted_nr", "shared_r", "depleted_r"],
            count_cols=["shared_nr_n", "depleted_nr_n", "shared_r_n", "depleted_r_n"],
            col_labels=[
                "Non-response\nShared",
                "Non-response\nDepleted",
                "Response\nShared",
                "Response\nDepleted",
            ],
            title="Shared vs Depleted TCR clone proportion by cluster",
            suptitle="Response vs Non-response: Shared TCR clone depletion across spatial clusters",
            output=fig_other / "3_heatmap_all_clusters_shared_tcr_proportion_response_vs_non-response.pdf",
        )
        newly_summary = newly_summary.rename(
            columns={
                "depleted_nr": "newly_nr",
                "depleted_r": "newly_r",
                "depleted_nr_n": "newly_nr_n",
                "depleted_r_n": "newly_r_n",
            }
        )
        plot_all_clusters_response_panel(
            newly_summary,
            prop_cols=["shared_nr", "newly_nr", "shared_r", "newly_r"],
            count_cols=["shared_nr_n", "newly_nr_n", "shared_r_n", "newly_r_n"],
            col_labels=[
                "Non-response\nShared",
                "Non-response\nNewly-Emerged",
                "Response\nShared",
                "Response\nNewly-Emerged",
            ],
            title="Shared vs Newly-Emerged TCR clone proportion by cluster",
            suptitle="Response vs Non-response: Shared TCR clone newly-emerged across spatial clusters",
            output=fig_other / "3_heatmap_all_clusters_newly_emerged-shared_tcr_proportion_response_vs_non-response.pdf",
        )

        for niche, ylabels, stem in [
            ("Fibroblasts", ["Fibroblasts", "Others"], "fibroblasts"),
            ("Mucosal Epithelial", ["Normal Mucosa", "Others"], "mucosa"),
        ]:
            for response_flag, tag in [(False, "response"), (True, "non-response")]:
                sub = tcr_df[~tcr_df.index.str.contains("non-response")] if not response_flag else tcr_df[
                    tcr_df.index.str.contains("non-response")
                ]
                counts, p = build_chi_contingency(sub, niche=niche)
                plot_chi_heatmap(
                    counts,
                    title=f"Shared TCR clones\nChi-square p={p:.2e}",
                    xticklabels=["Shared", "Depleted"],
                    yticklabels=ylabels,
                    output=fig_other / f"3_hetamap_{stem}_shared_tcr_proportion_{tag}_clone_count.pdf",
                )

        fibro_counts, fibro_p = build_chi_contingency(
            tcr_df[tcr_df["niche"] == "Fibroblasts"],
            compare_response=True,
        )
        plot_chi_heatmap(
            fibro_counts,
            title=f"Fibroblasts shared clones\nChi-square p={fibro_p:.2e}",
            xticklabels=["Shared", "Depleted"],
            yticklabels=["Non-response", "Response"],
            fmt=".3f",
            output=fig_other / "3_hetamap_fibroblasts_shared_tcr_proportion_response_vs_non-response_clone_count.pdf",
        )

        for response_flag, tag in [(False, "response"), (True, "non-response")]:
            sub = assigned_tcr_df[~assigned_tcr_df["sample_id"].str.contains("non-response")].copy() if not response_flag else assigned_tcr_df[
                assigned_tcr_df["sample_id"].str.contains("non-response")
            ].copy()
            sub["expand"] = sub["expand_type"]
            counts, p = build_chi_contingency(
                sub,
                niche="Fibroblasts",
                shared_values=("Kept",),
                depleted_values=("Lost",),
            )
            plot_chi_heatmap(
                counts,
                title=f"Kept TCR clones\nChi-square p={p:.2e}",
                xticklabels=["Retained", "Transferred"],
                yticklabels=["Fibroblasts niche", "Others"],
                fmt=".3f",
                output=fig_other / f"3_hetamap_fibroblasts_dynamic_tcr_proportion_{tag}_clone_count.pdf",
            )

        assigned_tcr_df.to_csv(data_dir / "pd1_merged.tcr.expansion.assigned.tsv", sep="\t")
        depleted_summary.to_csv(data_dir / "tcr_response_depleted_summary.tsv", sep="\t", index=False)

    print("Done.")


def plt_cm_tab20b(index: int) -> tuple[float, float, float, float]:
    """Return tab20b color by index for niche palettes."""
    import matplotlib.pyplot as plt

    return plt.cm.tab20b(index)


if __name__ == "__main__":
    main()
