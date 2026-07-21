"""Plotting helpers for TLS DEG and phenotype Figure 2 panels."""

from __future__ import annotations

from importlib import import_module

import colorsys
from typing import Any

import geopandas as gpd
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
import seaborn as sns
from PIL import Image
from scipy.stats import ttest_ind

_mod_2_tls_deg_phenotype = import_module("2_tls_deg_phenotype")
get_sig_label = _mod_2_tls_deg_phenotype.get_sig_label
pval_to_star = _mod_2_tls_deg_phenotype.pval_to_star


DEFAULT_CLUSTER_PALETTE = {
    0: "cadetblue",
    1: "#FFFF99",
    2: "#00CC99",
    3: "#008080",
    4: "#990066",
    5: "#DFC57B",
    6: "#FF9999",
    7: "#990000",
    8: "#3366CC",
    9: "#0D5886",
}


def desaturate(hex_color: str, factor: float = 0.5) -> str:
    """Return a desaturated hex color."""
    color = mcolors.to_hex(hex_color).lstrip("#")
    if len(color) == 3:
        color = "".join(ch * 2 for ch in color)
    rgb = tuple(int(color[i : i + 2], 16) for i in (0, 2, 4))
    r, g, b = [value / 255.0 for value in rgb]
    h, lightness, s = colorsys.rgb_to_hls(r, g, b)
    r2, g2, b2 = colorsys.hls_to_rgb(h, lightness, s * factor)
    return "#{:02x}{:02x}{:02x}".format(int(r2 * 255), int(g2 * 255), int(b2 * 255))


def get_cluster_palette(*, desaturate_rate: float = 0.7) -> dict[int, str]:
    """Return the standard spatial-cluster palette."""
    return {
        cluster_id: desaturate(color, desaturate_rate)
        for cluster_id, color in DEFAULT_CLUSTER_PALETTE.items()
    }


def plot_spatial_scatter(
    obs_df: pd.DataFrame,
    *,
    hue_col: str = "cluster",
    palette: dict[Any, str] | None = None,
    scale_factor: float = 1.0,
    image: Image.Image | None = None,
    point_size: float = 3.0,
    alpha: float = 1.0,
    show_legend: bool = True,
    draw_boundary: bool = True,
    ax: plt.Axes | None = None,
    x_col: str = "pxl_col_in_fullres",
    y_col: str = "pxl_row_in_fullres",
    title: str = "",
) -> plt.Axes:
    """Spatial scatter of Visium bins colored by a categorical column."""
    palette = palette or get_cluster_palette()
    created_fig = ax is None
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 7))

    min_x = obs_df[x_col].min() * scale_factor
    max_x = obs_df[x_col].max() * scale_factor
    min_y = obs_df[y_col].min() * scale_factor
    max_y = obs_df[y_col].max() * scale_factor

    if image is not None:
        ax.imshow(image)

    sns.scatterplot(
        x=obs_df[x_col] * scale_factor,
        y=obs_df[y_col] * scale_factor,
        s=point_size,
        palette=palette,
        edgecolor="none",
        hue=obs_df[hue_col].tolist(),
        alpha=alpha,
        ax=ax,
        legend=show_legend,
    )

    if show_legend:
        ax.legend(
            bbox_to_anchor=(1, 1),
            loc="upper left",
            borderaxespad=0,
            frameon=False,
            title="",
            markerscale=5,
        )

    if draw_boundary:
        ax.plot([min_x, max_x], [min_y, min_y], "--", linewidth=2, color="black")
        ax.plot([min_x, max_x], [max_y, max_y], "--", linewidth=2, color="black")
        ax.plot([min_x, min_x], [min_y, max_y], "--", linewidth=2, color="black")
        ax.plot([max_x, max_x], [min_y, max_y], "--", linewidth=2, color="black")
        ax.set_xlim(min_x - 100, max_x + 100)
        ax.set_ylim(min_y - 100, max_y + 100)

    sns.despine(left=True, bottom=True)
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.set_title(title)
    if created_fig:
        plt.tight_layout()
    return ax


def plot_volcano(
    volcano_df: pd.DataFrame,
    *,
    group_label_up: str = "Up in Mature",
    group_label_down: str = "Up in Immature",
    top_n: int = 50,
    invert_x: bool = True,
    output_path: str | None = None,
) -> plt.Axes:
    """Volcano plot of differential expression results."""
    genes = volcano_df["gene"].values
    logfoldchanges = volcano_df["logfoldchange"].values
    pvals_adj = volcano_df["pvals_adj"].values

    _, ax = plt.subplots(figsize=(6, 4))
    ax.scatter(-logfoldchanges, -np.log10(pvals_adj), alpha=0.5, color="gray", s=1, edgecolor="none")
    top_idx = np.argsort(pvals_adj)[:top_n]
    up_genes = logfoldchanges[top_idx] > 0
    down_genes = logfoldchanges[top_idx] < 0
    ax.scatter(
        -logfoldchanges[top_idx][up_genes],
        -np.log10(pvals_adj[top_idx][up_genes]),
        color="red",
        label=group_label_up,
        s=5,
        edgecolor="none",
    )
    ax.scatter(
        -logfoldchanges[top_idx][down_genes],
        -np.log10(pvals_adj[top_idx][down_genes]),
        color="blue",
        label=group_label_down,
        s=5,
        edgecolor="none",
    )

    try:
        from adjustText import adjust_text

        texts = [
            ax.text(-logfoldchanges[i], -np.log10(pvals_adj[i]), genes[i], fontsize=6, alpha=0.7)
            for i in top_idx
        ]
        adjust_text(
            texts,
            arrowprops={"arrowstyle": "-", "color": "gray", "alpha": 0.5},
            expand_points=(1.5, 1.5),
        )
    except ImportError:
        pass

    ax.set_xlabel("Log2 fold change")
    ax.set_ylabel(r"-log$_{10}$ $\mathbf{P}_{\mathrm{adj}}$")
    ax.legend(frameon=False, loc="upper right", bbox_to_anchor=(1.5, 0.8), markerscale=2)
    if invert_x:
        ax.invert_xaxis()
        ax.set_xticks([-10, -5, 0, 5, 10])
        ax.set_xticklabels([10, 5, 0, -5, -10])
    ax.set_ylim(bottom=0)
    sns.despine()
    plt.tight_layout()
    if output_path:
        plt.rcParams["pdf.fonttype"] = 42
        plt.savefig(output_path, dpi=300, bbox_inches="tight")
    return ax


def plot_max_tls_clustermap(
    clone_tls_proportion_df: pd.DataFrame,
    max_tls: pd.Series,
    *,
    n_tls: int = 7,
    output_path: str | None = None,
) -> Any:
    """Clustermap of per-clone TLS proportions colored by max TLS assignment."""
    row_colors = max_tls.map(
        {f"TLS_{i}": plt.cm.tab20b(i * 2) for i in range(1, n_tls + 1)}
    )
    grid = sns.clustermap(
        clone_tls_proportion_df,
        method="average",
        metric="cosine",
        cmap="magma",
        row_cluster=True,
        col_cluster=False,
        dendrogram_ratio=1e-10,
        cbar_pos=(0.7, 0.6, 0.05, 0.1),
        cbar_kws={"shrink": 0.5},
        figsize=(3, 6),
        vmax=1,
        row_colors=row_colors,
    )
    grid.ax_heatmap.set_yticks([])
    grid.ax_heatmap.set_xticks(
        np.arange(0, n_tls) + 0.5,
        [f"TLS_{i}" for i in range(1, n_tls + 1)],
        rotation=45,
        ha="right",
    )
    for i in range(1, n_tls + 1):
        grid.ax_row_dendrogram.bar(
            0, 0, color=plt.cm.tab20b(i * 2), label=f"TLS_{i}", linewidth=0
        )
    grid.ax_row_dendrogram.legend(
        title="Max TLS", bbox_to_anchor=(1.3, 1), loc="upper right", frameon=False
    )
    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches="tight")
    return grid


def plot_phenotype_boxplot(
    plot_df: pd.DataFrame,
    *,
    clone_label: str = "Lymphoid structure",
    exclude_subtypes: list[str] | None = None,
    output_path: str | None = None,
) -> plt.Axes:
    """Boxplot of B-cell subtype scores in mature vs immature TLS."""
    exclude_subtypes = exclude_subtypes or ["Stressed B"]
    subset = plot_df[plot_df["clone_label"] == clone_label].copy()
    b_subtypes = [b for b in subset["variable"].unique() if b not in exclude_subtypes]
    plot_data = subset[subset["variable"].isin(b_subtypes)].copy()
    plot_data["variable"] = pd.Categorical(
        plot_data["variable"], categories=b_subtypes, ordered=True
    )
    plot_data["TLS"] = pd.Categorical(
        plot_data["TLS"], categories=["Immature", "Mature"], ordered=True
    )

    _, ax = plt.subplots(figsize=(4, 4))
    sns.boxplot(
        data=plot_data,
        x="variable",
        y="value",
        hue="TLS",
        palette=["skyblue", "coral"],
        showfliers=False,
        width=0.7,
        linewidth=1.2,
        ax=ax,
    )
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles[:2], labels[:2], title="TLS", loc="best", frameon=False)
    ax.axhline(y=0, color="black", linewidth=0.5, linestyle="--")
    ax.set_ylabel("Signature score")
    ax.set_xlabel("")
    sns.despine(ax=ax)
    plt.xticks(rotation=25, ha="right")
    plt.ylim(-4, 5)
    plt.tight_layout()
    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches="tight")
    return ax


def plot_cell_type_boxplot(
    plot_df_norm: pd.DataFrame,
    pvals: dict[str, float | None],
    *,
    index_col: str = "index",
    output_path: str | None = None,
) -> plt.Axes:
    """Boxplot of normalized cell-type fractions with significance stars."""
    mean_vals = plot_df_norm.groupby([index_col, "TLS"])["value"].mean().unstack()
    sorted_index = mean_vals.sort_values("diff", ascending=False).index.tolist() if "diff" in mean_vals.columns else mean_vals.index.tolist()

    _, ax = plt.subplots(figsize=(6, 4))
    sns.boxplot(
        data=plot_df_norm,
        x=index_col,
        hue="TLS",
        y="value",
        order=sorted_index,
        palette=["skyblue", "coral"],
        fliersize=1,
        width=0.9,
        ax=ax,
    )
    ax.set_ylabel("Fraction of cells")
    ax.set_xlabel("")
    plt.xticks(rotation=25, ha="right")
    ax.legend(title="TLS", loc="upper left", bbox_to_anchor=(1, 1), frameon=False)
    sns.despine()

    y_max = plot_df_norm.groupby(index_col)["value"].max()
    y_offset = (plot_df_norm["value"].max() - plot_df_norm["value"].min()) * 0.05
    for i, idx in enumerate(sorted_index):
        star = pval_to_star(pvals.get(idx))
        if star:
            ax.text(i, y_max[idx] + y_offset, star, ha="center", va="bottom", fontsize=12)

    plt.tight_layout()
    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches="tight")
    return ax


def plot_lr_heatmap(
    pivot_df: pd.DataFrame,
    *,
    output_path: str | None = None,
) -> plt.Axes:
    """Heatmap of ligand-receptor spatial correlation scores."""
    _, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(pivot_df, cmap="RdBu_r", center=0, ax=ax)
    ax.set_xlabel("Receptor")
    ax.set_ylabel("Ligand")
    plt.tight_layout()
    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches="tight")
    return ax


def plot_gene_spatial_scatter(
    fdata: sc.AnnData,
    gene: str,
    *,
    image: Image.Image,
    scale_factor: float,
    cmap: str = "Spectral_r",
    output_path: str | None = None,
) -> plt.Axes:
    """Spatial expression scatter for one gene on H&E background."""
    _, ax = plt.subplots(figsize=(5, 5))
    ax.imshow(image)
    expression = fdata[:, gene].X.toarray().flatten()
    scatter = ax.scatter(
        fdata.obs["pxl_col_in_fullres"] * scale_factor,
        fdata.obs["pxl_row_in_fullres"] * scale_factor,
        c=expression,
        cmap=cmap,
        s=1,
        alpha=0.8,
        edgecolor="none",
    )
    plt.colorbar(scatter, ax=ax, label=gene)
    ax.set_xticks([])
    ax.set_yticks([])
    plt.tight_layout()
    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches="tight")
    return ax


def plot_tls_maturity_spatial(
    max_data: sc.AnnData,
    *,
    scale_factor: float,
    output_path: str | None = None,
) -> plt.Axes:
    """Spatial scatter of max-TLS assigned cells colored by maturity."""
    _, ax = plt.subplots(figsize=(6, 6))
    sns.scatterplot(
        x=max_data.obs["pxl_col_in_fullres"] * scale_factor,
        y=max_data.obs["pxl_row_in_fullres"] * scale_factor,
        hue=max_data.obs["TLS"],
        palette={"Mature": "red", "Immature": "blue"},
        s=1,
        edgecolor="none",
        ax=ax,
    )
    ax.legend(markerscale=5, frameon=False)
    plt.tight_layout()
    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches="tight")
    return ax


def plot_clone_diversity_boxplot(
    plot_df: pd.DataFrame,
    *,
    output_path: str | None = None,
) -> plt.Axes:
    """Boxplot comparing clone diversity metrics across TLS."""
    _, ax = plt.subplots(figsize=(4, 4))
    sns.boxplot(data=plot_df, x="metric", y="value", hue="TLS", palette=["skyblue", "coral"], ax=ax)
    ax.set_ylabel("Count")
    ax.set_xlabel("")
    sns.despine()
    plt.tight_layout()
    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches="tight")
    return ax
