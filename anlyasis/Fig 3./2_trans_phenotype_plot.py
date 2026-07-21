"""Plotting helpers for microbiome BCR/TCR phenotype Figure 3 panels."""

from __future__ import annotations

from importlib import import_module

from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from adjustText import adjust_text
from matplotlib import patches

_mod_2_microbiome_phenotype = import_module("2_trans_phenotype")
StackedBarResult = _mod_2_microbiome_phenotype.StackedBarResult


DEG_GROUP_PALETTE = {
    "both sig up": "red",
    "both sig down": "blue",
    "only sig up in before": "gray",
    "only sig up in after": "gray",
    "only sig down in before": "gray",
    "only sig down in after": "gray",
    "neither": "gray",
}

FIBRO_PALETTE = {
    "myofibro": "khaki",
    "progenitor": "purple",
    "inflammatory": "red",
    "unknown": "gray",
}

CLONE_GROUP_PALETTE = {
    "Kept": "blue",
    "Lost": "maroon",
    "New": "maroon",
    "Pre-Only": "skyblue",
    "Shared": "tomato",
    "Post-Only": "skyblue",
    "response": "tomato",
    "non-response": "skyblue",
}


def configure_pdf_font() -> None:
    """Use TrueType fonts in PDF exports."""
    plt.rcParams["pdf.fonttype"] = 42


def save_figure(path: str | None, *, dpi: int = 300) -> None:
    """Save the current figure when a path is provided."""
    if path:
        configure_pdf_font()
        plt.savefig(path, dpi=dpi, bbox_inches="tight")


def spatial_scatter(
    obs_df: pd.DataFrame,
    *,
    hue_col: str,
    palette: dict[Any, str],
    x_col: str = "pxl_col_in_fullres",
    y_col: str = "pxl_row_in_fullres",
    point_size: float = 2.0,
    marker: str = "o",
    alpha: float = 1.0,
    edgecolor: str | None = "none",
    show_legend: bool = False,
    ax: plt.Axes | None = None,
    figsize: tuple[float, float] = (7, 7),
    title: str = "",
) -> plt.Axes:
    """Unified spatial scatter for all microbiome phenotype panels."""
    created = ax is None
    if ax is None:
        _, ax = plt.subplots(figsize=figsize)
    if obs_df.empty:
        ax.set_title(title)
        return ax
    sns.scatterplot(
        data=obs_df,
        x=x_col,
        y=y_col,
        hue=hue_col,
        palette=palette,
        s=point_size,
        marker=marker,
        alpha=alpha,
        edgecolor=edgecolor,
        legend=show_legend,
        ax=ax,
    )
    if show_legend:
        ax.legend(frameon=False, loc="upper right", markerscale=4)
    ax.set_title(title)
    ax.axis("off")
    if created:
        plt.tight_layout()
    return ax


def plot_volcano(
    deg_df: pd.DataFrame,
    *,
    ref_group: str,
    up_label: str,
    down_label: str,
    top_n_each: int = 50,
    logfc_clip: tuple[float, float] = (-20, 20),
    padj_floor: float = 1e-100,
    figsize: tuple[float, float] = (6, 4),
    invert_x: bool = False,
    output_path: str | None = None,
    dpi: int = 300,
) -> plt.Axes:
    """Volcano plot from a DEG table."""
    genes = deg_df["gene"].to_numpy()
    logfc = deg_df["logfc"].clip(*logfc_clip).to_numpy()
    padj = deg_df["padj"].clip(padj_floor, 1).to_numpy()
    _, ax = plt.subplots(figsize=figsize)
    ax.scatter(-logfc, -np.log10(padj), alpha=0.5, color="gray", s=3, edgecolor="none")
    up_idx = np.where(logfc > 0)[0]
    down_idx = np.where(logfc < 0)[0]
    top_up = up_idx[np.argsort(padj[up_idx])[:top_n_each]] if len(up_idx) else []
    top_down = down_idx[np.argsort(padj[down_idx])[:top_n_each]] if len(down_idx) else []
    ax.scatter(
        -logfc[top_up],
        -np.log10(padj[top_up]),
        color="tomato",
        label=up_label,
        s=20,
        edgecolor="none",
    )
    ax.scatter(
        -logfc[top_down],
        -np.log10(padj[top_down]),
        color="skyblue",
        label=down_label,
        s=20,
        edgecolor="none",
    )
    texts = []
    for idx in np.concatenate([top_up, top_down]):
        texts.append(
            ax.text(
                -logfc[idx],
                -np.log10(padj[idx]),
                genes[idx],
                fontsize=9,
                alpha=0.7,
                fontweight="bold",
            )
        )
    if texts:
        adjust_text(
            texts,
            arrowprops=dict(arrowstyle="-", color="gray", alpha=0.5),
            expand_points=(1.5, 1.5),
        )
    ax.set_xlabel("Log2 fold change")
    ax.set_ylabel("-log10(adjusted p-value)")
    ax.legend(frameon=False, loc="upper right", bbox_to_anchor=(1.5, 0.8), markerscale=2)
    ax.set_ylim(0, None)
    if invert_x:
        ax.invert_xaxis()
        ax.set_xticks([-10, -5, 0, 5, 10])
        ax.set_xticklabels([10, 5, 0, -5, -10])
    sns.despine()
    plt.tight_layout()
    save_figure(output_path, dpi=dpi)
    return ax


def plot_prepost_deg_scatter(
    plot_df: pd.DataFrame,
    *,
    x_col: str,
    y_col: str,
    highlight_gene: str | None = "LOXL2",
    xlim: tuple[float, float] | None = (-10, 10),
    ylim: tuple[float, float] | None = (-10, 10),
    figsize: tuple[float, float] = (5, 5),
    output_path: str | None = None,
    dpi: int = 72,
) -> plt.Axes:
    """Pre vs post logFC scatter with concordant DEG labels."""
    _, ax = plt.subplots(figsize=figsize)
    alpha = []
    sizes = []
    for gene in plot_df.index:
        group = plot_df.loc[gene, "deg_group"]
        if gene == highlight_gene:
            alpha.append(1.0)
            sizes.append(40)
        elif group in {"both sig up", "both sig down"}:
            alpha.append(1.0)
            sizes.append(5)
        else:
            alpha.append(0.1)
            sizes.append(1)
    sns.scatterplot(
        data=plot_df.reset_index(),
        x=x_col,
        y=y_col,
        hue="deg_group",
        legend=False,
        palette=DEG_GROUP_PALETTE,
        alpha=alpha,
        size=sizes,
        sizes=(1, 40),
        edgecolor="black",
        ax=ax,
    )
    up_texts = []
    down_texts = []
    highlight_texts = []
    for gene in plot_df.index:
        x_val = plot_df.loc[gene, x_col]
        y_val = plot_df.loc[gene, y_col]
        if gene == highlight_gene:
            highlight_texts.append(
                ax.text(
                    x_val,
                    y_val,
                    gene,
                    fontsize=9,
                    ha="center",
                    va="center",
                    weight="bold",
                    color="black",
                    bbox=dict(facecolor="yellow", edgecolor="black", boxstyle="round,pad=0.15"),
                )
            )
        elif plot_df.loc[gene, "deg_group"] == "both sig up":
            up_texts.append(
                ax.text(x_val, y_val, gene, fontsize=6, ha="center", va="center", weight="bold")
            )
        elif plot_df.loc[gene, "deg_group"] == "both sig down":
            down_texts.append(
                ax.text(x_val, y_val, gene, fontsize=6, ha="center", va="center", weight="bold")
            )
    if up_texts:
        adjust_text(up_texts, arrowprops=dict(arrowstyle="-", color="black", lw=0.5))
    if down_texts:
        adjust_text(down_texts, arrowprops=dict(arrowstyle="-", color="black", lw=0.5))
    if highlight_texts:
        adjust_text(
            highlight_texts,
            arrowprops=dict(arrowstyle="-", color="orange", lw=1.0),
        )
    if xlim:
        ax.set_xlim(*xlim)
    if ylim:
        ax.set_ylim(*ylim)
    for q in (0.05, 0.95):
        ax.axvline(plot_df[x_col].quantile(q), color="black", linewidth=0.5, linestyle="--")
        ax.axhline(plot_df[y_col].quantile(q), color="black", linewidth=0.5, linestyle="--")
    ax.set_xlabel("L2FC (Pre)")
    ax.set_ylabel("L2FC (Post)")
    plt.tight_layout()
    save_figure(output_path, dpi=dpi)
    return ax


def plot_fibro_stacked_bar(
    bar_data: StackedBarResult,
    *,
    ylabel: str,
    mode_label: str,
    output_path: str | None = None,
    dpi: int = 300,
) -> plt.Axes:
    """Stacked bar chart of fibroblast subtype composition."""
    fig, ax = plt.subplots(figsize=(10, 6))
    bottom = np.zeros(len(bar_data.x_positions))
    for cluster in ["myofibro", "progenitor", "inflammatory", "unknown"]:
        y = bar_data.values[cluster].to_numpy()
        ax.bar(
            bar_data.x_positions,
            y,
            label=cluster,
            bottom=bottom,
            color=FIBRO_PALETTE[cluster],
            width=0.85,
        )
        bottom = bottom + y
    ax.set_xticks(bar_data.x_positions)
    ax.set_xticklabels(bar_data.xticklabels, rotation=90)
    gap_pos = []
    pos = 0.0
    for grp_idx, (_grp, start, end) in enumerate(bar_data.group_indices[:-1]):
        pos += end - start
        gap_pos.append(pos - 0.5 + 0.5)
        pos += 1.0
    for gap in gap_pos:
        ax.axvline(gap, color="gray", lw=1, ls="--", alpha=0.5)
    tick_pos = [(start + end - 1) / 2 for _grp, start, end in bar_data.group_indices]
    ax.set_xticks(tick_pos)
    ax.set_xticklabels(
        ["Before\nResponse", "After\nResponse", "Before\nNon-Response", "After\nNon-Response"],
        rotation=0,
        fontsize=8,
    )
    ax.set_ylabel(ylabel)
    ax.set_xlabel("Sample ID")
    ax.legend(title="Fibroblast Cluster", bbox_to_anchor=(1.05, 1), loc="upper left", frameon=False)
    ymax = max(bottom) if len(bottom) else 1.0
    for (group_a, group_b), pval in bar_data.p_values:
        group_a_idx = [i for i, (g, _, _) in enumerate(bar_data.group_indices) if g == group_a]
        group_b_idx = [i for i, (g, _, _) in enumerate(bar_data.group_indices) if g == group_b]
        if not group_a_idx or not group_b_idx:
            continue
        start_a, end_a = bar_data.group_indices[group_a_idx[0]][1:]
        start_b, end_b = bar_data.group_indices[group_b_idx[0]][1:]
        bar_x = ((start_a + end_a - 1) / 2 + (start_b + end_b - 1) / 2) / 2
        label = f"p={pval:.2e}" if not np.isnan(pval) else "n/a"
        ax.text(bar_x, ymax * 1.05, label, ha="center", va="bottom", fontsize=10, color="k")
    ax.set_title(mode_label)
    sns.despine()
    plt.tight_layout()
    save_figure(output_path, dpi=dpi)
    return ax


def plot_fibro_spatial(
    mdata,
    plot_df: pd.DataFrame,
    *,
    sample: str,
    clone_groups: list[str] | None = None,
    roi_rect: tuple[float, float, float, float] | None = None,
    xlim: tuple[float, float] | None = None,
    ylim: tuple[float, float] | None = None,
    figsize: tuple[float, float] = (7, 7),
    fibro_size: float = 2.0,
    clone_size: float = 2.0,
    clone_marker: str = "s",
    show_background: bool = True,
    output_path: str | None = None,
    dpi: int = 300,
) -> plt.Axes:
    """Spatial map of fibroblast classes with optional clone overlays."""
    fdata = mdata[mdata.obs["sample"] == sample].copy()
    fibro_mask = fdata.obs["cluster_name"].str.contains("Fibroblasts", na=False)
    _, ax = plt.subplots(figsize=figsize)
    if show_background:
        bg = fdata.obs[~fibro_mask]
        sns.scatterplot(
            x=bg["pxl_col_in_fullres"],
            y=bg["pxl_row_in_fullres"],
            color="silver",
            s=fibro_size,
            alpha=0.05,
            edgecolor="none",
            ax=ax,
        )
    spatial_scatter(
        fdata.obs[fibro_mask],
        hue_col="fibro_cluster",
        palette=FIBRO_PALETTE,
        point_size=fibro_size,
        alpha=1.0,
        ax=ax,
        title="",
    )
    sample_plot = plot_df[plot_df["sample"] == sample]
    if clone_groups is not None:
        sample_plot = sample_plot[sample_plot["group"].isin(clone_groups)]
    if not sample_plot.empty:
        spatial_scatter(
            sample_plot,
            hue_col="group",
            palette=CLONE_GROUP_PALETTE,
            x_col="pxl_col_in_fullres_shifted",
            y_col="pxl_row_in_fullres_shifted",
            point_size=clone_size,
            marker=clone_marker,
            edgecolor="black",
            ax=ax,
            title="",
        )
    if roi_rect is not None:
        rect = patches.Rectangle(
            (roi_rect[0], roi_rect[1]),
            roi_rect[2],
            roi_rect[3],
            linewidth=1,
            edgecolor="black",
            facecolor="none",
        )
        ax.add_patch(rect)
    title = sample_plot["sample_id"].iloc[0] if not sample_plot.empty else sample
    ax.set_title(title)
    if xlim:
        ax.set_xlim(*xlim)
    if ylim:
        ax.set_ylim(*ylim)
    ax.axis("off")
    plt.tight_layout()
    save_figure(output_path, dpi=dpi)
    return ax


def plot_fibro_heatmap(
    heatmap: np.ndarray,
    *,
    title: str,
    output_path: str | None = None,
    dpi: int = 300,
) -> plt.Axes:
    """Heatmap of myofibro vs others proportions across Kept/Lost."""
    _, ax = plt.subplots(figsize=(3.2, 2.8))
    sns.heatmap(
        heatmap,
        annot=True,
        fmt=".3f",
        cmap="Blues",
        vmin=0,
        vmax=1,
        xticklabels=["Kept", "Lost"],
        yticklabels=["Myofibro", "Others"],
        cbar=True,
        annot_kws={"size": 13},
        ax=ax,
    )
    ax.set_title(title, fontsize=13)
    ax.set_xlabel("")
    ax.set_ylabel("")
    plt.yticks(rotation=0)
    plt.xticks(rotation=0)
    plt.tight_layout()
    save_figure(output_path, dpi=dpi)
    return ax


def plot_go_odds_scatter(
    plot_df: pd.DataFrame,
    *,
    output_path: str | None = None,
    dpi: int = 300,
) -> plt.Axes:
    """Scatter of GO odds ratios before vs after treatment."""
    _, ax = plt.subplots(figsize=(5, 5))
    sns.scatterplot(
        x=plot_df["Odds Ratio_before"],
        y=plot_df["Odds Ratio_after"],
        hue=plot_df["sig"],
        palette={
            "both sig": "red",
            "only sig in before": "blue",
            "only sig in after": "green",
            "neither": "gray",
        },
        legend=False,
        s=5,
        edgecolor="none",
        ax=ax,
    )
    ax.axvline(0, color="black", linewidth=0.5, linestyle="--")
    ax.axhline(0, color="black", linewidth=0.5, linestyle="--")
    ax.set_xlabel("Odds Ratio (Pre)")
    ax.set_ylabel("Odds Ratio (Post)")
    plt.tight_layout()
    save_figure(output_path, dpi=dpi)
    return ax
