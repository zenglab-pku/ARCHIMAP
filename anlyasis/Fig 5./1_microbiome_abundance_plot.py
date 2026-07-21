"""Plotting helpers for microbiome abundance Figure 5 panels.
"""

from __future__ import annotations

from importlib import import_module

from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.patches import Ellipse

_mod_1_microbiome_abundance = import_module("1_microbiome_abundance")
FusobacteriumResult = _mod_1_microbiome_abundance.FusobacteriumResult
LdaResult = _mod_1_microbiome_abundance.LdaResult
TaxaSignBarResult = _mod_1_microbiome_abundance.TaxaSignBarResult
VolcanoResult = _mod_1_microbiome_abundance.VolcanoResult


CATEGORY_PALETTE = {
    "Response_Before": "coral",
    "Response_After": "maroon",
    "Non-response_Before": "lightskyblue",
    "Non-response_After": "navy",
}

RESPONSE_PALETTE = {"response": "skyblue", "non-response": "coral"}
TAXA_SIGN_PALETTE = {"Negative": "skyblue", "Positive": "coral"}


def _save_or_show(fig: plt.Figure, output_file: str | None, *, dpi: int = 300) -> None:
    if output_file:
        plt.rcParams["pdf.fonttype"] = 42
        fig.savefig(output_file, dpi=dpi, bbox_inches="tight")
        plt.close(fig)
    else:
        plt.show()


def spatial_scatter(
    ax: plt.Axes,
    x: pd.Series | np.ndarray,
    y: pd.Series | np.ndarray,
    *,
    color: str | np.ndarray = "gray",
    size: float | np.ndarray = 20.0,
    alpha: float = 1.0,
    edgecolor: str | None = "none",
    linewidth: float = 0.5,
    zorder: int = 2,
    cmap: str | None = None,
    norm: Any | None = None,
) -> plt.PathCollection:
    """Unified styled scatter used by PCA, volcano, LDA, and grid panels."""
    kwargs: dict[str, Any] = {
        "x": x,
        "y": y,
        "s": size,
        "alpha": alpha,
        "edgecolors": edgecolor,
        "linewidths": linewidth if edgecolor else 0.0,
        "zorder": zorder,
    }
    if cmap is not None:
        kwargs["c"] = color
        kwargs["cmap"] = cmap
        if norm is not None:
            kwargs["norm"] = norm
    else:
        kwargs["c"] = color
    return ax.scatter(**kwargs)


def plot_genus_abundance_bar(
    plot_df: pd.DataFrame,
    output_file: str | None = None,
    *,
    figsize: tuple[float, float] = (8, 4),
) -> plt.Figure:
    """Stacked bar chart of top-genus relative abundance across samples."""
    fig, ax = plt.subplots(figsize=figsize)
    colors = sns.color_palette("tab20b", n_colors=len(plot_df.index))
    plot_df.T.plot(kind="bar", stacked=True, ax=ax, color=colors, width=0.8, edgecolor="none")
    ax.set_xlabel("")
    ax.set_ylabel("Relative Abundance")
    ax.legend(bbox_to_anchor=(1.05, 1), loc="upper left", title="Taxonomy", fontsize=8, frameon=False)
    ax.set_xticks(np.arange(0, len(plot_df.columns), 2) + 0.5)
    ax.set_xticklabels(plot_df.columns.str.split("_").str[0][::2], rotation=45, ha="right")
    fig.tight_layout()
    sns.despine(ax=ax)
    _save_or_show(fig, output_file)
    return fig


def plot_microbe_genus_count_box(
    group_df: pd.DataFrame,
    output_file: str | None = None,
    *,
    figsize: tuple[float, float] = (2, 3),
) -> plt.Figure:
    """Box/strip plot of unique genus counts by timepoint and response."""
    fig, ax = plt.subplots(figsize=figsize)
    palette = ["coral", "lightskyblue"]
    sns.boxplot(
        data=group_df,
        x="timepoint",
        y="micro",
        hue="response",
        palette=palette,
        showfliers=False,
        dodge=True,
        linewidth=1,
        linecolor="black",
        ax=ax,
        legend=False,
    )
    sns.stripplot(
        data=group_df,
        x="timepoint",
        y="micro",
        hue="response",
        palette=palette,
        alpha=0.8,
        dodge=True,
        jitter=True,
        linewidth=1.2,
        edgecolor="black",
        ax=ax,
        legend=False,
    )
    ax.set_xticks([0, 1], ["Pre", "Post"])
    ax.set_ylabel("No. of Microbial Genera")
    ax.set_xlabel("")
    sns.despine(ax=ax)
    fig.tight_layout()
    _save_or_show(fig, output_file)
    return fig


def plot_cluster_umi_box(
    umi_df: pd.DataFrame,
    output_file: str | None = None,
    *,
    figsize: tuple[float, float] = (6, 4),
) -> plt.Figure:
    """Boxplot of log10 microbial UMIs per sample within each cluster."""
    fig, ax = plt.subplots(figsize=figsize)
    sns.boxplot(
        data=umi_df,
        x="cluster_name",
        y="umi",
        palette="Reds_r",
        fliersize=1,
        fill=True,
        linecolor="black",
        ax=ax,
    )
    ax.set_xticklabels(ax.get_xticklabels(), rotation=25, ha="right")
    ax.set_ylabel("No. of Microbial UMIs\nper Sample")
    ax.set_xlabel("Cluster Name")
    sns.despine(ax=ax)
    fig.tight_layout()
    _save_or_show(fig, output_file)
    return fig


def plot_cluster_umi_bar(
    cluster_counts: pd.Series,
    output_file: str | None = None,
    *,
    figsize: tuple[float, float] = (6, 4),
) -> plt.Figure:
    """Barplot of total unique microbial UMIs per cluster."""
    fig, ax = plt.subplots(figsize=figsize)
    sns.barplot(x=cluster_counts.index, y=cluster_counts.values, palette="Reds_r", ax=ax)
    ax.set_xticklabels(ax.get_xticklabels(), rotation=25, ha="right")
    ax.set_ylabel("No. of Microbial UMIs")
    ax.set_xlabel("")
    sns.despine(ax=ax)
    fig.tight_layout()
    _save_or_show(fig, output_file)
    return fig


def _pval_stars(pval: float) -> str:
    if pval < 0.001:
        return "***"
    if pval < 0.01:
        return "**"
    if pval < 0.05:
        return "*"
    return ""


def plot_lda_response(
    result: LdaResult,
    output_file: str | None = None,
    *,
    figsize: tuple[float, float] = (7, 6),
) -> plt.Figure:
    """Two-panel LDA figure: KDE projection and coefficient barplot."""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=figsize, gridspec_kw={"height_ratios": [1, 3]})
    fig.suptitle(result.group_name, fontsize=14)
    colors = [RESPONSE_PALETTE.get("non-response", "coral"), RESPONSE_PALETTE.get("response", "skyblue")]
    for i, group in enumerate(result.lda_df["response"].unique()):
        subset = result.lda_df.loc[result.lda_df["response"] == group, "LDA1"]
        sns.kdeplot(subset, fill=True, alpha=0.5, label=group, color=colors[i], linewidth=2, ax=ax1)
        spatial_scatter(
            ax1,
            subset,
            np.zeros_like(subset) + 1,
            color=colors[i],
            size=30,
            edgecolor="black",
            linewidth=0.5,
        )
    if result.lda_projection_pvalue is not None:
        ax1.text(
            0.05,
            0.95,
            f"p={result.lda_projection_pvalue:.2e}",
            transform=ax1.transAxes,
            fontsize=9,
            verticalalignment="top",
        )
    ax1.set_xlabel("LDA Component 1")
    ax1.set_ylabel("Density")
    ax1.legend(title="Response", frameon=False, loc="upper left", bbox_to_anchor=(1, 1))
    sns.despine(ax=ax1)

    sig_df = result.sig_coef_df.copy()
    if sig_df.empty:
        ax2.set_visible(False)
    else:
        taxa_order = sig_df.sort_values("coef", ascending=True)["taxon"].tolist()
        sns.barplot(
            y="taxon",
            x="coef",
            hue=sig_df["coef"] > 0,
            palette={True: "skyblue", False: "coral"},
            orient="h",
            legend=False,
            ax=ax2,
            data=sig_df,
            order=taxa_order,
        )
        ax2.set_yticks(np.arange(len(taxa_order)))
        ax2.set_yticklabels(taxa_order, rotation=0, fontsize=9)
        ax2.set_xlabel("LDA Coefficient")
        ax2.set_ylabel("")
        ax2.axvline(0, color="black", linewidth=0.5, linestyle="--")
        ax2.set_xscale("symlog")
        for i, taxon in enumerate(taxa_order):
            row = sig_df.loc[sig_df["taxon"] == taxon].iloc[0]
            label = _pval_stars(row["pval"])
            if label:
                coef = row["coef"]
                ax2.text(
                    coef + np.sign(coef) * 0.01,
                    i,
                    label,
                    va="center",
                    ha="left" if coef > 0 else "right",
                    fontsize=10,
                )
        sns.despine(ax=ax2)
    fig.tight_layout()
    _save_or_show(fig, output_file)
    return fig


def plot_pca_ellipse(
    plot_df: pd.DataFrame,
    output_file: str | None = None,
    *,
    figsize: tuple[float, float] = (6, 3),
) -> plt.Figure:
    """PCA scatter with 95% confidence ellipses per response/time category."""
    fig, ax = plt.subplots(figsize=figsize)
    for cat, color in CATEGORY_PALETTE.items():
        sub = plot_df[plot_df["category"] == cat]
        if sub.empty:
            continue
        spatial_scatter(
            ax,
            sub["PC1"],
            sub["PC2"],
            color=color,
            size=80,
            edgecolor="k",
            linewidth=0.5,
        )
        ax.scatter([], [], label=cat, color=color, s=80)
        if len(sub) >= 3:
            cov = np.cov(sub[["PC1", "PC2"]].values.T)
            mean = sub[["PC1", "PC2"]].mean().values
            vals, vecs = np.linalg.eigh(cov)
            order = vals.argsort()[::-1]
            vals, vecs = vals[order], vecs[:, order]
            theta = np.degrees(np.arctan2(*vecs[:, 0][::-1]))
            width, height = 2 * 2 * np.sqrt(vals)
            ax.add_patch(
                Ellipse(
                    xy=mean,
                    width=width,
                    height=height,
                    angle=theta,
                    edgecolor=color,
                    fc=color,
                    lw=2,
                    ls="--",
                    alpha=0.2,
                    fill=True,
                )
            )
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.legend(title="", loc="upper left", frameon=False, bbox_to_anchor=(1, 1))
    sns.despine(ax=ax)
    fig.tight_layout()
    _save_or_show(fig, output_file)
    return fig


def plot_niche_coef_heatmap(
    proportion_df: pd.DataFrame,
    sample_meta: pd.DataFrame,
    *,
    timepoint: str,
    output_file: str | None = None,
    figsize: tuple[float, float] = (12, 4),
    vmax: float = 0.18,
) -> plt.Figure:
    """Heatmap of mean niche abundance for Positive/Negative LDA taxa."""
    response_ids = sample_meta[sample_meta["Group"] == "response"].index
    nonresponse_ids = sample_meta[sample_meta["Group"] == "non-response"].index
    response_rows = [idx for idx in proportion_df.index if idx in response_ids and idx.split("_")[1] == timepoint]
    nonresponse_rows = [
        idx for idx in proportion_df.index if idx in nonresponse_ids and idx.split("_")[1] == timepoint
    ]
    fig, axes = plt.subplots(2, 1, figsize=figsize, sharex=True)
    for i, coef_sign in enumerate(["Negative", "Positive"]):
        ax = axes[i]
        response_plot = proportion_df.loc[response_rows].xs(coef_sign, axis=1, level=1).mean(axis=0)
        nonresponse_plot = proportion_df.loc[nonresponse_rows].xs(coef_sign, axis=1, level=1).mean(axis=0)
        heatmap_data = np.vstack([response_plot.values, nonresponse_plot.values])
        sns.heatmap(
            heatmap_data,
            xticklabels=response_plot.index,
            yticklabels=["Response", "Non-response"],
            edgecolor="black",
            linewidth=1,
            cmap="Reds",
            annot=False,
            vmax=vmax,
            vmin=0,
            square=True,
            cbar_kws={"label": "Relative Abundance"},
            ax=ax,
        )
        if i == len(["Negative", "Positive"]) - 1:
            ax.set_xticklabels(response_plot.index, rotation=45, ha="right", fontsize=10)
        else:
            ax.set_xticklabels([])
        ax.set_title("Negative taxa" if coef_sign == "Negative" else "Positive taxa")
        ax.set_xlabel("Cluster")
        ax.set_ylabel("")
    fig.tight_layout()
    sns.despine(bottom=True, left=True)
    _save_or_show(fig, output_file)
    return fig


def plot_taxa_sign_bar(
    result: TaxaSignBarResult,
    output_file: str | None = None,
    *,
    figsize: tuple[float, float] = (4, 3),
) -> plt.Figure:
    """Grouped barplot of +/- LDA taxa counts with SEM error bars."""
    group_order = ["Response", "Non-response"]
    taxa_sign_order = ["Negative", "Positive"]
    fig, ax = plt.subplots(figsize=figsize)
    bar_width = 0.35
    x = np.arange(len(group_order))
    for i, taxa_sign in enumerate(taxa_sign_order):
        means, sems = [], []
        for group in group_order:
            row = result.summary[(result.summary["Group"] == group) & (result.summary["TaxaSign"] == taxa_sign)]
            means.append(row["mean"].values[0] if not row.empty else 0)
            sems.append(row["sem"].values[0] if not row.empty else 0)
        ax.bar(
            x + (i - 0.5) * bar_width,
            means,
            yerr=sems,
            width=bar_width,
            label=taxa_sign,
            color=TAXA_SIGN_PALETTE[taxa_sign],
            capsize=2,
            edgecolor="white",
        )
        p_val = result.pvalues.get(taxa_sign)
        if p_val is not None:
            y_max = max(means[j] + sems[j] for j in range(len(group_order)))
            label = _pval_stars(p_val) or "n.s."
            if label != "n.s.":
                x_center = np.mean([x[0] + (i - 0.5) * bar_width, x[1] + (i - 0.5) * bar_width])
                ax.text(x_center, y_max * 1.05 if y_max > 0 else 1, f"{label}\n(p={p_val:.2g})", ha="center", va="bottom")
    ax.set_xticks(x)
    ax.set_xticklabels(group_order)
    ax.set_ylabel("Taxa abundance")
    ax.set_xlabel("")
    ax.legend(title="+/-", bbox_to_anchor=(1.05, 1), loc="upper left", frameon=False)
    sns.despine(ax=ax)
    fig.tight_layout()
    _save_or_show(fig, output_file)
    return fig


def plot_niche_volcano(
    result: VolcanoResult,
    output_file: str | None = None,
    *,
    figsize: tuple[float, float] = (7, 5),
) -> plt.Figure:
    """Volcano plot of niche enrichment for one coef-sign arm."""
    fig, ax = plt.subplots(figsize=figsize)
    spatial_scatter(ax, result.table["L2FC"], result.table["-log10(p)"], color="gray", size=80, edgecolor="black")
    for _, row in result.table.iterrows():
        ax.text(row["L2FC"], row["-log10(p)"], row["Cluster"], fontsize=9, ha="right", va="bottom", alpha=0.8)
    ax.axvline(0, color="grey", ls="--", lw=1)
    ax.set_xlabel("log2(Response / Non-response) in this niche")
    ax.set_ylabel("-log10(p-value)")
    ax.set_title(f"Volcano plot ({result.coef_sign} taxa, timepoint={result.timepoint})")
    sns.despine(ax=ax)
    fig.tight_layout()
    _save_or_show(fig, output_file)
    return fig


def plot_prepost_dot_grid(
    proportion_df: pd.DataFrame,
    sample_meta: pd.DataFrame,
    *,
    response_group: str,
    output_file: str | None = None,
    figsize: tuple[float, float] = (12, 3.5),
    size_scale: float = 3000,
) -> plt.Figure:
    """Dot-matrix of mean niche abundance before vs after for +/- LDA taxa."""
    before_ids = sample_meta[sample_meta["Timepoint"] == "Before"].index
    after_ids = sample_meta[sample_meta["Timepoint"] == "After"].index
    response_rows = [idx for idx in proportion_df.index if idx in before_ids and idx.split("_")[2] == response_group]
    nonresponse_rows = [idx for idx in proportion_df.index if idx in after_ids and idx.split("_")[2] == response_group]
    fig, axes = plt.subplots(1, 2, figsize=figsize, sharey=True)
    sc = None
    for i, coef_sign in enumerate(["Negative", "Positive"]):
        ax = axes[i]
        response_plot = proportion_df.loc[response_rows].xs(coef_sign, axis=1, level=1).mean(axis=0)
        nonresponse_plot = proportion_df.loc[nonresponse_rows].xs(coef_sign, axis=1, level=1).mean(axis=0)
        x_labels = response_plot.index
        y_labels = ["Before", "After"]
        x_grid, y_grid = np.meshgrid(np.arange(len(x_labels)), np.arange(len(y_labels)))
        colors = np.vstack([response_plot.values, nonresponse_plot.values])
        norm = plt.Normalize(colors.min(), colors.max())
        sc = spatial_scatter(
            ax,
            x_grid.flatten(),
            y_grid.flatten(),
            color=colors.flatten(),
            size=colors.flatten() * size_scale,
            cmap="Reds",
            norm=norm,
            edgecolor="k",
        )
        ax.set_xticks(np.arange(len(x_labels)))
        ax.set_xticklabels(x_labels, rotation=45, ha="right")
        ax.set_yticks(np.arange(len(y_labels)))
        ax.set_yticklabels(y_labels)
        ax.set_title(f"{coef_sign} taxa")
        for xline in range(len(x_labels)):
            ax.axvline(xline, color="black", linewidth=0.5, linestyle="--", zorder=0)
        for yline in range(len(y_labels)):
            ax.axhline(yline, color="black", linewidth=0.5, linestyle="--", zorder=0)
        if i == 1:
            for size in [0.05, 0.1, 0.2]:
                ax.scatter([], [], c="red", alpha=0.6, s=size * size_scale, label=f"{size:.2f}")
            ax.legend(title="Variation", bbox_to_anchor=(1.05, 1), loc="upper left", labelspacing=1.5, frameon=False)
        ax.set_xlim([-0.5, len(x_labels) - 0.5])
        ax.set_ylim([-0.5, len(y_labels) - 0.5])
        ax.invert_yaxis()
    axes[0].set_ylabel("Group")
    if sc is not None:
        cbar = fig.colorbar(sc, ax=axes, shrink=0.5, location="right", anchor=(3, 1))
        cbar.set_label("Relative Abundance")
    fig.tight_layout()
    sns.despine(bottom=True, left=True)
    _save_or_show(fig, output_file)
    return fig


def plot_fusobacterium_proportion_box(
    result: FusobacteriumResult,
    output_file: str | None = None,
    *,
    figsize: tuple[float, float] = (4, 4),
) -> plt.Figure:
    """Box/strip plot of Fusobacterium proportion by timepoint and response."""
    fig, ax = plt.subplots(figsize=figsize)
    palette = {"Response": "royalblue", "Non-response": "coral"}
    sns.boxplot(
        data=result.counts,
        x="Timepoint",
        y="Taxon_proportion",
        hue="Response",
        palette=palette,
        ax=ax,
    )
    sns.stripplot(
        data=result.counts,
        x="Timepoint",
        y="Taxon_proportion",
        hue="Response",
        dodge=True,
        color="black",
        alpha=0.5,
        marker="o",
        ax=ax,
        legend=False,
    )
    ax.set_ylabel("Fusobacterium Proportion")
    ax.set_xlabel("Timepoint")
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles[:2], labels[:2], title="Response", bbox_to_anchor=(1.05, 1), loc="upper left", frameon=False)
    ymax = result.counts["Taxon_proportion"].max()
    for i, timepoint in enumerate(["Before", "After"]):
        p_val = result.ttest_pvalues.get(timepoint)
        if p_val is None:
            continue
        label = _pval_stars(p_val) if p_val < 0.05 else f"p={p_val:.2f}"
        ax.text(i, ymax * 1.05 if ymax > 0 else 0.05, label, ha="center", va="bottom")
    sns.despine(ax=ax)
    fig.tight_layout()
    _save_or_show(fig, output_file)
    return fig


def plot_micro_cluster_clustermap(
    cnt_df: pd.DataFrame,
    output_file: str | None = None,
    *,
    figsize: tuple[float, float] = (10, 6),
    vmax: float = 1e4,
) -> plt.Figure:
    """Clustermap of taxa abundance across spatial clusters."""
    grid = sns.clustermap(
        cnt_df.T,
        cmap="bwr",
        alpha=0.7,
        vmin=0,
        vmax=vmax,
        cbar_pos=(0.02, 0.8, 0.03, 0.18),
        figsize=figsize,
    )
    grid.ax_heatmap.set_xticklabels(grid.ax_heatmap.get_xticklabels(), rotation=45, ha="right")
    fig = grid.fig
    _save_or_show(fig, output_file)
    return fig
