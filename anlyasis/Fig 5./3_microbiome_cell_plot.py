"""Plotting helpers for microbiome–cell niche Figure 5 panels."""

from __future__ import annotations

from importlib import import_module

from collections import OrderedDict
from typing import Any

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from adjustText import adjust_text
from matplotlib import colors

_mod_3_microbiome_cell = import_module("3_microbiome_cell")
NICHE_STACK_PALETTE = _mod_3_microbiome_cell.NICHE_STACK_PALETTE
NicheDistributionResult = _mod_3_microbiome_cell.NicheDistributionResult
ensure_dir = _mod_3_microbiome_cell.ensure_dir


RESPONSE_PALETTE = {
    "response": "coral",
    "non-response": "skyblue",
    "before": "skyblue",
    "after": "coral",
}

TUMOR_PALETTE = {"Tumor": "skyblue", "Non-Tumor": "coral"}


def setup_style() -> None:
    """Use TrueType fonts in PDF exports."""
    plt.rcParams["pdf.fonttype"] = 42


def save_figure(path: str | None, *, dpi: int = 300) -> None:
    """Save the current figure when a path is provided."""
    if path:
        setup_style()
        plt.savefig(path, dpi=dpi, bbox_inches="tight")


def spatial_scatter(
    obs_df: pd.DataFrame,
    *,
    hue_col: str,
    palette: dict[Any, str],
    x_col: str = "pxl_col_in_fullres",
    y_col: str = "pxl_row_in_fullres",
    point_size: float = 3.0,
    marker: str = "o",
    alpha: float = 1.0,
    edgecolor: str | None = "none",
    show_legend: bool = False,
    ax: plt.Axes | None = None,
    figsize: tuple[float, float] = (7, 7),
    title: str = "",
    invert_y: bool = True,
) -> plt.Axes:
    """Unified spatial scatter for all microbiome–cell panels."""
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
    if invert_y:
        ax.invert_yaxis()
    ax.set_title(title)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel("")
    ax.set_ylabel("")
    if created:
        plt.tight_layout()
    return ax


def plot_anova_total_microbiome(
    plot_df: pd.DataFrame,
    *,
    p_timepoint: float | None,
    p_response: float | None,
    p_interaction: float | None,
    output_path: str | None = None,
    figsize: tuple[float, float] = (4, 4),
) -> plt.Axes:
    """Bar plot of total microbiome counts with two-way ANOVA annotation."""
    _, ax = plt.subplots(figsize=figsize)
    sns.barplot(
        x="timepoint",
        y="total_count",
        data=plot_df,
        hue="response",
        dodge=True,
        palette=["skyblue", "coral"],
        hue_order=["non-response", "response"],
        order=["before", "after"],
        ax=ax,
    )
    sns.stripplot(
        x="timepoint",
        y="total_count",
        data=plot_df,
        hue="response",
        color="k",
        jitter=0.2,
        dodge=True,
        legend=False,
        ax=ax,
    )
    ax.set_yscale("log")
    ymax = plot_df["total_count"].max()
    anno = (
        f"ANOVA p-values: timepoint={p_timepoint:.1e}\n"
        f"response={p_response:.1e}\n"
        f"interaction={p_interaction:.1e}"
    )
    ax.text(0.5, ymax * 1.05, anno, ha="center", va="bottom", fontsize=10)
    ax.set_ylabel("Total microbial count")
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1.05, 1), markerscale=2)
    sns.despine(ax=ax)
    plt.tight_layout()
    save_figure(output_path)
    return ax


def plot_tumor_region_boxplot(
    avail_tumor_sum_df: pd.DataFrame,
    *,
    t_stat: float,
    t_pval: float,
    output_path: str | None = None,
    figsize: tuple[float, float] = (3, 4),
) -> plt.Axes:
    """Boxplot of total microbiome in Tumor vs Non-Tumor."""
    _, ax = plt.subplots(figsize=figsize)
    sns.boxplot(
        data=avail_tumor_sum_df[["tumor_region", "sum"]],
        x="tumor_region",
        y="sum",
        showfliers=False,
        palette=["skyblue", "coral"],
        ax=ax,
    )
    y_max = avail_tumor_sum_df["sum"].max()
    y_min = avail_tumor_sum_df["sum"].min()
    y, h = y_max + (y_max - y_min) * 0.05, (y_max - y_min) * 0.03
    if t_pval < 0.05:
        ax.plot([0, 0, 1, 1], [y, y + h, y + h, y], lw=1.5, c="k")
        ax.text(0.5, y + h * 1.2, "*", ha="center", va="bottom", color="k", fontsize=18)
    sns.despine(ax=ax)
    plt.tight_layout()
    save_figure(output_path)
    return ax


def plot_genus_bubble(
    chi2_df: pd.DataFrame,
    *,
    region1: str,
    region2: str,
    top_n: int = 30,
    output_path: str | None = None,
    figsize: tuple[float, float] = (5, 7),
) -> plt.Axes:
    """Bubble plot of genus L2FC and significance across tumor regions."""
    plot_df = chi2_df.copy()
    plot_df["-log10_p"] = -np.log10(plot_df["p_value"] + 1e-300)
    plot_data = (
        plot_df[plot_df["l2fc"].apply(np.isfinite) & plot_df["-log10_p"].apply(np.isfinite)]
        .sort_values("l2fc", key=np.abs, ascending=False)
        .head(top_n)
        .sort_values("l2fc")
    )
    _, ax = plt.subplots(figsize=figsize)
    cvals = plot_data["-log10_p"]
    log_norm = colors.LogNorm(vmin=cvals.replace(0, np.nan).min(), vmax=cvals.max())
    abs_l2fc = plot_data["l2fc"].abs()
    if abs_l2fc.max() != abs_l2fc.min():
        sizes = 50 + 350 * (abs_l2fc - abs_l2fc.min()) / (abs_l2fc.max() - abs_l2fc.min())
    else:
        sizes = np.full(len(plot_data), 225.0)
    y_pos = np.arange(len(plot_data))
    sc = ax.scatter(
        plot_data["l2fc"],
        y_pos,
        c=plot_data["-log10_p"],
        s=sizes,
        cmap="magma",
        norm=log_norm,
        alpha=1,
        edgecolors="k",
    )
    ax.set_yticks(y_pos)
    ax.set_yticklabels(plot_data["genus"])
    ax.set_xlabel(f"Log2 Fold Change ({region2} vs {region1})")
    ax.set_ylabel("Genus")
    plt.colorbar(sc, pad=0.01, shrink=0.5, label="-log10(p-value)")
    sns.despine(ax=ax)
    plt.tight_layout()
    save_figure(output_path)
    return ax


def plot_lda_effect_bar(
    effect_df: pd.DataFrame,
    *,
    output_path: str | None = None,
    figsize: tuple[float, float] = (6, 4),
) -> plt.Axes:
    """Horizontal bar plot of signed log10-scaled LDA effect sizes."""
    effs = effect_df[["genus", "lda_effect_size"]].copy()

    def _scale_and_log(x: float) -> float:
        if np.isnan(x):
            return np.nan
        sign = np.sign(x)
        abs_x = np.clip(np.abs(x), 1e-10, None)
        min_abs = effs["lda_effect_size"].abs().replace(0, np.nan).min()
        max_abs = effs["lda_effect_size"].abs().max()
        if max_abs > min_abs and not np.isnan(min_abs):
            scaled = (abs_x - min_abs) / (max_abs - min_abs) * (1e6 - 1) + 1
        else:
            scaled = 1.0
        return float(sign * np.log10(scaled))

    effs["lda_log_scaled"] = effs["lda_effect_size"].apply(_scale_and_log)
    effs_sorted = effs.sort_values("lda_effect_size", ascending=False)
    bar_colors = effs_sorted["lda_effect_size"].apply(lambda x: "dodgerblue" if x >= 0 else "tomato")
    _, ax = plt.subplots(figsize=figsize)
    ax.barh(effs_sorted["genus"], effs_sorted["lda_log_scaled"], color=bar_colors)
    ax.set_xlabel("Signed log10(scaled LDA effect size)")
    ax.invert_yaxis()
    sns.despine(ax=ax)
    plt.tight_layout()
    save_figure(output_path)
    return ax


def plot_cluster_dotplot(
    stats_df: pd.DataFrame,
    *,
    sample_order: list[str],
    cluster_order: list[str],
    output_path: str | None = None,
    figsize: tuple[float, float] = (7, 7),
) -> plt.Axes:
    """Dot plot of mean total microbial counts per sample and cluster."""
    plot_df = stats_df.copy()
    plot_df["sample_id"] = pd.Categorical(plot_df["sample_id"], categories=sample_order, ordered=True)
    plot_df["cluster_name"] = pd.Categorical(plot_df["cluster_name"], categories=cluster_order, ordered=True)
    plot_df = plot_df.sort_values(["sample_id", "cluster_name"])
    _, ax = plt.subplots(figsize=figsize)
    sc = ax.scatter(
        x=plot_df["cluster_name"],
        y=plot_df["sample_id"],
        s=np.clip(100 - plot_df["std"].fillna(0.0) * 0.6, 10, 200),
        c=plot_df["mean"].fillna(0.0),
        cmap="magma",
        edgecolors="grey",
        vmax=20,
        alpha=0.8,
    )
    plt.colorbar(sc, shrink=0.5, label="Tot. microbial / cell")
    ax.set_xlabel("")
    ax.set_ylabel("Sample ID")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    save_figure(output_path)
    return ax


def plot_dual_genus_spatial(
    lach_df: pd.DataFrame,
    fuso_df: pd.DataFrame,
    *,
    sample_id: str,
    output_path: str | None = None,
    figsize: tuple[float, float] = (8, 4),
) -> plt.Axes:
    """Two-panel spatial map of Lachnospiraceae and Fusobacterium for one sample."""
    fig, axes = plt.subplots(1, 2, figsize=figsize, sharex=True, sharey=True)
    for ax, df, title_suffix in zip(
        axes,
        [lach_df, fuso_df],
        ["before" if "before" in sample_id else "after", sample_id],
    ):
        spatial_scatter(
            df,
            hue_col="genus",
            palette={df["genus"].iloc[0]: "b" if "Lach" in df["genus"].iloc[0] else "r"},
            ax=ax,
            title=title_suffix,
            show_legend=False,
        )
    plt.tight_layout()
    save_figure(output_path)
    return axes[0]


def plot_lda_response_panel(
    proj_df: pd.DataFrame,
    coef: np.ndarray,
    var_names: list[str],
    *,
    t_stat: float,
    t_pval: float,
    top_n: int = 20,
    output_path: str | None = None,
    figsize: tuple[float, float] = (7, 6),
) -> plt.Axes:
    """KDE of LDA projections and top microbe coefficients."""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=figsize, gridspec_kw={"height_ratios": [1, 3]})
    fig.suptitle("Microbiome LDA (before timepoint)", fontsize=14)
    palette = ["skyblue", "coral"]
    for i, group in enumerate(proj_df["response"].unique()):
        subset = proj_df.loc[proj_df["response"] == group, "LDA1"]
        sns.kdeplot(subset, fill=True, alpha=0.5, label=group, color=palette[i], linewidth=2, ax=ax1)
    ax1.set_xlim(-3, 3)
    ax1.text(
        0.05,
        0.95,
        f"t={t_stat:.2f}, p={t_pval:.2e}",
        transform=ax1.transAxes,
        fontsize=9,
        verticalalignment="top",
    )
    ax1.set_xlabel("LDA Component 1")
    ax1.set_ylabel("Density")
    ax1.legend(title="Response", frameon=False, loc="upper left", bbox_to_anchor=(1, 1))
    sns.despine(ax=ax1)

    sorted_idx = np.argsort(np.abs(coef))[::-1][:top_n]
    bar_df = pd.DataFrame(
        {"taxon": [var_names[i] for i in sorted_idx], "coef": coef[sorted_idx]}
    )
    bar_df["direction"] = bar_df["coef"] > 0
    order = bar_df.sort_values("coef", ascending=True)["taxon"].tolist()
    sns.barplot(
        data=bar_df,
        x="coef",
        y="taxon",
        hue="direction",
        dodge=False,
        palette={True: "skyblue", False: "coral"},
        orient="h",
        ax=ax2,
        order=order,
    )
    ax2.axvline(0, color="black", linewidth=0.75, linestyle="--")
    ax2.set_xlabel("LDA Coefficient")
    ax2.set_ylabel("Microbe")
    ax2.legend([], [], frameon=False)
    sns.despine(ax=ax2)
    plt.tight_layout()
    save_figure(output_path)
    return ax1


def plot_volcano(
    genes: np.ndarray,
    logfoldchanges: np.ndarray,
    pvals_adj: np.ndarray,
    *,
    top_n_each: int = 10,
    invert_x: bool = True,
    highlight_gene: str | None = None,
    output_path: str | None = None,
    figsize: tuple[float, float] = (6, 4),
) -> plt.Axes:
    """Volcano plot from rank_genes_groups arrays."""
    x = -logfoldchanges if invert_x else logfoldchanges
    y = -np.log10(np.clip(pvals_adj, 1e-300, 1))
    _, ax = plt.subplots(figsize=figsize)
    ax.scatter(x, y, alpha=0.5, color="gray", s=3, edgecolor="none")
    up_idx = np.where(logfoldchanges > 0)[0]
    down_idx = np.where(logfoldchanges < 0)[0]
    top_up = up_idx[np.argsort(pvals_adj[up_idx])[:top_n_each]] if len(up_idx) else []
    top_down = down_idx[np.argsort(pvals_adj[down_idx])[:top_n_each]] if len(down_idx) else []
    ax.scatter(x[top_up], y[top_up], color="tomato", label="Up in positive", s=20, edgecolor="none")
    ax.scatter(x[top_down], y[top_down], color="skyblue", label="Up in negative", s=20, edgecolor="none")
    texts: list[Any] = []
    for idx in np.concatenate([top_up, top_down]):
        texts.append(ax.text(x[idx], y[idx], genes[idx], fontsize=9, alpha=0.7, fontweight="bold"))
    if highlight_gene and highlight_gene in genes:
        idx = np.where(genes == highlight_gene)[0]
        for i in idx:
            ax.scatter(x[i], y[i], color="lime", s=70, edgecolor="black", zorder=10)
            texts.append(
                ax.text(x[i], y[i], highlight_gene, fontsize=12, color="green", fontweight="heavy", zorder=15)
            )
    adjust_text(texts, arrowprops={"arrowstyle": "-", "color": "gray", "alpha": 0.5}, expand_points=(1.5, 1.5))
    ax.set_xlabel("Log2 fold change")
    ax.set_ylabel("-log10(adjusted p-value)")
    handles, labels = ax.get_legend_handles_labels()
    by_label = OrderedDict(zip(labels, handles))
    ax.legend(by_label.values(), by_label.keys(), frameon=False, loc="upper right", bbox_to_anchor=(1.5, 0.8))
    sns.despine(ax=ax)
    plt.tight_layout()
    save_figure(output_path)
    return ax


def _pval_to_stars(p: float) -> str:
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return ""


def plot_niche_de_heatmap(
    df_dict: pd.DataFrame,
    *,
    title: str,
    min_sig_cols: int = 2,
    output_path: str | None = None,
) -> plt.Axes:
    """Heatmap of niche-resolved microbiome DE with significance stars."""
    plot_df = df_dict.dropna(subset=["pvals_adj", "logfoldchanges"]).copy()
    row_labels = list(plot_df["niche"].unique())
    col_labels = list(plot_df["names"].unique())
    heatmap_data = plot_df.pivot(index="niche", columns="names", values="logfoldchanges").loc[row_labels, col_labels]
    pval_data = plot_df.pivot(index="niche", columns="names", values="pvals_adj").loc[row_labels, col_labels]
    sig_counts = (pval_data < 0.05).sum(axis=0)
    keep_cols = sig_counts[sig_counts >= min_sig_cols].index.tolist()
    heatmap_data = heatmap_data.loc[:, keep_cols]
    pval_data = pval_data.loc[:, keep_cols]
    annotations = pval_data.applymap(_pval_to_stars)
    not_significant = (pval_data >= 0.05) & ((heatmap_data > 10) | (heatmap_data < -10))
    cmap = plt.get_cmap("RdBu_r", 256)
    gray_color = np.array([192 / 255, 192 / 255, 192 / 255, 1.0])
    rgba_img = cmap((heatmap_data - (-10)) / 20)
    for i, row in enumerate(row_labels):
        for j, col in enumerate(keep_cols):
            if not_significant.loc[row, col]:
                rgba_img[i, j, :] = gray_color
    fig, ax = plt.subplots(figsize=(len(keep_cols) * 0.5 + 2, len(row_labels) * 0.7 + 2))
    ax.imshow(rgba_img, aspect="auto", interpolation="nearest")
    for i, row in enumerate(row_labels):
        for j, col in enumerate(keep_cols):
            ax.text(j, i, annotations.loc[row, col], ha="center", va="center", fontsize=14, fontweight="bold")
    ax.set_xticks(np.arange(len(keep_cols)))
    ax.set_yticks(np.arange(len(row_labels)))
    ax.set_xticklabels(keep_cols, rotation=45, ha="right", fontsize=14)
    ax.set_yticklabels(row_labels, fontsize=14)
    ax.set_title(title, fontsize=13)
    norm = mpl.colors.Normalize(vmin=-10, vmax=10)
    plt.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax, fraction=0.03, pad=0.05, label="L2FC")
    plt.tight_layout()
    save_figure(output_path)
    return ax


def plot_niche_distribution_heatmap(
    result: NicheDistributionResult,
    *,
    title: str,
    cmap: str = "RdBu_r",
    vmax: float = 0.2,
    output_path: str | None = None,
    figsize: tuple[float, float] = (10, 7),
) -> plt.Axes:
    """Heatmap of normalized niche counts between two groups."""
    _, ax = plt.subplots(figsize=figsize)
    sns.heatmap(
        data=result.matrix,
        annot=True,
        fmt=".2f",
        cmap=cmap,
        edgecolor="r",
        linewidths=5,
        square=True,
        vmax=vmax,
        cbar_kws={"label": "Sum of counts", "shrink": 0.25},
        ax=ax,
    )
    ax.set_xlabel("Cell Niche")
    ax.set_xticklabels(ax.get_xticklabels(), rotation=15, ha="right")
    ax.set_title(title)
    plt.tight_layout()
    save_figure(output_path)
    return ax


def plot_niche_fold_change_bubble(
    enrichment_df: pd.DataFrame,
    *,
    microbiome: str,
    ref_line: float = 1.0,
    output_path: str | None = None,
    figsize: tuple[float, float] = (6, 5),
) -> plt.Axes:
    """Horizontal bubble plot of microbe enrichment across niches."""
    ordered = enrichment_df.sort_values("fc", ascending=False)
    yvals = np.arange(len(ordered))
    _, ax = plt.subplots(figsize=figsize)
    sc = ax.scatter(
        ordered["fc"].values,
        yvals,
        c=ordered["pval"].values,
        cmap="RdBu_r",
        s=[min(400, max(50, x * 3)) for x in ordered["pval"].values],
        alpha=0.85,
        edgecolor="k",
    )
    ax.set_yticks(yvals)
    ax.set_yticklabels(ordered.index)
    expand = ordered["fc"].max() - ordered["fc"].min()
    ax.set_xlim(ordered["fc"].min() - expand * 0.1, ordered["fc"].max() + expand * 0.1)
    plt.colorbar(sc, ax=ax, orientation="vertical", pad=0.01, shrink=0.5, label=r"log$_{10}$(p-value)")
    ax.axvline(ref_line, color="black", linestyle="--", lw=1)
    ax.set_xlabel("Fold Change")
    ax.set_ylabel("Cell Niche")
    ax.set_title(microbiome)
    sns.despine(ax=ax)
    plt.tight_layout()
    save_figure(output_path)
    return ax


def plot_niche_fold_change_arrows(
    before_df: pd.DataFrame,
    after_df: pd.DataFrame,
    *,
    microbiome: str,
    title_suffix: str,
    output_path: str | None = None,
    figsize: tuple[float, float] = (7, 5),
) -> plt.Axes:
    """Before/after niche fold-change scatter with connecting arrows."""
    niche_union = sorted(set(before_df.index) | set(after_df.index))
    before_m = before_df.reindex(niche_union).fillna(0)
    after_m = after_df.reindex(niche_union).fillna(0)
    sort_fc = (before_m["fc"] + after_m["fc"]).abs()
    ordered = np.array(niche_union)[np.argsort(-sort_fc)]
    yvals = np.arange(len(ordered))
    l2fc_before = before_m.loc[ordered, "fc"].values
    l2fc_after = after_m.loc[ordered, "fc"].values
    pval_before = before_m.loc[ordered, "pval"].values
    pval_after = after_m.loc[ordered, "pval"].values
    _, ax = plt.subplots(figsize=figsize)
    for i, y in enumerate(yvals):
        ax.annotate(
            "",
            xy=(l2fc_after[i], y),
            xytext=(l2fc_before[i], y),
            arrowprops={"arrowstyle": "->", "lw": 2, "color": "black", "alpha": 1},
        )
    sc_after = ax.scatter(l2fc_after, yvals, c=pval_after, cmap="RdBu_r", s=400, alpha=0.95, edgecolor="k")
    ax.scatter(
        l2fc_before,
        yvals,
        c=pval_before,
        cmap="RdBu_r",
        marker="s",
        s=400,
        alpha=0.85,
        edgecolor="k",
    )
    ax.set_yticks(yvals)
    ax.set_yticklabels(ordered)
    all_l2fc = np.concatenate([l2fc_before, l2fc_after])
    expand = all_l2fc.max() - all_l2fc.min()
    ax.set_xlim(all_l2fc.min() - expand * 0.1, all_l2fc.max() + expand * 0.1)
    plt.colorbar(sc_after, ax=ax, orientation="vertical", pad=0.01, shrink=0.5, label=r"log$_{10}$(p-value)")
    ax.axvline(1, color="black", linestyle="--", lw=1)
    ax.set_xlabel("Fold Change")
    ax.set_ylabel("Cell Niche")
    ax.set_title(f"{microbiome} ({title_suffix})")
    sns.despine(ax=ax)
    plt.tight_layout()
    save_figure(output_path)
    return ax


def plot_niche_stacked_bar(
    before_df: pd.DataFrame,
    after_df: pd.DataFrame,
    *,
    palette: dict[str, str] | None = None,
    output_path: str | None = None,
    figsize: tuple[float, float] = (10, 7),
) -> plt.Axes:
    """Stacked bar with flow polygons comparing niche proportions."""
    palette = palette or NICHE_STACK_PALETTE
    niche_union = sorted(set(before_df.index) | set(after_df.index))
    before_m = before_df.reindex(niche_union).fillna(0)
    after_m = after_df.reindex(niche_union).fillna(0)
    fc_before = before_m["fc"].values
    fc_after = after_m["fc"].values
    labels = niche_union
    _, ax = plt.subplots(figsize=figsize)
    bottom_before = 0.0
    bottom_after = 0.0
    before_tops: list[float] = []
    before_bottoms: list[float] = []
    after_tops: list[float] = []
    after_bottoms: list[float] = []
    for cluster, fc_b, fc_a in zip(labels, fc_before, fc_after):
        color = palette.get(cluster, "gray")
        b_bottom = bottom_before
        b_top = bottom_before + fc_b
        ax.bar(0, fc_b, bottom=b_bottom, color=color, width=0.6, edgecolor="k", linewidth=1)
        before_bottoms.append(b_bottom)
        before_tops.append(b_top)
        bottom_before = b_top
        a_bottom = bottom_after
        a_top = bottom_after + fc_a
        ax.bar(1, fc_a, bottom=a_bottom, color=color, width=0.6, edgecolor="k", linewidth=1)
        after_bottoms.append(a_bottom)
        after_tops.append(a_top)
        bottom_after = a_top
    for idx, cluster in enumerate(labels):
        trapezoid_x = [0.3, 0.3, 0.7, 0.7]
        trapezoid_y = [
            before_bottoms[idx],
            before_tops[idx],
            after_tops[idx],
            after_bottoms[idx],
        ]
        ax.fill(trapezoid_x, trapezoid_y, color=palette.get(cluster, "gray"), alpha=0.3, zorder=1, linewidth=0)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Before", "After"], fontsize=13)
    ax.set_ylabel("Fold Change")
    ax.set_ylim(0, max(bottom_before, bottom_after) * 1.15)
    handles = [plt.Rectangle((0, 0), 1, 1, color=palette.get(c, "gray")) for c in labels]
    ax.legend(handles, labels, title="Cell Niche", bbox_to_anchor=(1.05, 1), loc="upper left", frameon=False)
    sns.despine(ax=ax)
    plt.tight_layout()
    save_figure(output_path)
    return ax


def plot_prepost_paired_boxplot(
    count_df: pd.DataFrame,
    *,
    output_path: str | None = None,
    figsize: tuple[float, float] = (4, 5),
) -> plt.Axes:
    """Paired lines and boxplot of pre/post microbe means by response."""
    _, ax = plt.subplots(figsize=figsize)
    for _, row in count_df.iterrows():
        ax.plot(
            ["response_before", "response_after"],
            [row["response_before"], row["response_after"]],
            marker="o",
            color="tomato",
            alpha=0.5,
            markersize=3,
            markerfacecolor="k",
        )
        ax.plot(
            ["non-response_before", "non-response_after"],
            [row["non-response_before"], row["non-response_after"]],
            marker="o",
            color="skyblue",
            alpha=0.5,
            markersize=3,
            markerfacecolor="k",
        )
    count_long = count_df.reset_index(names="Gene").melt(id_vars="Gene", var_name="Group", value_name="Mean_Expression")
    sns.boxplot(
        data=count_long,
        x="Group",
        y="Mean_Expression",
        palette={
            "response_before": "tomato",
            "response_after": "salmon",
            "non-response_before": "skyblue",
            "non-response_after": "dodgerblue",
        },
        ax=ax,
        boxprops={"alpha": 0.6},
        showfliers=False,
        width=0.4,
    )
    sns.stripplot(data=count_long, x="Group", y="Mean_Expression", color="k", size=4, alpha=0.6, ax=ax)
    group_to_x = {group: x for x, group in enumerate(count_long["Group"].unique())}
    for group in [g for g in count_long["Group"].unique() if g.endswith("before")]:
        subdf = count_long[count_long["Group"] == group].sort_values("Mean_Expression", ascending=False)
        for _, r in subdf.iterrows():
            x_jitter = np.random.uniform(-0.08, 0.08)
            ax.text(
                group_to_x[group] + x_jitter,
                r["Mean_Expression"],
                r["Gene"],
                fontsize=7,
                ha="left",
                va="bottom",
                rotation=20,
                color="black",
                alpha=0.85,
            )
    ax.set_xlabel("Group")
    ax.set_ylabel("Mean Micro. per cell")
    plt.xticks(rotation=15, ha="right")
    sns.despine(ax=ax)
    plt.tight_layout()
    save_figure(output_path)
    return ax


def plot_prepost_de_scatter(
    de_df: pd.DataFrame,
    *,
    l2fc_col: str = "logfoldchanges",
    top_n: int = 20,
    vmax: float = 4.0,
    output_path: str | None = None,
    figsize: tuple[float, float] = (4, 5),
) -> plt.Axes:
    """Ranked scatter of pre/post microbiome DE."""
    _, ax = plt.subplots(figsize=figsize)
    sc = ax.scatter(
        de_df["plot_rank"],
        de_df[l2fc_col],
        c=de_df[l2fc_col],
        cmap="bwr",
        edgecolor="none",
        s=5,
        vmax=vmax,
        vmin=-vmax,
        alpha=0.8,
    )
    ax.axhline(0, color="gray", lw=0.5, ls=":")
    top_genes = de_df.head(top_n)
    bottom_genes = de_df.tail(top_n)
    for _, row in pd.concat([top_genes, bottom_genes]).iterrows():
        ax.text(
            row["plot_rank"],
            row[l2fc_col],
            row["names"],
            fontsize=8,
            ha="left" if row["plot_rank"] < len(de_df) / 2 else "right",
            va="bottom" if row[l2fc_col] > 0 else "top",
        )
    plt.colorbar(sc, ax=ax, shrink=0.4)
    ax.set_xlabel("Rank")
    ax.set_ylabel("L2FC (Pre ~ Post)")
    sns.despine(ax=ax)
    plt.tight_layout()
    save_figure(output_path)
    return ax


def plot_malignant_lach_scatter(
    plot_df: pd.DataFrame,
    *,
    output_path: str | None = None,
    figsize: tuple[float, float] = (8, 6),
) -> plt.Axes:
    """Scatter of malignant niche count vs genus expression."""
    _, ax = plt.subplots(figsize=figsize)
    sns.scatterplot(
        data=plot_df,
        x="malignant_count",
        y="gene_expression_sum",
        hue="timepoint",
        ax=ax,
    )
    ax.set_xlabel("Count of 'Microbial Response Malignant' Cells per Sample")
    ax.set_ylabel("Total genus expression per sample")
    plt.tight_layout()
    save_figure(output_path)
    return ax
