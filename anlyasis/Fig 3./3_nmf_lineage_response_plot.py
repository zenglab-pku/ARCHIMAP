"""Plotting helpers for Fig3 NMF, BCR lineage, and TCR response analysis."""

from __future__ import annotations

from importlib import import_module

from pathlib import Path
from typing import Any, Mapping, Sequence

import matplotlib.gridspec as gridspec
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Patch
from PIL import Image
from scipy.stats import ttest_rel

_mod_3_nmf_lineage_response = import_module("3_nmf_lineage_response")
PROGRAM_NAMES = _mod_3_nmf_lineage_response.PROGRAM_NAMES


# ---------------------------------------------------------------------------
# Palettes
# ---------------------------------------------------------------------------

PROGRAM_PALETTE: dict[str, tuple[float, float, float, float]] = {
    "Program 1": plt.cm.RdYlBu_r(0),
    "Program 2": plt.cm.RdYlBu_r(60 / 256),
    "Program 3": plt.cm.RdYlBu_r(120 / 256),
    "Program 4": plt.cm.RdYlBu_r(180 / 256),
    "Program 5": plt.cm.RdYlBu_r(240 / 256),
}

EXPAND_PALETTE: dict[str, str] = {
    "Shared": "gray",
    "Pre": "orangered",
    "Post": "royalblue",
    "Pre-Only": "maroon",
    "Post-Only": "navy",
}

RESPONSE_KDE_CMAP = {"response": "Reds", "non-response": "Blues"}


def _save_or_show(fig: plt.Figure, output: str | Path | None, *, dpi: int = 300) -> None:
    if output:
        fig.savefig(output, dpi=dpi, bbox_inches="tight")
        plt.close(fig)
    else:
        plt.show()


def _despine(ax: plt.Axes) -> None:
    sns.despine(ax=ax)


# ---------------------------------------------------------------------------
# Unified spatial scatter (one per module)
# ---------------------------------------------------------------------------


def spatial_scatter(
    scatter_df: pd.DataFrame,
    *,
    image_path: str | Path | None = None,
    hue_palette: Mapping[str, str] | None = None,
    continuous: bool = False,
    cmap: str = "YlGnBu_r",
    vmax: float | None = None,
    title: str = "",
    figsize: tuple[float, float] = (6, 6),
    point_size: float = 2,
    alpha: float = 0.8,
    output: str | Path | None = None,
) -> plt.Figure:
    """Plot spatial points on tissue image or blank axes."""
    fig, ax = plt.subplots(figsize=figsize)
    if image_path is not None:
        ax.imshow(Image.open(image_path))

    if continuous:
        values = scatter_df["hue"].astype(float)
        vmax = vmax or float(np.quantile(values, 0.95))
        sc = ax.scatter(
            scatter_df["x"],
            scatter_df["y"],
            c=values,
            cmap=cmap,
            s=point_size,
            alpha=alpha,
            vmax=vmax,
            edgecolors="none",
        )
        fig.colorbar(sc, ax=ax, shrink=0.6)
    else:
        sns.scatterplot(
            data=scatter_df,
            x="x",
            y="y",
            hue="hue",
            palette=hue_palette or EXPAND_PALETTE,
            s=point_size,
            edgecolor="none",
            linewidth=0,
            alpha=alpha,
            ax=ax,
        )
        ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", frameon=False, title="")

    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title, loc="left")
    _despine(ax)
    fig.tight_layout()
    _save_or_show(fig, output)
    return fig


# ---------------------------------------------------------------------------
# NMF plots (G)
# ---------------------------------------------------------------------------


def plot_program_gene_rank(
    gene_lists: Sequence[Sequence[str]],
    mean_h_values: Sequence[np.ndarray],
    *,
    output: str | Path | None = None,
) -> plt.Figure:
    """Scatter rank vs mean H loading for each program."""
    n_prog = len(gene_lists)
    fig, axes = plt.subplots(1, n_prog, figsize=(3 * n_prog, 6), sharey=False)
    axes = np.atleast_1d(axes)
    for ax, genes, mean_h, i in zip(axes, gene_lists, mean_h_values, range(n_prog)):
        if len(genes) == 0:
            ax.axis("off")
            continue
        x = np.arange(1, len(genes) + 1)
        norm_x = (x - x.min()) / (x.max() - x.min() + 1e-8)
        ax.scatter(x, mean_h, c=plt.cm.YlGnBu(norm_x), s=30, edgecolor="none")
        for j in range(min(40, len(genes))):
            ax.scatter(x[j], mean_h[j], c="slateblue", edgecolor="black", s=30)
            ax.text(x[j] + 10, mean_h[j], genes[j], fontsize=8, ha="right", va="bottom")
        ax.set_yscale("log")
        ax.invert_yaxis()
        ax.set_title(f"Program {i + 1}")
        ax.set_ylabel("Mean H value")
        _despine(ax)
    fig.tight_layout()
    _save_or_show(fig, output)
    return fig


def plot_program_cluster_boxplot(
    w_df: pd.DataFrame,
    *,
    output: str | Path | None = None,
) -> plt.Figure:
    """Boxplot of program scores across spatial clusters."""
    plot_df = w_df[PROGRAM_NAMES + ["cluster_name"]].melt(
        id_vars="cluster_name", var_name="Program", value_name="Score"
    )
    fig, ax = plt.subplots(figsize=(14, 6))
    sns.boxplot(
        data=plot_df,
        x="cluster_name",
        y="Score",
        hue="Program",
        palette=sns.color_palette("tab20b", 20)[::4],
        fill=False,
        flierprops={"marker": "o", "markersize": 3},
        ax=ax,
    )
    ax.set_xticklabels(ax.get_xticklabels(), rotation=15, ha="right")
    ax.set_xlabel("")
    ax.set_ylabel("Mean feature score")
    ax.legend(title="Program", bbox_to_anchor=(1.02, 1), loc="upper left", frameon=False)
    _despine(ax)
    fig.tight_layout()
    _save_or_show(fig, output)
    return fig


def plot_umap_colored(
    umap_coords: np.ndarray,
    values: np.ndarray,
    *,
    title: str = "",
    cmap: str = "YlGnBu_r",
    vmax: float | None = None,
    figsize: tuple[float, float] = (5, 4),
    output: str | Path | None = None,
) -> plt.Figure:
    """UMAP scatter colored by a continuous program score."""
    fig, ax = plt.subplots(figsize=figsize)
    vmax = vmax or float(np.quantile(values, 0.95))
    sc = ax.scatter(
        umap_coords[:, 0],
        umap_coords[:, 1],
        c=values,
        cmap=cmap,
        alpha=0.7,
        s=0.5,
        vmax=vmax,
        edgecolors="none",
    )
    fig.colorbar(sc, ax=ax, shrink=0.5)
    ax.set_xlabel("UMAP1")
    ax.set_ylabel("UMAP2")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title)
    _despine(ax, left=True, bottom=True)
    fig.tight_layout()
    _save_or_show(fig, output)
    return fig


def plot_umap_response_density(
    umap_coords: np.ndarray,
    response_indices: dict[str, np.ndarray],
    *,
    title: str = "",
    output: str | Path | None = None,
) -> plt.Figure:
    """UMAP background with response/non-response KDE contours."""
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.scatter(
        umap_coords[:, 0],
        umap_coords[:, 1],
        color="silver",
        alpha=0.7,
        s=1,
        edgecolors="none",
    )
    for label, idx in response_indices.items():
        if len(idx) > 1:
            sns.kdeplot(
                x=umap_coords[idx, 0],
                y=umap_coords[idx, 1],
                cmap=RESPONSE_KDE_CMAP.get(label, "Greys"),
                fill=False,
                levels=10,
                thresh=0.05,
                linewidths=1,
                bw_adjust=0.5,
                ax=ax,
            )
    ax.set_xlabel("UMAP1")
    ax.set_ylabel("UMAP2")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title)
    _despine(ax, left=True, bottom=True)
    fig.tight_layout()
    _save_or_show(fig, output)
    return fig


def plot_umap_niche(
    umap_coords: np.ndarray,
    niches: pd.Series,
    *,
    output: str | Path | None = None,
) -> plt.Figure:
    """UMAP scatter colored by niche category."""
    cat = pd.Categorical(niches)
    fig, ax = plt.subplots(figsize=(9, 6))
    scatter = ax.scatter(
        umap_coords[:, 0],
        umap_coords[:, 1],
        c=cat.codes,
        cmap="tab20b",
        alpha=0.7,
        s=1,
        edgecolors="none",
    )
    handles, _ = scatter.legend_elements(prop="colors")
    ax.legend(handles, cat.categories, bbox_to_anchor=(1.02, 1), loc="upper left", frameon=False)
    ax.set_xlabel("UMAP1")
    ax.set_ylabel("UMAP2")
    ax.set_xticks([])
    ax.set_yticks([])
    _despine(ax, left=True, bottom=True)
    fig.tight_layout()
    _save_or_show(fig, output)
    return fig


def plot_flow_barplot(
    props: pd.DataFrame,
    *,
    palette: Mapping[str, Any],
    title: str,
    legend_title: str,
    output: str | Path | None = None,
) -> plt.Figure:
    """Stacked before/after barplot with trapezoid flow connectors."""
    fig, ax = plt.subplots(figsize=(5, 4))
    bottom_before = bottom_after = 0.0
    handles = []
    before_bottoms, before_tops, after_bottoms, after_tops = [], [], [], []

    for label in props.index:
        color = palette[label]
        b_h = props.loc[label, "before"]
        a_h = props.loc[label, "after"]
        h1 = ax.bar(0, b_h, bottom=bottom_before, color=color, width=0.4, edgecolor="k", linewidth=1)
        before_bottoms.append(bottom_before)
        before_tops.append(bottom_before + b_h)
        h2 = ax.bar(1, a_h, bottom=bottom_after, color=color, width=0.4, edgecolor="k", linewidth=1)
        after_bottoms.append(bottom_after)
        after_tops.append(bottom_after + a_h)
        handles.append(h1)
        bottom_before += b_h
        bottom_after += a_h

    for i, label in enumerate(props.index):
        color = palette[label]
        ax.fill(
            [0.2, 0.2, 0.8, 0.8],
            [before_bottoms[i], before_tops[i], after_tops[i], after_bottoms[i]],
            color=color,
            alpha=0.3,
            linewidth=0,
        )

    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Before", "After"])
    ax.set_ylabel("Proportion")
    ax.set_ylim(0, 1.05)
    ax.set_title(title)
    ax.legend([h[0] for h in handles], props.index, title=legend_title, bbox_to_anchor=(1.02, 1), frameon=False)
    _despine(ax)
    fig.tight_layout()
    _save_or_show(fig, output)
    return fig


def plot_program_niche_heatmap(
    table: pd.DataFrame,
    *,
    output: str | Path | None = None,
) -> plt.Figure:
    """Clustermap of program proportions across niches."""
    g = sns.clustermap(
        table.T,
        cmap="RdYlBu_r",
        annot=True,
        fmt=".2f",
        vmax=0.6,
        figsize=(7.5, 5),
        square=True,
    )
    g.ax_heatmap.set_ylabel("Program")
    g.ax_heatmap.set_xlabel("Niche")
    if output:
        g.savefig(output, dpi=300, bbox_inches="tight")
        plt.close(g.fig)
    return g.fig


def plot_nmf_corr_heatmap(
    corr_matrix: np.ndarray,
    cluster_order: Sequence[Sequence[int]],
    order: Sequence[int],
    *,
    output: str | Path | None = None,
) -> plt.Figure:
    """Heatmap of component correlations with program-group borders."""
    all_clusters = [c for group in cluster_order for c in group]
    others = [i for i in order if i not in set(all_clusters)]
    all_clusters = all_clusters + others

    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        corr_matrix[np.ix_(all_clusters, all_clusters)],
        cmap="bwr",
        vmax=0.12,
        vmin=-0.12,
        cbar_kws={"label": "Pearson R", "shrink": 0.5},
        xticklabels=False,
        yticklabels=False,
        ax=ax,
    )

    current = 0
    for group in cluster_order:
        size = len(group)
        if size:
            ax.add_patch(
                patches.Rectangle((current, current), size, size, fill=False, edgecolor="black", linewidth=1)
            )
            current += size
    if others:
        ax.add_patch(
            patches.Rectangle((current, current), len(others), len(others), fill=False, edgecolor="black", linewidth=1)
        )

    group_names = [f"Group {i + 1}" for i in range(len(cluster_order))]
    if others:
        group_names.append("unassigned")
    sizes = [len(g) for g in cluster_order] + ([len(others)] if others else [])
    ticks, labels = [], []
    pos = 0
    for size, name in zip(sizes, group_names):
        if size:
            ticks.append(pos + size / 2)
            labels.append(name)
            pos += size
    ax.set_xticks(ticks)
    ax.set_xticklabels(labels, rotation=90)
    ax.set_yticks(ticks)
    ax.set_yticklabels(labels)
    fig.tight_layout()
    _save_or_show(fig, output)
    return fig


# ---------------------------------------------------------------------------
# BCR lineage plots (H)
# ---------------------------------------------------------------------------


def _niche_x_positions(niches: Sequence[str], *, gap: float = 1.2) -> tuple[dict[tuple[str, str], float], list[float], list[str]]:
    x_positions: dict[tuple[str, str], float] = {}
    xtick_locs: list[float] = []
    xtick_labels: list[str] = []
    pos = 0.0
    for niche in niches:
        x_positions[(niche, "before")] = pos
        x_positions[(niche, "after")] = pos + 0.4
        xtick_locs.append(pos + 0.2)
        xtick_labels.append(niche)
        pos += gap
    return x_positions, xtick_locs, xtick_labels


def plot_lineage_niche_panel(
    panel_df: pd.DataFrame,
    niches: Sequence[str],
    *,
    response: str,
    colors: tuple[str, str] = ("lightskyblue", "royalblue"),
    ylim: tuple[float, float] = (-1, 22),
    output: str | Path | None = None,
) -> plt.Figure:
    """Boxplot panel of germline distance before vs after across niches."""
    x_positions, xtick_locs, xtick_labels = _niche_x_positions(niches)
    fig, ax = plt.subplots(figsize=(3.5, 4))

    for niche in niches:
        for t, color in zip(["before", "after"], colors):
            data = panel_df.loc[
                (panel_df["niche"] == niche) & (panel_df["timepoint"] == t),
                "mean_CDR1_CDR2_distance",
            ]
            xpos = x_positions[(niche, t)]
            if data.empty:
                continue
            parts = ax.boxplot(
                data,
                positions=[xpos],
                widths=0.35,
                patch_artist=True,
                showfliers=False,
            )
            for box in parts["boxes"]:
                box.set_facecolor(color)
                box.set_edgecolor("black")
                box.set_alpha(0.7)
            ax.scatter(np.full(len(data), xpos), data, color="black", s=3, zorder=3)

        sub = panel_df[panel_df["niche"] == niche]
        pivot = sub.pivot(index="cluster_name", columns="timepoint", values="mean_CDR1_CDR2_distance")
        for _, row in pivot.iterrows():
            before, after = row.get("before"), row.get("after")
            if pd.notnull(before) and pd.notnull(after):
                line_color = "tomato" if after > before else "skyblue"
                ax.plot(
                    [x_positions[(niche, "before")], x_positions[(niche, "after")]],
                    [before, after],
                    color=line_color,
                    alpha=0.4,
                    linewidth=1,
                    zorder=1,
                )
        if pivot.shape[0] > 1:
            ymax = sub["mean_CDR1_CDR2_distance"].max()
            t_stat, p_value = ttest_rel(pivot["before"], pivot["after"], nan_policy="omit")
            p_text = (
                rf"t-test $p < 10^{{{int(np.floor(np.log10(p_value)))}}}$"
                if p_value > 0
                else "t-test $p=0$"
            )
            ax.text(
                (x_positions[(niche, "before")] + x_positions[(niche, "after")]) / 2,
                ymax * 1.05,
                f"{niche}\n{p_text}",
                ha="center",
                va="bottom",
                fontsize=9,
            )

    ax.set_ylabel("Mean germline distance")
    ax.set_xticks(xtick_locs)
    ax.set_xticklabels(xtick_labels, rotation=15, ha="right")
    ax.set_xlabel("Niche")
    ax.set_ylim(*ylim)
    ax.set_title(f"{response.replace('-', ' ').title()} patients")
    _despine(ax)
    fig.tight_layout()
    _save_or_show(fig, output)
    return fig


# ---------------------------------------------------------------------------
# TCR response plots (M)
# ---------------------------------------------------------------------------


def plot_chi_heatmap(
    counts: np.ndarray,
    *,
    title: str,
    xticklabels: Sequence[str],
    yticklabels: Sequence[str],
    fmt: str = ".2f",
    figsize: tuple[float, float] = (2.5, 2.5),
    output: str | Path | None = None,
) -> plt.Figure:
    """Small heatmap of chi-square contingency proportions."""
    props = pd.DataFrame(counts).div(pd.DataFrame(counts).sum(axis=1), axis=0)
    fig, ax = plt.subplots(figsize=figsize)
    sns.heatmap(
        props,
        annot=True,
        fmt=fmt,
        square=True,
        cmap="Blues",
        vmax=1,
        cbar_kws={"shrink": 0.5},
        xticklabels=xticklabels,
        yticklabels=yticklabels,
        ax=ax,
    )
    ax.set_title(title, fontsize=8)
    fig.tight_layout()
    _save_or_show(fig, output)
    return fig


def plot_all_clusters_response_panel(
    summary_df: pd.DataFrame,
    *,
    prop_cols: Sequence[str],
    count_cols: Sequence[str],
    col_labels: Sequence[str],
    title: str,
    suptitle: str,
    highlight_niche: str = "Fibroblasts",
    output: str | Path | None = None,
) -> plt.Figure:
    """Heatmap plus chi-square significance panel across all niches."""
    prop_mat = summary_df[list(prop_cols)].values
    annot_mat = np.empty(prop_mat.shape, dtype=object)
    for i, row in summary_df.iterrows():
        for j, (prop_col, count_col) in enumerate(zip(prop_cols, count_cols)):
            annot_mat[i, j] = f"{row[prop_col]:.2f}\n(n={int(row[count_col])})"

    n_clusters = len(summary_df)
    fig_h = max(4.5, 0.55 * n_clusters + 1.8)
    fig = plt.figure(figsize=(11, fig_h), dpi=300, facecolor="#FAFAFA")
    gs = gridspec.GridSpec(1, 2, width_ratios=[3.2, 1.0], wspace=0.08, left=0.22, right=0.96, top=0.88, bottom=0.12)

    blue_cmap = LinearSegmentedColormap.from_list("shared_blue", ["#F7FBFF", "#6BAED6", "#08306B"])
    ax_hm = fig.add_subplot(gs[0, 0])
    sns.heatmap(
        prop_mat,
        ax=ax_hm,
        cmap=blue_cmap,
        vmin=0,
        vmax=1,
        annot=annot_mat,
        fmt="",
        linewidths=1.2,
        linecolor="white",
        cbar_kws={"label": "Proportion", "shrink": 0.75},
        xticklabels=col_labels,
        yticklabels=summary_df["niche"],
    )
    for i, niche in enumerate(summary_df["niche"]):
        if niche == highlight_niche:
            ax_hm.add_patch(plt.Rectangle((0, i), 4, 1, fill=False, edgecolor="#C0392B", linewidth=2.5, clip_on=False))
            ax_hm.get_yticklabels()[i].set_color("#C0392B")
            ax_hm.get_yticklabels()[i].set_fontweight("bold")
    ax_hm.set_title(title, fontsize=12, fontweight="bold")

    ax_sig = fig.add_subplot(gs[0, 1])
    y_pos = np.arange(n_clusters)
    bar_colors = ["#C0392B" if (pd.notna(p) and p < 0.05) else "#BDC3C7" for p in summary_df["p"]]
    ax_sig.barh(y_pos, summary_df["neglog10p"], color=bar_colors, height=0.72)
    ax_sig.axvline(-np.log10(0.05), color="#E67E22", linestyle="--", linewidth=1.2)
    ax_sig.set_yticks(y_pos)
    ax_sig.set_yticklabels([])
    ax_sig.invert_yaxis()
    ax_sig.set_xlabel(r"$-\log_{10}(p)$")
    ax_sig.set_title("Chi-square", fontweight="bold")
    ax_sig.spines["top"].set_visible(False)
    ax_sig.spines["right"].set_visible(False)

    for i, (_, row) in enumerate(summary_df.iterrows()):
        x = max(row["neglog10p"], 0.05) + 0.08
        label = row["stars"] if row["stars"] != "ns" else (f"p={row['p']:.2f}" if pd.notna(row["p"]) else "NA")
        ax_sig.text(
            x,
            i,
            label,
            va="center",
            ha="left",
            fontsize=8,
            fontweight="bold" if row["niche"] == highlight_niche else "normal",
            color="#C0392B" if row["niche"] == highlight_niche else "#2C3E50",
        )

    fig.suptitle(suptitle, fontsize=13, fontweight="bold", y=0.97)
    fig.legend(
        handles=[
            Patch(facecolor="#C0392B", label="p < 0.05"),
            Patch(facecolor="#BDC3C7", label="p ≥ 0.05"),
            Patch(facecolor="none", edgecolor="#C0392B", linewidth=2, label=f"{highlight_niche} (highlighted)"),
        ],
        loc="lower center",
        ncol=3,
        frameon=False,
        fontsize=8,
        bbox_to_anchor=(0.55, 0.01),
    )
    _save_or_show(fig, output)
    return fig
