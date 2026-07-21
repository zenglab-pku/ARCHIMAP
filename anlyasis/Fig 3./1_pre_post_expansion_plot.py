"""Plotting helpers for PD-1 pre/post clone expansion analysis."""

from __future__ import annotations

from importlib import import_module

from pathlib import Path
from typing import Any, Mapping, Sequence

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.colors import LogNorm, Normalize, to_hex
from matplotlib.lines import Line2D
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
from PIL import Image

_mod_1_pre_post_expansion = import_module("1_pre_post_expansion")
EXPAND_DETAILED_ORDER = _mod_1_pre_post_expansion.EXPAND_DETAILED_ORDER
EXPAND_ORDER = _mod_1_pre_post_expansion.EXPAND_ORDER
chi2_niche_lane_tests = _mod_1_pre_post_expansion.chi2_niche_lane_tests
significance_stars = _mod_1_pre_post_expansion.significance_stars


# ---------------------------------------------------------------------------
# Palettes
# ---------------------------------------------------------------------------

EXPAND_PALETTE: dict[str, str] = {
    "Post": "royalblue",
    "Pre": "orangered",
    "Shared": "dimgrey",
    "Post-Only": "navy",
    "Pre-Only": "maroon",
}

EXPAND_SCATTER_PALETTE: dict[str, str] = {
    "Pre": "red",
    "Post": "blue",
    "Shared": "gray",
}

NICHE_PALETTE: dict[str, str] = {
    "Fibroblasts": "khaki",
    "Smooth muscle": "sandybrown",
    "Bispecific": "mediumturquoise",
    "Tumor response": "deepskyblue",
    "Mucosal response": "palegreen",
    "Lymphoid structures": "slateblue",
    "Inflammation": "lightcoral",
    "Immigration": "gold",
}

RESPONSE_PALETTE: list[str] = ["coral", "lightskyblue"]


def _save_or_show(fig: plt.Figure, output: str | Path | None, *, dpi: int = 300) -> None:
    if output:
        fig.savefig(output, dpi=dpi, bbox_inches="tight")
        plt.close(fig)
    else:
        plt.show()


# ---------------------------------------------------------------------------
# Unified spatial scatter
# ---------------------------------------------------------------------------


def spatial_scatter(
    scatter_df: pd.DataFrame,
    *,
    image_path: str | Path | None = None,
    hue_palette: Mapping[str, str] | None = None,
    title: str = "",
    figsize: tuple[float, float] = (7, 7),
    point_size: float = 1,
    alpha: float = 0.8,
    draw_bounds: bool = True,
    output: str | Path | None = None,
) -> plt.Figure:
    """Plot T/BCR clones on tissue image or blank axes.

    Parameters
    ----------
    scatter_df
        DataFrame with columns ``x``, ``y``, and ``hue``.
    image_path
        Optional H&E image path. When omitted, only points are drawn.
    """
    hue_palette = hue_palette or EXPAND_PALETTE
    fig, ax = plt.subplots(1, 1, figsize=figsize)

    if image_path is not None:
        image = Image.open(image_path)
        ax.imshow(image)

    sns.scatterplot(
        data=scatter_df,
        x="x",
        y="y",
        hue="hue",
        palette=hue_palette,
        s=point_size,
        edgecolor="none",
        marker="o",
        linewidth=0.5,
        alpha=alpha,
        ax=ax,
    )
    ax.legend(
        bbox_to_anchor=(0.5, 1.1),
        loc="upper left",
        borderaxespad=0,
        frameon=False,
        title="",
        markerscale=3,
        ncol=2,
    )

    if draw_bounds and not scatter_df.empty:
        min_x, max_x = scatter_df["x"].min(), scatter_df["x"].max()
        min_y, max_y = scatter_df["y"].min(), scatter_df["y"].max()
        for x_vals, y_vals in [
            ([min_x, max_x], [min_y, min_y]),
            ([min_x, max_x], [max_y, max_y]),
            ([min_x, min_x], [min_y, max_y]),
            ([max_x, max_x], [min_y, max_y]),
        ]:
            ax.plot(x_vals, y_vals, "--", linewidth=2, color="black")
        ax.set_xlim(min_x - 100, max_x + 100)
        ax.set_ylim(min_y - 100, max_y + 100)

    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title, loc="left")
    sns.despine(ax=ax)
    fig.tight_layout()
    _save_or_show(fig, output)
    return fig


# ---------------------------------------------------------------------------
# Expansion plots
# ---------------------------------------------------------------------------


def plot_expansion_scatter(
    shared_df: pd.DataFrame,
    pre_only_df: pd.DataFrame,
    post_only_df: pd.DataFrame,
    *,
    sample_before: str,
    sample_after: str,
    title: str = "",
    marker: str = "o",
    size: float = 5,
    output: str | Path | None = None,
) -> plt.Figure:
    """Symlog pre/post UMI scatter for shared, pre-only, and post-only clones."""
    fig, ax = plt.subplots(figsize=(5, 4))
    if not shared_df.empty:
        sns.scatterplot(
            data=shared_df,
            x=sample_before,
            y=sample_after,
            hue="sig",
            palette=EXPAND_SCATTER_PALETTE,
            s=size,
            marker=marker,
            edgecolor="none",
            legend=False,
            ax=ax,
        )
    if not pre_only_df.empty:
        sns.scatterplot(
            data=pre_only_df,
            x="umi",
            y=2,
            color="maroon",
            s=size,
            marker=marker,
            alpha=0.5,
            edgecolor="none",
            ax=ax,
        )
    if not post_only_df.empty:
        sns.scatterplot(
            data=post_only_df,
            x=2,
            y="umi",
            color="navy",
            s=size,
            marker=marker,
            alpha=0.5,
            edgecolor="none",
            ax=ax,
        )

    legend = [
        Line2D([0], [0], marker=marker, color="gray", label="Persistent", markersize=8, linestyle="None"),
        Line2D([0], [0], marker=marker, color="red", label="Contracted", markersize=8, linestyle="None"),
        Line2D([0], [0], marker=marker, color="blue", label="Expanded", markersize=8, linestyle="None"),
        Line2D([0], [0], marker=marker, color="maroon", label="Depleted", markersize=8, linestyle="None", alpha=0.5),
        Line2D([0], [0], marker=marker, color="navy", label="Newly-emerged", markersize=8, linestyle="None", alpha=0.5),
    ]
    ax.legend(handles=legend, loc="upper left", bbox_to_anchor=(1, 1), frameon=False)
    ax.set_xlabel("pre-treatment\nUMI count")
    ax.set_ylabel("post-treatment\nUMI count")
    ax.set_title(title)
    ax.set_xscale("symlog")
    ax.set_yscale("symlog")
    sns.despine(ax=ax)
    _save_or_show(fig, output)
    return fig


def plot_expansion_fraction_barplot(
    fraction_df: pd.DataFrame,
    *,
    output: str | Path | None = None,
) -> plt.Figure:
    """Stacked barplot of clone expansion fractions by response."""
    ordered = [c for c in EXPAND_ORDER if c in fraction_df.columns]
    plot_df = fraction_df[ordered]
    colors = [EXPAND_PALETTE.get(c, "grey") for c in ordered]

    fig, ax = plt.subplots(figsize=(3, 4))
    plot_df.plot(
        kind="bar",
        stacked=True,
        ax=ax,
        color=colors,
        alpha=0.6,
        edgecolor="white",
        linewidth=2,
        width=0.8,
    )
    ax.set_xticklabels(["Non-responder", "Responder"], rotation=45, ha="right")
    ax.set_xlabel("")
    ax.set_ylabel("Fraction of clones")
    ax.legend(title="Expand", bbox_to_anchor=(1, 1), loc="upper left", frameon=False)
    sns.despine(ax=ax)
    fig.tight_layout()
    _save_or_show(fig, output)
    return fig


def plot_expansion_count_scatter(
    expand_df: pd.DataFrame,
    *,
    hue_col: str = "expand",
    clip_min: float = 2,
    figsize: tuple[float, float] = (6, 5),
    log_scale: bool = True,
    output: str | Path | None = None,
) -> plt.Figure:
    """Log-scaled before/after count scatter colored by expansion status."""
    fig, ax = plt.subplots(figsize=figsize)
    sns.scatterplot(
        data=expand_df,
        x=expand_df["before_count"].clip(clip_min, np.inf),
        y=expand_df["after_count"].clip(clip_min, np.inf),
        hue=expand_df[hue_col],
        palette=EXPAND_PALETTE,
        s=15,
        edgecolor="gray",
        linewidth=0.2,
        ax=ax,
    )
    ax.set_xlabel("Pre-treatment")
    ax.set_ylabel("Post-treatment")
    if log_scale:
        ax.set_xscale("log")
        ax.set_yscale("log")
    ax.legend(frameon=False, bbox_to_anchor=(1, 1), loc="upper left")
    sns.despine(ax=ax)
    _save_or_show(fig, output)
    return fig


def plot_expansion_response_scatter(
    expand_df: pd.DataFrame,
    *,
    clip_min: float = 2,
    output: str | Path | None = None,
) -> plt.Figure:
    """Response-colored scatter with shared clones in gray."""
    nonshared = expand_df[expand_df["expand"] != "Shared"].copy()
    shared = expand_df[expand_df["expand"] == "Shared"].copy()
    nonshared["response_group"] = nonshared["sample_id"].str.split("_").str[2]

    fig, ax = plt.subplots(figsize=(4, 3))
    sns.scatterplot(
        data=nonshared,
        x=nonshared["before_count"].clip(clip_min, np.inf),
        y=nonshared["after_count"].clip(clip_min, np.inf),
        hue="response_group",
        palette={"response": "coral", "non-response": "skyblue"},
        s=10,
        edgecolor="none",
        alpha=0.6,
        ax=ax,
    )
    if not shared.empty:
        sns.scatterplot(
            x=shared["before_count"].clip(clip_min, np.inf),
            y=shared["after_count"].clip(clip_min, np.inf),
            color="gray",
            s=10,
            edgecolor="none",
            alpha=0.6,
            ax=ax,
        )
    ax.set_xlabel("Pre-treatment")
    ax.set_ylabel("Post-treatment")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.legend(frameon=False, bbox_to_anchor=(1, 1), loc="upper left")
    sns.despine(ax=ax)
    _save_or_show(fig, output)
    return fig


def plot_expansion_heatmap(
    heatmap_df: pd.DataFrame,
    *,
    vmax: float = 1000,
    cbar_label: str = "Count",
    output: str | Path | None = None,
) -> plt.Figure:
    """Patient x expansion heatmap."""
    fig, ax = plt.subplots(
        figsize=(max(10, 1.5 * len(heatmap_df.columns)), max(4, 0.4 * len(heatmap_df)))
    )
    sns.heatmap(
        heatmap_df,
        annot=True,
        fmt=".0f",
        cmap="YlGnBu",
        linewidths=1,
        square=True,
        vmax=vmax,
        cbar_kws={"label": cbar_label, "shrink": 0.7, "location": "right"},
        ax=ax,
    )
    ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha="right")
    ax.set_yticklabels(ax.get_yticklabels(), rotation=0)
    fig.tight_layout()
    _save_or_show(fig, output)
    return fig


def plot_niche_colored_scatter(
    expand_df: pd.DataFrame,
    *,
    palette: Mapping[str, str] | None = None,
    clip_min: float = 2,
    output: str | Path | None = None,
) -> plt.Figure:
    """Before/after scatter colored by spatial niche."""
    palette = palette or NICHE_PALETTE
    fig, ax = plt.subplots(figsize=(4, 3))
    sns.scatterplot(
        data=expand_df,
        x=expand_df["before_count"].clip(clip_min, np.inf),
        y=expand_df["after_count"].clip(clip_min, np.inf),
        hue="niche",
        palette=palette,
        s=15,
        edgecolor="black",
        linewidth=0.2,
        ax=ax,
    )
    ax.set_xlabel("Pre-treatment")
    ax.set_ylabel("Post-treatment")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.legend(frameon=False, bbox_to_anchor=(1, 1), loc="upper left", markerscale=2)
    sns.despine(ax=ax)
    _save_or_show(fig, output)
    return fig


# ---------------------------------------------------------------------------
# Niche distribution plots
# ---------------------------------------------------------------------------


def plot_niche_distribution_heatmap(
    distribution: pd.DataFrame,
    *,
    normalize_display: bool = False,
    annotate_fmt: str = ".2f",
    show_chi2: bool = False,
    raw_distribution: pd.DataFrame | None = None,
    lane_pairs: Sequence[tuple[str, str]] | None = None,
    output: str | Path | None = None,
) -> plt.Figure:
    """Heatmap of niche fractions across expansion lanes."""
    fig, ax = plt.subplots(figsize=(6, 5))
    norm = LogNorm(vmin=max(1, distribution.values.min()), vmax=distribution.values.max()) if not normalize_display else None
    sns.heatmap(
        distribution,
        annot=True,
        square=True,
        fmt=annotate_fmt if normalize_display else "d",
        cmap="RdBu_r",
        norm=norm,
        cbar_kws={"shrink": 0.5},
        ax=ax,
    )
    labels = [
        "Pre-Only",
        "Pre/Shared/Post (before)",
        "Pre/Shared/Post (after)",
        "Post-Only",
    ]
    ax.set_yticklabels(labels[: len(distribution)], rotation=0)
    ax.set_ylabel("Expand")
    ax.set_xlabel("Niche")

    if show_chi2 and raw_distribution is not None and lane_pairs:
        tests = chi2_niche_lane_tests(raw_distribution, lane_pairs)
        y_positions = {0: 0.5, 1: 2.5}
        for _, row in tests.iterrows():
            pair_idx = 0 if row["lane1"] == "Pre-Only" else 1
            if row["stars"] != "ns":
                ax.text(
                    list(distribution.columns).index(row["niche"]) + 0.5,
                    y_positions[pair_idx],
                    row["stars"],
                    ha="center",
                    va="center",
                    fontsize=12,
                    fontweight="bold",
                )

    fig.tight_layout()
    _save_or_show(fig, output)
    return fig


def plot_niche_bubble_chart(
    distribution: pd.DataFrame,
    raw_distribution: pd.DataFrame,
    lane_pair: tuple[str, str],
    *,
    output: str | Path | None = None,
) -> plt.Figure:
    """Bubble plot with size encoding -log10 chi-square p-value."""
    lane1, lane2 = lane_pair
    lanes = [lane for lane in [lane1, lane2] if lane in distribution.index]
    niches = list(distribution.columns)
    tests = chi2_niche_lane_tests(raw_distribution, [lane_pair]).set_index("niche")
    bubble_sizes = []
    for niche in niches:
        p_value = tests.loc[niche, "p_value"] if niche in tests.index else 1.0
        bubble_sizes.append(max(0.5, min(-np.log10(p_value) if p_value > 0 else 0, 6)))

    fig, ax = plt.subplots(figsize=(len(niches) * 0.65 + 2, 3.5))
    vmax = distribution.values.max() if distribution.values.size else 1
    for j, niche in enumerate(niches):
        for i, label in enumerate(lanes):
            frac = distribution.loc[label, niche]
            size = 100 * bubble_sizes[j]
            if size < 1e-3:
                continue
            color_norm = frac / vmax if vmax > 0 else 0
            ax.scatter(j, i, s=size, color=plt.cm.RdBu_r(color_norm), edgecolor="k", lw=0.7, alpha=0.9)

    ax.set_xticks(np.arange(len(niches)))
    ax.set_xticklabels(niches, rotation=45, ha="right")
    ax.set_yticks(np.arange(len(lanes)))
    ax.set_yticklabels(lanes)
    ax.set_xlabel("Niche")
    ax.set_ylabel("Expand")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.invert_yaxis()

    sm = plt.cm.ScalarMappable(cmap="RdBu_r", norm=Normalize(distribution.values.min(), vmax))
    sm.set_array([])
    fig.colorbar(sm, ax=ax, label="Fraction", pad=0.01, aspect=35)
    fig.tight_layout()
    _save_or_show(fig, output)
    return fig


# ---------------------------------------------------------------------------
# Transition plots
# ---------------------------------------------------------------------------


def plot_transition_heatmap(
    transition_df: pd.DataFrame,
    *,
    vmax: float = 200,
    output: str | Path | None = None,
) -> plt.Figure:
    """Clustered heatmap of niche transitions."""
    counts = transition_df.groupby(["before", "after"]).size().reset_index(name="count")
    before_labels = sorted(counts["before"].unique())
    after_labels = sorted(counts["after"].unique())
    heatmap_data = counts.pivot(index="after", columns="before", values="count").fillna(0)
    heatmap_data = heatmap_data.reindex(index=after_labels, columns=before_labels, fill_value=0)

    g = sns.clustermap(
        heatmap_data,
        cmap="YlGnBu_r",
        vmax=vmax,
        linewidths=0.5,
        figsize=(5, 5),
        row_cluster=True,
        col_cluster=True,
        annot=True,
        fmt=".0f",
        annot_kws={"size": 8},
    )
    g.ax_heatmap.set_xlabel("")
    g.ax_heatmap.set_ylabel("")
    if output:
        g.savefig(output, dpi=300, bbox_inches="tight")
        plt.close(g.fig)
    else:
        plt.show()
    return g.fig


def plot_sankey_niche_transition(
    transition_df: pd.DataFrame,
    *,
    value_clip: float = 1200,
    output_html: str | Path | None = None,
) -> Any:
    """Interactive Sankey diagram (Plotly) for niche transitions."""
    import plotly.graph_objects as go

    counts = transition_df.groupby(["before", "after"]).size().reset_index(name="count").dropna()
    labels = pd.unique(counts[["before", "after"]].values.ravel())
    label_to_index = {label: idx for idx, label in enumerate(labels)}
    values = counts["count"].clip(0, value_clip)

    tab20b = plt.get_cmap("tab20b")
    node_colors = [to_hex(tab20b(i / max(len(labels) - 1, 1))) for i in range(len(labels))]
    cmap = plt.cm.get_cmap("YlGnBu_r")
    norm = Normalize(vmin=values.min(), vmax=values.max())
    link_colors = [to_hex(cmap(norm(v))) for v in values]

    fig = go.Figure(
        data=[
            go.Sankey(
                node=dict(
                    pad=15,
                    thickness=20,
                    line=dict(color="black", width=0.5),
                    label=labels,
                    color=node_colors,
                ),
                link=dict(
                    source=counts["before"].map(label_to_index),
                    target=counts["after"].map(label_to_index),
                    value=values,
                    color=link_colors,
                ),
            )
        ]
    )
    fig.update_layout(font_size=12, plot_bgcolor="white", paper_bgcolor="white")
    if output_html:
        fig.write_html(str(output_html))
    else:
        fig.show()
    return fig


# ---------------------------------------------------------------------------
# Hierarchy & phenotype plots
# ---------------------------------------------------------------------------


def plot_clone_hierarchy_clustermap(
    proportion_df: pd.DataFrame,
    row_colors: Sequence[pd.Series],
    *,
    col_colors: Sequence[str] | None = None,
    max_rows: int = 3000,
    output: str | Path | None = None,
) -> plt.Figure:
    """Hierarchically clustered clone x niche clustermap."""
    plot_df = proportion_df
    plot_row_colors = list(row_colors)
    if proportion_df.shape[0] > max_rows:
        idx = np.random.default_rng(0).choice(proportion_df.index, size=max_rows, replace=False)
        plot_df = proportion_df.loc[idx]
        plot_row_colors = [rc.loc[idx] for rc in row_colors]

    g = sns.clustermap(
        plot_df,
        row_cluster=True,
        metric="braycurtis",
        method="average",
        col_cluster=False,
        row_colors=plot_row_colors,
        col_colors=col_colors,
        cmap="magma",
        figsize=(6, 6),
        cbar_pos=(0.6, 0.2, 0.02, 0.1),
        dendrogram_ratio=0.1,
        colors_ratio=(0.05, 0.02),
    )
    g.ax_heatmap.set_yticks([])
    g.ax_heatmap.set_ylabel("Clones")
    g.ax_heatmap.set_xlabel("Niche")
    g.ax_heatmap.set_xticks([])
    if output:
        g.savefig(output, dpi=300, bbox_inches="tight")
        plt.close(g.fig)
    else:
        plt.show()
    return g.fig


def plot_shannon_entropy_boxplot(
    df: pd.DataFrame,
    *,
    ylabel: str = "Shannon Entropy",
    pairwise_tests: pd.DataFrame | None = None,
    output: str | Path | None = None,
) -> plt.Figure:
    """Boxplot of Shannon entropy by timepoint and response."""
    fig, ax = plt.subplots(figsize=(4, 5))
    sns.boxplot(
        data=df,
        x="timepoint",
        y="shannon_entropy",
        hue="response",
        palette={"response": "tomato", "non-response": "royalblue"},
        hue_order=["response", "non-response"],
        order=["before", "after"],
        ax=ax,
    )
    ax.set_ylabel(ylabel)
    ax.set_xlabel("Timepoint")
    ax.legend(title="Response", loc="upper left", bbox_to_anchor=(1.1, 1.0), frameon=False)

    if pairwise_tests is not None:
        positions = {
            (tp, resp): i * 2 + j
            for i, tp in enumerate(["before", "after"])
            for j, resp in enumerate(["response", "non-response"])
        }
        for idx, row in pairwise_tests.iterrows():
            g1 = tuple(row["group1"].split("_", 1))
            g2 = tuple(row["group2"].split("_", 1))
            if g1 not in positions or g2 not in positions:
                continue
            x1 = positions[g1] / 2 - 0.25
            x2 = positions[g2] / 2 - 0.25
            y = df["shannon_entropy"].max() + 0.05 + 0.04 * idx
            ax.plot([x1, x1, x2, x2], [y - 0.005, y, y, y - 0.005], lw=1.3, c="k")
            ax.text((x1 + x2) / 2, y + 0.002, row["stars"], ha="center", va="bottom", fontsize=11)

    sns.despine(ax=ax)
    fig.tight_layout()
    _save_or_show(fig, output)
    return fig


def plot_mature_score_boxplot(
    mean_score: pd.DataFrame,
    *,
    score_col: str = "mature_score",
    comparisons: pd.DataFrame | None = None,
    output: str | Path | None = None,
) -> plt.Figure:
    """TLS mature score boxplot with optional significance annotations."""
    fig, ax = plt.subplots(figsize=(4, 4))
    sns.boxplot(
        data=mean_score,
        x="timepoint",
        y=score_col,
        hue="response",
        order=["before", "after"],
        palette=RESPONSE_PALETTE,
        ax=ax,
    )
    sns.stripplot(
        data=mean_score,
        x="timepoint",
        y=score_col,
        hue="response",
        order=["before", "after"],
        dodge=True,
        color="black",
        size=5,
        alpha=0.75,
        jitter=True,
        legend=False,
        ax=ax,
    )
    ax.set_ylabel("Mature Score\n(Top TLS genes)")
    ax.set_xlabel("")
    ax.set_xticklabels(["Pre-treatment", "Post-treatment"])
    ax.legend(title="", frameon=False, bbox_to_anchor=(1, 1), loc="upper left")
    sns.despine(ax=ax)
    fig.tight_layout()
    _save_or_show(fig, output)
    return fig


def plot_lda_coefficients_barplot(
    coefficients: pd.Series,
    *,
    output: str | Path | None = None,
) -> plt.Figure:
    """Horizontal barplot of LDA coefficients."""
    sorted_idx = np.argsort(coefficients.values)
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.barh(
        coefficients.index[sorted_idx],
        coefficients.values[sorted_idx],
        color=sns.color_palette("RdBu_r", len(coefficients)),
    )
    ax.axvline(0, color="black", linewidth=0.5, linestyle="--")
    ax.set_xlabel("LDA Coefficient\nof Shannon Entropy ~ Response")
    sns.despine(ax=ax)
    fig.tight_layout()
    _save_or_show(fig, output)
    return fig


def plot_phenotype_barplot(
    score_df: pd.DataFrame,
    score_col: str,
    *,
    ylabel: str,
    tukey_result: Any | None = None,
    output: str | Path | None = None,
) -> plt.Figure:
    """Generic timepoint x response barplot with optional Tukey annotations."""
    fig, ax = plt.subplots(figsize=(4, 3))
    sns.barplot(
        data=score_df,
        x="timepoint",
        y=score_col,
        hue="response",
        palette=RESPONSE_PALETTE,
        errorbar="ci",
        dodge=True,
        ax=ax,
    )
    ax.set_ylabel(ylabel)
    ax.set_xlabel("")
    ax.legend(title="", frameon=False, bbox_to_anchor=(1, 1), loc="upper left")

    if tukey_result is not None:
        group_means = score_df.groupby("group")[score_col].mean()
        positions = {
            "Pre_Response": -0.2,
            "Pre_Non-response": 0.2,
            "Post_Response": 0.8,
            "Post_Non-response": 1.2,
        }
        y_base = max(group_means.values) + 0.1 * (ax.get_ylim()[1] - ax.get_ylim()[0])
        increment = 0.0
        for i in range(len(tukey_result.reject)):
            if not tukey_result.reject[i]:
                continue
            g1 = str(tukey_result._results_table.data[i + 1][0])
            g2 = str(tukey_result._results_table.data[i + 1][1])
            x1, x2 = positions.get(g1), positions.get(g2)
            if x1 is None or x2 is None:
                continue
            y = y_base + increment
            ax.plot([x1, x1, x2, x2], [y, y + 0.05, y + 0.05, y], lw=1.5, c="k")
            ax.text((x1 + x2) / 2, y + 0.07, significance_stars(tukey_result.pvalues[i]), ha="center", fontsize=12)
            increment += 0.6

    sns.despine(ax=ax)
    fig.tight_layout()
    _save_or_show(fig, output)
    return fig
