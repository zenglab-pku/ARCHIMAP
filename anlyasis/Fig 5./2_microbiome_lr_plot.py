"""Plotting helpers for microbiome ligand–receptor Figure 5 panels."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


def _save_or_show(fig: plt.Figure, output_file: str | Path | None, *, dpi: int = 300) -> None:
    if output_file:
        fig.savefig(output_file, dpi=dpi, bbox_inches="tight")
        plt.close(fig)
    else:
        plt.show()


def _apply_pdf_fonttype() -> None:
    plt.rcParams["pdf.fonttype"] = 42


def _spatial_scatter(
    ax: plt.Axes,
    x: pd.Series | np.ndarray,
    y: pd.Series | np.ndarray,
    *,
    color: str | np.ndarray = "gray",
    size: float | np.ndarray = 20.0,
    alpha: float = 0.82,
    cmap: str | plt.Colormap | None = None,
    vmin: float | None = None,
    vmax: float | None = None,
    edgecolor: str | None = "none",
    zorder: int = 2,
) -> plt.PathCollection:
    """Shared styled scatter used by Fig 5 microbiome LR panels."""
    kwargs: dict = {
        "c": color,
        "s": size,
        "alpha": alpha,
        "edgecolors": edgecolor,
        "linewidths": 0.5 if edgecolor else 0.0,
        "zorder": zorder,
    }
    if cmap is not None:
        kwargs["cmap"] = cmap
    if vmin is not None:
        kwargs["vmin"] = vmin
    if vmax is not None:
        kwargs["vmax"] = vmax
    return ax.scatter(x, y, **kwargs)


def _should_annotate(row: pd.Series, cluster_df: pd.DataFrame) -> tuple[bool, str | None]:
    """Return whether to label a point and its annotation color."""
    if row["pval"] < 0.05 and row["mean"] > 0:
        if row["l2fc"] > 0:
            head = cluster_df[
                (cluster_df["pval"] < 0.05) & (cluster_df["l2fc"] > 0) & (cluster_df["mean"] > 0)
            ].nsmallest(5, "pval")
            return row["pair"] in head["pair"].values, "crimson"
        if row["l2fc"] < 0:
            head = cluster_df[
                (cluster_df["pval"] < 0.05) & (cluster_df["l2fc"] < 0) & (cluster_df["mean"] > 0)
            ].nsmallest(5, "pval")
            return row["pair"] in head["pair"].values, "navy"
    if row["pval"] >= 0.05 and row["mean"] > 0.05:
        head = cluster_df[(cluster_df["pval"] >= 0.05) & (cluster_df["mean"] > 0.05)].nlargest(5, "mean")
        return row["pair"] in head["pair"].values, "black"
    return False, None


def plot_lr_response_scatter(
    plot_df: pd.DataFrame,
    output_file: str | Path | None = None,
    *,
    size_scale: float = 250.0,
    jitter_seed: int = 42,
) -> plt.Figure:
    """Multi-cluster LR gutter plot: log2FC vs cluster with size/color encoding."""
    order = list(plot_df["cluster"].drop_duplicates())
    cluster_to_y = {cluster: idx for idx, cluster in enumerate(order)}
    plot_df = plot_df.copy()
    plot_df["cluster_y"] = plot_df["cluster"].map(cluster_to_y)

    rng = np.random.default_rng(jitter_seed)
    plot_df["jitter"] = plot_df.groupby("cluster_y")["cluster_y"].transform(
        lambda y: y + rng.uniform(-0.3, 0.3, size=len(y))
    )

    fig_height = max(4.0, 0.5 * len(order))
    fig, ax = plt.subplots(figsize=(10, fig_height))
    sc = _spatial_scatter(
        ax,
        plot_df["l2fc"],
        plot_df["jitter"],
        color=plot_df["minus_log10_pval"],
        size=plot_df["clipped_mean"] * size_scale,
        cmap=plt.cm.Reds,
        vmin=0,
        vmax=1,
    )

    ax.set_yticks(range(len(order)))
    ax.set_yticklabels(order)
    ax.axvline(0, color="k", ls="--", lw=1)
    ax.set_xlabel("log2 fold change")
    ax.set_ylabel("Cell type/cluster")
    ax.set_xlim(plot_df["l2fc"].min() - 0.5, plot_df["l2fc"].max() + 0.5)
    ax.set_title("Multi-cluster paired LR response plot\n(Size: mean, Color: -log10 p-value)")

    for _, row in plot_df.iterrows():
        show_ann, color = _should_annotate(row, plot_df[plot_df["cluster"] == row["cluster"]])
        if show_ann and color:
            ax.annotate(
                str(row["pair"]),
                (row["l2fc"], row["jitter"]),
                fontsize=7,
                xytext=(2, 2),
                textcoords="offset points",
                ha="left",
                va="bottom",
                color=color,
            )

    cbar = plt.colorbar(sc, ax=ax, label="-log10(pval)", shrink=0.5)
    _ = cbar
    sns.despine(top=True, right=True)
    fig.tight_layout()
    _apply_pdf_fonttype()
    _save_or_show(fig, output_file)
    return fig
