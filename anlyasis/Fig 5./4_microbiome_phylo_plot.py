"""Plotting helpers for microbiome phylogeny Figure 5 panels."""

from __future__ import annotations

from pathlib import Path
from typing import Mapping

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


ENRICHMENT_PALETTE: dict[str, str] = {
    "sig_tumor": "red",
    "tumor": "black",
    "sig_non_tumor": "skyblue",
    "non_tumor": "dimgray",
}


def _setup_style() -> None:
    plt.rcParams["pdf.fonttype"] = 42


def _save_or_show(fig: plt.Figure, output_file: str | Path | None, *, dpi: int = 300) -> None:
    if output_file:
        output_file = Path(output_file)
        output_file.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_file, dpi=dpi, bbox_inches="tight")
        plt.close(fig)
    else:
        plt.show()


def spatial_scatter(
    scatter_df: pd.DataFrame,
    *,
    hue_palette: Mapping[str, str] | None = None,
    title: str = "",
    figsize: tuple[float, float] = (7, 7),
    point_size: float = 2.0,
    alpha: float = 0.8,
    show_legend: bool = True,
    output_file: str | Path | None = None,
    dpi: int = 300,
) -> plt.Figure:
    """Unified spatial scatter for chi-square enriched microbiome genera."""
    _setup_style()
    hue_palette = hue_palette or ENRICHMENT_PALETTE
    fig, ax = plt.subplots(figsize=figsize)
    if scatter_df.empty:
        ax.set_title(title)
        ax.axis("off")
        _save_or_show(fig, output_file, dpi=dpi)
        return fig

    sns.scatterplot(
        data=scatter_df,
        x="x",
        y="y",
        hue="hue",
        palette=hue_palette,
        s=point_size,
        alpha=alpha,
        linewidth=0,
        legend=show_legend,
        ax=ax,
    )
    if show_legend:
        ax.legend(frameon=False, loc="upper right", markerscale=4, title="Enrichment")
    ax.set_title(title)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.axis("off")
    fig.tight_layout()
    _save_or_show(fig, output_file, dpi=dpi)
    return fig
