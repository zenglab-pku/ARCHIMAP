#!/usr/bin/env python3
"""Plotting helpers for clone PHATE embedding analysis."""

from __future__ import annotations

from importlib import import_module

import argparse
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

_mod_3_embedding = import_module("3_embedding")
ensure_dir = _mod_3_embedding.ensure_dir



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



def setup_style() -> None:
    plt.rcParams["pdf.fonttype"] = 42


def plot_phate_scatter(
    coords_df: pd.DataFrame,
    output_file: str | Path,
    *,
    color_col: str = "phate_cluster",
    figsize: tuple[float, float] = (5, 5),
    dpi: int = 300,
) -> Path:
    """PHATE embedding scatter colored by cluster."""
    setup_style()
    fig, ax = plt.subplots(figsize=figsize)
    sns.scatterplot(
        data=coords_df,
        x="phate_x",
        y="phate_y",
        hue=color_col,
        palette="tab10",
        s=12,
        alpha=0.8,
        linewidth=0,
        ax=ax,
    )
    ax.set_xlabel("PHATE 1")
    ax.set_ylabel("PHATE 2")
    sns.despine(ax=ax)
    output_file = Path(output_file)
    ensure_dir(output_file.parent)
    fig.savefig(output_file, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return output_file


def plot_phate_distance_scatter(
    coords_df: pd.DataFrame,
    output_file: str | Path,
    *,
    distance_col: str = "weighted_distance",
    figsize: tuple[float, float] = (5, 5),
    dpi: int = 300,
) -> Path:
    """PHATE embedding scatter colored by weighted sequence distance."""
    setup_style()
    fig, ax = plt.subplots(figsize=figsize)
    sc = ax.scatter(
        coords_df["phate_x"],
        coords_df["phate_y"],
        c=coords_df[distance_col],
        s=12,
        cmap="magma",
        alpha=0.8,
        linewidths=0,
    )
    plt.colorbar(sc, ax=ax, label=distance_col)
    ax.set_xlabel("PHATE 1")
    ax.set_ylabel("PHATE 2")
    output_file = Path(output_file)
    ensure_dir(output_file.parent)
    fig.savefig(output_file, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return output_file


def plot_gene_spatial(
    plot_df: pd.DataFrame,
    output_file: str | Path,
    *,
    gene_col: str = "expression",
    figsize: tuple[float, float] = (5, 5),
    dpi: int = 300,
) -> Path:
    """Spatial scatter of gene expression on tissue coordinates."""
    setup_style()
    fig, ax = plt.subplots(figsize=figsize)
    sc = ax.scatter(
        plot_df["x"],
        plot_df["y"],
        c=plot_df[gene_col],
        s=8,
        cmap="viridis",
        alpha=0.8,
        linewidths=0,
    )
    plt.colorbar(sc, ax=ax, label=gene_col)
    ax.set_xticks([])
    ax.set_yticks([])
    output_file = Path(output_file)
    ensure_dir(output_file.parent)
    fig.savefig(output_file, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return output_file


def plot_correlation_rank_scatter(
    corr_df: pd.DataFrame,
    output_file: str | Path,
    *,
    highlight_genes: list[str] | None = None,
    figsize: tuple[float, float] = (5, 5),
    dpi: int = 300,
) -> Path:
    """Rank scatter of gene–distance Spearman correlation."""
    setup_style()
    plot_df = corr_df.copy()
    plot_df["rank"] = np.arange(len(plot_df))
    fig, ax = plt.subplots(figsize=figsize)
    ax.scatter(plot_df["rank"], plot_df["spearman_r"], s=10, c="gray", alpha=0.5)
    if highlight_genes:
        hi = plot_df[plot_df["gene"].isin(highlight_genes)]
        ax.scatter(hi["rank"], hi["spearman_r"], s=20, c="tomato")
        for _, row in hi.iterrows():
            ax.text(row["rank"], row["spearman_r"], row["gene"], fontsize=6)
    ax.set_xlabel("Gene rank")
    ax.set_ylabel("Spearman r vs distance")
    sns.despine(ax=ax)
    output_file = Path(output_file)
    ensure_dir(output_file.parent)
    fig.savefig(output_file, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return output_file


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="plot", required=True)

    phate = sub.add_parser("phate", help="Plot PHATE cluster scatter.")
    phate.add_argument("--coords-file", type=Path, required=True)
    phate.add_argument("--output-file", type=Path, required=True)

    dist = sub.add_parser("distance", help="Plot PHATE distance scatter.")
    dist.add_argument("--coords-file", type=Path, required=True)
    dist.add_argument("--output-file", type=Path, required=True)

    corr = sub.add_parser("correlation", help="Plot gene-distance correlation rank scatter.")
    corr.add_argument("--corr-file", type=Path, required=True)
    corr.add_argument("--output-file", type=Path, required=True)
    corr.add_argument("--highlight-genes", nargs="*", default=["CD37", "CD38"])
    return parser


def main() -> None:
    args = _resolve_arg_paths(build_parser().parse_args())
    if args.plot == "phate":
        coords_df = pd.read_csv(args.coords_file, index_col=0)
        plot_phate_scatter(coords_df, args.output_file)
    elif args.plot == "distance":
        coords_df = pd.read_csv(args.coords_file, index_col=0)
        plot_phate_distance_scatter(coords_df, args.output_file)
    elif args.plot == "correlation":
        corr_df = pd.read_csv(args.corr_file, sep="\t")
        plot_correlation_rank_scatter(corr_df, args.output_file, highlight_genes=args.highlight_genes)


if __name__ == "__main__":
    main()
