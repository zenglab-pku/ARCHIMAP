#!/usr/bin/env python3
"""Plotting helpers for bulk vs spatial repertoire concordance."""

from __future__ import annotations

from importlib import import_module

import argparse
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

_mod_4_bulk = import_module("4_bulk")
ensure_dir = _mod_4_bulk.ensure_dir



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


def plot_bulk_spatial_scatter(
    usage_df: pd.DataFrame,
    output_file: str | Path,
    *,
    figsize: tuple[float, float] = (4, 4),
    dpi: int = 300,
) -> Path:
    """Scatter of normalized bulk vs spatial clone usage."""
    setup_style()
    fig, ax = plt.subplots(figsize=figsize)
    sns.regplot(
        data=usage_df,
        x="bulk",
        y="spatial",
        scatter_kws={"alpha": 0.4, "s": 12},
        line_kws={"color": "black"},
        ax=ax,
    )
    ax.set_xlabel("Bulk proportion")
    ax.set_ylabel("Spatial proportion")
    output_file = Path(output_file)
    ensure_dir(output_file.parent)
    fig.savefig(output_file, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return output_file


def plot_threshold_metrics(
    sweep_df: pd.DataFrame,
    output_file: str | Path,
    *,
    x_col: str = "threshold",
    y_col: str = "corr",
    color_col: str = "rescued_count",
    figsize: tuple[float, float] = (4.5, 4),
    dpi: int = 300,
) -> Path:
    """Scatter of correlation vs rescued count across CDR3 length thresholds."""
    setup_style()
    fig, ax = plt.subplots(figsize=figsize)
    sc = ax.scatter(
        sweep_df[x_col],
        sweep_df[y_col],
        c=sweep_df[color_col],
        cmap="Reds",
        s=40,
    )
    plt.colorbar(sc, ax=ax, label=color_col)
    ax.set_xlabel("CDR3 length threshold")
    ax.set_ylabel(y_col)
    output_file = Path(output_file)
    ensure_dir(output_file.parent)
    fig.savefig(output_file, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return output_file


def plot_chain_count_barplot(
    chain_counts: pd.DataFrame,
    output_file: str | Path,
    *,
    figsize: tuple[float, float] = (6, 4),
    dpi: int = 150,
) -> Path:
    """Stacked barplot of chain counts per bulk sample."""
    setup_style()
    fig, ax = plt.subplots(figsize=figsize)
    chain_counts.plot(kind="bar", stacked=True, ax=ax, colormap="tab10")
    ax.set_xlabel("Sample")
    ax.set_ylabel("Read count")
    sns.despine(ax=ax)
    output_file = Path(output_file)
    ensure_dir(output_file.parent)
    fig.savefig(output_file, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return output_file


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="plot", required=True)

    scatter = sub.add_parser("scatter", help="Bulk vs spatial usage scatter.")
    scatter.add_argument("--usage-file", type=Path, required=True)
    scatter.add_argument("--output-file", type=Path, required=True)

    sweep = sub.add_parser("threshold", help="Threshold sweep metrics plot.")
    sweep.add_argument("--sweep-file", type=Path, required=True)
    sweep.add_argument("--output-file", type=Path, required=True)
    return parser


def main() -> None:
    args = _resolve_arg_paths(build_parser().parse_args())
    if args.plot == "scatter":
        usage_df = pd.read_csv(args.usage_file, sep="\t")
        plot_bulk_spatial_scatter(usage_df, args.output_file)
    elif args.plot == "threshold":
        sweep_df = pd.read_csv(args.sweep_file, sep="\t")
        plot_threshold_metrics(sweep_df, args.output_file)


if __name__ == "__main__":
    main()
