#!/usr/bin/env python3
"""Plot RCTD deconvolution weights on spatial coordinates."""

from __future__ import annotations

from importlib import import_module

import argparse
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

_mod_3_rctd = import_module("3_rctd")
ensure_output_dir = _mod_3_rctd.ensure_output_dir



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


def plot_rctd_weight_spatial(
    coords_df: pd.DataFrame,
    weights_df: pd.DataFrame,
    celltype: str,
    output_file: str | Path,
    *,
    figsize: tuple[float, float] = (6, 6),
    dpi: int = 300,
    cmap: str = "viridis",
) -> Path:
    """Continuous spatial scatter of one RCTD cell-type weight."""
    setup_style()
    merged = coords_df.join(weights_df[[celltype]], how="inner")
    fig, ax = plt.subplots(figsize=figsize)
    sc = ax.scatter(
        merged["x"],
        merged["y"],
        c=merged[celltype],
        s=12,
        cmap=cmap,
        alpha=0.8,
        linewidths=0,
        vmin=0,
        vmax=1,
    )
    plt.colorbar(sc, ax=ax, label=f"{celltype} weight")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(celltype)
    output_file = Path(output_file)
    ensure_output_dir(output_file.parent)
    fig.savefig(output_file, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return output_file


def plot_rctd_first_type_spatial(
    coords_df: pd.DataFrame,
    labels: pd.Series,
    output_file: str | Path,
    *,
    figsize: tuple[float, float] = (6, 6),
    dpi: int = 300,
) -> Path:
    """Categorical spatial scatter of RCTD first-type calls."""
    setup_style()
    plot_df = coords_df.copy()
    plot_df["rctd_first_type"] = labels
    fig, ax = plt.subplots(figsize=figsize)
    sns.scatterplot(
        data=plot_df,
        x="x",
        y="y",
        hue="rctd_first_type",
        s=12,
        alpha=0.8,
        linewidth=0,
        ax=ax,
    )
    ax.set_xticks([])
    ax.set_yticks([])
    output_file = Path(output_file)
    ensure_output_dir(output_file.parent)
    fig.savefig(output_file, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return output_file


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="plot", required=True)

    weight = sub.add_parser("weight", help="Plot one cell-type weight spatially.")
    weight.add_argument("--coords-file", type=Path, required=True)
    weight.add_argument("--weights-file", type=Path, required=True)
    weight.add_argument("--celltype", required=True)
    weight.add_argument("--output-file", type=Path, required=True)

    label = sub.add_parser("first-type", help="Plot RCTD first-type labels spatially.")
    label.add_argument("--coords-file", type=Path, required=True)
    label.add_argument("--labels-file", type=Path, required=True)
    label.add_argument("--output-file", type=Path, required=True)
    return parser


def main() -> None:
    args = _resolve_arg_paths(build_parser().parse_args())
    coords_df = pd.read_csv(args.coords_file, index_col=0)
    if args.plot == "weight":
        weights_df = pd.read_csv(args.weights_file, index_col=0)
        plot_rctd_weight_spatial(coords_df, weights_df, args.celltype, args.output_file)
    elif args.plot == "first-type":
        labels_df = pd.read_csv(args.labels_file, index_col=0)
        labels = labels_df.iloc[:, 0]
        plot_rctd_first_type_spatial(coords_df, labels, args.output_file)


if __name__ == "__main__":
    main()
