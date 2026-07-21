#!/usr/bin/env python3
"""Plotting helpers for clone spatial overlays and TCR phenotype."""

from __future__ import annotations

from importlib import import_module

import argparse
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from PIL import Image

_mod_1_clone_spatial = import_module("1_clone_spatial")
ensure_dir = _mod_1_clone_spatial.ensure_dir
load_scale_factor = _mod_1_clone_spatial.load_scale_factor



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


def plot_bcr_type_spatial(
    plot_df: pd.DataFrame,
    image_path: str | Path,
    scalefactors_json: str | Path,
    output_file: str | Path,
    *,
    palette: dict[str, str] | None = None,
    figsize: tuple[float, float] = (6, 6),
    dpi: int = 300,
) -> Path:
    """Spatial scatter of Lymphoma vs Normal BCR on HE."""
    setup_style()
    scale_factor = load_scale_factor(scalefactors_json)
    image = np.array(Image.open(image_path))
    plot_df = plot_df.copy()
    plot_df["x"] = plot_df["pxl_col_in_fullres"] * scale_factor
    plot_df["y"] = plot_df["pxl_row_in_fullres"] * scale_factor
    fig, ax = plt.subplots(figsize=figsize)
    ax.imshow(image)
    sns.scatterplot(
        data=plot_df,
        x="x",
        y="y",
        hue="bcr_type",
        palette=palette or {"Lymphoma": "maroon", "Normal": "skyblue"},
        s=10,
        alpha=0.7,
        linewidth=0,
        ax=ax,
    )
    ax.set_xticks([])
    ax.set_yticks([])
    output_file = Path(output_file)
    ensure_dir(output_file.parent)
    fig.savefig(output_file, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return output_file


def plot_cluster_spatial(
    plot_df: pd.DataFrame,
    image_path: str | Path,
    scalefactors_json: str | Path,
    output_file: str | Path,
    *,
    cluster_col: str = "cluster_name",
    figsize: tuple[float, float] = (6, 6),
    dpi: int = 300,
) -> Path:
    """Spatial scatter of CellCharter clusters on HE."""
    setup_style()
    scale_factor = load_scale_factor(scalefactors_json)
    image = np.array(Image.open(image_path))
    plot_df = plot_df.copy()
    plot_df["x"] = plot_df["pxl_col_in_fullres"] * scale_factor
    plot_df["y"] = plot_df["pxl_row_in_fullres"] * scale_factor
    fig, ax = plt.subplots(figsize=figsize)
    ax.imshow(image)
    sns.scatterplot(
        data=plot_df,
        x="x",
        y="y",
        hue=cluster_col,
        palette="tab20b",
        s=8,
        alpha=0.7,
        linewidth=0,
        ax=ax,
    )
    ax.set_xticks([])
    ax.set_yticks([])
    output_file = Path(output_file)
    ensure_dir(output_file.parent)
    fig.savefig(output_file, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return output_file


def plot_cd38_kde(
    plot_df: pd.DataFrame,
    output_file: str | Path,
    *,
    cd38_col: str = "CD38",
    group_col: str = "bcr_type",
    figsize: tuple[float, float] = (4, 4),
    dpi: int = 300,
) -> Path:
    """KDE of CD38 expression by BCR type."""
    setup_style()
    fig, ax = plt.subplots(figsize=figsize)
    sns.kdeplot(data=plot_df, x=cd38_col, hue=group_col, fill=True, ax=ax)
    ax.set_xlabel("CD38 expression")
    sns.despine(ax=ax)
    output_file = Path(output_file)
    ensure_dir(output_file.parent)
    fig.savefig(output_file, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return output_file


def plot_tcr_kde_spatial(
    plot_df: pd.DataFrame,
    image_path: str | Path,
    scalefactors_json: str | Path,
    output_file: str | Path,
    *,
    figsize: tuple[float, float] = (6, 6),
    dpi: int = 300,
) -> Path:
    """Spatial scatter with TCR clone KDE contours on HE."""
    setup_style()
    scale_factor = load_scale_factor(scalefactors_json)
    image = np.array(Image.open(image_path))
    plot_df = plot_df.copy()
    plot_df["x"] = plot_df["pxl_col_in_fullres"] * scale_factor
    plot_df["y"] = plot_df["pxl_row_in_fullres"] * scale_factor
    fig, ax = plt.subplots(figsize=figsize)
    ax.imshow(image)
    sns.scatterplot(data=plot_df, x="x", y="y", hue="cluster_name", s=6, alpha=0.5, linewidth=0, ax=ax, legend=False)
    sns.kdeplot(data=plot_df, x="x", y="y", levels=10, color="tomato", bw_adjust=0.2, ax=ax)
    ax.set_xticks([])
    ax.set_yticks([])
    output_file = Path(output_file)
    ensure_dir(output_file.parent)
    fig.savefig(output_file, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return output_file


def plot_tcr_volcano(
    enrich_df: pd.DataFrame,
    output_file: str | Path,
    *,
    figsize: tuple[float, float] = (4, 4),
    dpi: int = 300,
) -> Path:
    """Volcano plot of TCR clone enrichment vs malignant clusters."""
    setup_style()
    plot_df = enrich_df.copy()
    plot_df["neglog10p"] = -np.log10(plot_df["p_value"].clip(lower=1e-300))
    fig, ax = plt.subplots(figsize=figsize)
    ax.scatter(plot_df["log2_or"], plot_df["neglog10p"], s=12, alpha=0.6, c="gray")
    sig = plot_df[(plot_df["log2_or"].abs() > 0.5) & (plot_df["p_value"] < 0.05)]
    ax.scatter(sig["log2_or"], sig["neglog10p"], s=16, alpha=0.8, c="tomato")
    ax.axhline(-np.log10(0.05), color="black", linestyle="--", linewidth=0.8)
    ax.set_xlabel("log2 odds ratio")
    ax.set_ylabel("-log10 p-value")
    sns.despine(ax=ax)
    output_file = Path(output_file)
    ensure_dir(output_file.parent)
    fig.savefig(output_file, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return output_file


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="plot", required=True)

    bcr = sub.add_parser("bcr-type", help="Plot Lymphoma/Normal spatial scatter.")
    bcr.add_argument("--plot-file", type=Path, required=True)
    bcr.add_argument("--image", type=Path, required=True)
    bcr.add_argument("--scalefactors-json", type=Path, required=True)
    bcr.add_argument("--output-file", type=Path, required=True)

    cluster = sub.add_parser("cluster", help="Plot cluster spatial scatter.")
    cluster.add_argument("--plot-file", type=Path, required=True)
    cluster.add_argument("--image", type=Path, required=True)
    cluster.add_argument("--scalefactors-json", type=Path, required=True)
    cluster.add_argument("--output-file", type=Path, required=True)

    tcr = sub.add_parser("tcr-kde", help="Plot TCR KDE spatial overlay.")
    tcr.add_argument("--plot-file", type=Path, required=True)
    tcr.add_argument("--image", type=Path, required=True)
    tcr.add_argument("--scalefactors-json", type=Path, required=True)
    tcr.add_argument("--output-file", type=Path, required=True)
    return parser


def main() -> None:
    args = _resolve_arg_paths(build_parser().parse_args())
    plot_df = pd.read_csv(args.plot_file, sep="\t")
    if args.plot == "bcr-type":
        plot_bcr_type_spatial(plot_df, args.image, args.scalefactors_json, args.output_file)
    elif args.plot == "cluster":
        plot_cluster_spatial(plot_df, args.image, args.scalefactors_json, args.output_file)
    elif args.plot == "tcr-kde":
        plot_tcr_kde_spatial(plot_df, args.image, args.scalefactors_json, args.output_file)


if __name__ == "__main__":
    main()
