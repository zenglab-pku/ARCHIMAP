#!/usr/bin/env python3
"""Plotting helpers for XL spatial benchmarks and ROI overlays."""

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

_mod_2_xl_spatial = import_module("2_xl_spatial")
ensure_dir = _mod_2_xl_spatial.ensure_dir
load_scale_factor = _mod_2_xl_spatial.load_scale_factor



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



def setup_nature_style() -> None:
    plt.rcParams["pdf.fonttype"] = 42


def plot_dice_barplot(
    stats_df: pd.DataFrame,
    output_file: str | Path,
    *,
    title: str = "CDR overlap Dice coefficient",
    figsize: tuple[float, float] = (4, 6),
    dpi: int = 300,
) -> Path:
    """Barplot of mean Dice ± std across XL samples."""
    setup_nature_style()
    fig, ax = plt.subplots(figsize=figsize)
    sns.barplot(
        data=stats_df,
        x="comparison",
        y="mean",
        hue="resolution",
        ax=ax,
        errorbar=("ci", 68),
        capsize=0.1,
    )
    ax.set_title(title)
    ax.set_ylabel("Dice coefficient")
    ax.set_xlabel("")
    ax.tick_params(axis="x", rotation=45)
    sns.despine(ax=ax)
    output_file = Path(output_file)
    ensure_dir(output_file.parent)
    fig.savefig(output_file, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return output_file


def plot_segmentation_barplot(
    plot_df: pd.DataFrame,
    metric: str,
    output_file: str | Path,
    *,
    ylabel: str | None = None,
    figsize: tuple[float, float] = (5, 4),
    dpi: int = 300,
) -> Path:
    """Bar + stripplot for cell-segment vs 8um bin metrics."""
    setup_nature_style()
    fig, ax = plt.subplots(figsize=figsize)
    sns.barplot(
        data=plot_df,
        x="barcode_type",
        y=metric,
        hue="sample",
        ax=ax,
        errorbar="se",
        estimator=np.mean,
    )
    sns.stripplot(
        data=plot_df,
        x="barcode_type",
        y=metric,
        hue="sample",
        dodge=True,
        alpha=0.5,
        ax=ax,
        legend=False,
    )
    ax.set_ylabel(ylabel or metric)
    ax.set_xlabel("")
    sns.despine(ax=ax)
    output_file = Path(output_file)
    ensure_dir(output_file.parent)
    fig.savefig(output_file, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return output_file


def plot_microbiome_spatial(
    genus_df: pd.DataFrame,
    image_path: str | Path,
    scalefactors_json: str | Path,
    output_file: str | Path,
    *,
    color_by: str | None = "Name",
    top_genera: list[str] | None = None,
    figsize: tuple[float, float] = (8, 8),
    dpi: int = 300,
) -> Path:
    """Spatial scatter of genus-mapped microbiome reads on HE."""
    setup_nature_style()
    scale_factor = load_scale_factor(scalefactors_json)
    image = np.array(Image.open(image_path))
    image = np.where(image > 220, 255, image)

    plot_df = genus_df.copy()
    plot_df["x"] = plot_df["pxl_col_in_fullres"] * scale_factor
    plot_df["y"] = plot_df["pxl_row_in_fullres"] * scale_factor
    if top_genera is not None and color_by == "Name":
        plot_df = plot_df[plot_df["Name"].isin(top_genera)].copy()

    fig, ax = plt.subplots(figsize=figsize)
    ax.imshow(image)
    sns.scatterplot(
        data=plot_df,
        x="x",
        y="y",
        hue=color_by,
        s=8,
        alpha=0.7,
        linewidth=0,
        ax=ax,
        legend=bool(color_by),
    )
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel("")
    ax.set_ylabel("")
    output_file = Path(output_file)
    ensure_dir(output_file.parent)
    fig.savefig(output_file, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return output_file


def plot_cluster_spatial(
    obs_df: pd.DataFrame,
    image_path: str | Path,
    scalefactors_json: str | Path,
    output_file: str | Path,
    *,
    cluster_col: str = "cluster_name",
    palette: dict[str, str] | None = None,
    figsize: tuple[float, float] = (8, 8),
    dpi: int = 300,
) -> Path:
    """Spatial scatter of CellCharter clusters on HE."""
    setup_nature_style()
    scale_factor = load_scale_factor(scalefactors_json)
    image = np.array(Image.open(image_path))

    plot_df = obs_df.copy()
    plot_df["x"] = plot_df["pxl_col_in_fullres"] * scale_factor
    plot_df["y"] = plot_df["pxl_row_in_fullres"] * scale_factor

    fig, ax = plt.subplots(figsize=figsize)
    ax.imshow(image)
    sns.scatterplot(
        data=plot_df,
        x="x",
        y="y",
        hue=cluster_col,
        palette=palette,
        s=6,
        alpha=0.8,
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


def plot_chain_spatial(
    clone_df: pd.DataFrame,
    image_path: str | Path,
    scalefactors_json: str | Path,
    output_file: str | Path,
    *,
    chain_col: str = "topChains",
    palette: dict[str, str] | None = None,
    figsize: tuple[float, float] = (8, 8),
    dpi: int = 300,
) -> Path:
    """Spatial scatter of BCR/TCR chain type on HE."""
    setup_nature_style()
    scale_factor = load_scale_factor(scalefactors_json)
    image = np.array(Image.open(image_path))
    plot_df = clone_df.copy()
    plot_df["x"] = plot_df["pxl_col_in_fullres"] * scale_factor
    plot_df["y"] = plot_df["pxl_row_in_fullres"] * scale_factor

    fig, ax = plt.subplots(figsize=figsize)
    ax.imshow(image)
    sns.scatterplot(
        data=plot_df,
        x="x",
        y="y",
        hue=chain_col,
        palette=palette or {"IGH": "navy", "IGL": "blue", "IGK": "lightskyblue"},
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


def plot_lineage_distance_scatter(
    dist_df: pd.DataFrame,
    output_file: str | Path,
    *,
    figsize: tuple[float, float] = (5, 4),
    dpi: int = 300,
) -> Path:
    """Scatter of lineage depth vs mean spatial distance."""
    setup_nature_style()
    fig, ax = plt.subplots(figsize=figsize)
    sns.regplot(
        data=dist_df,
        x="node_pos",
        y="mean_distance",
        scatter_kws={"alpha": 0.3, "s": 10},
        line_kws={"color": "black"},
        ax=ax,
    )
    ax.set_xlabel("Lineage depth")
    ax.set_ylabel("Mean spatial distance (px)")
    sns.despine(ax=ax)
    output_file = Path(output_file)
    ensure_dir(output_file.parent)
    fig.savefig(output_file, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return output_file


def plot_depth_group_boxplot(
    dist_df: pd.DataFrame,
    output_file: str | Path,
    *,
    group_col: str = "group",
    figsize: tuple[float, float] = (4, 5),
    dpi: int = 300,
) -> Path:
    """Boxplot of spatial distance by lineage depth tertile."""
    setup_nature_style()
    fig, ax = plt.subplots(figsize=figsize)
    sns.boxplot(data=dist_df, x=group_col, y="mean_distance", ax=ax)
    ax.set_xlabel("Lineage depth group")
    ax.set_ylabel("Mean spatial distance (px)")
    sns.despine(ax=ax)
    output_file = Path(output_file)
    ensure_dir(output_file.parent)
    fig.savefig(output_file, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return output_file


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="plot", required=True)

    dice = sub.add_parser("dice", help="Plot Dice benchmark barplot.")
    dice.add_argument("--stats-file", type=Path, required=True)
    dice.add_argument("--output-file", type=Path, required=True)

    micro = sub.add_parser("microbiome", help="Plot microbiome spatial scatter.")
    micro.add_argument("--genus-file", type=Path, required=True)
    micro.add_argument("--image", type=Path, required=True)
    micro.add_argument("--scalefactors-json", type=Path, required=True)
    micro.add_argument("--output-file", type=Path, required=True)

    cluster = sub.add_parser("cluster", help="Plot cluster spatial scatter.")
    cluster.add_argument("--obs-file", type=Path, required=True)
    cluster.add_argument("--image", type=Path, required=True)
    cluster.add_argument("--scalefactors-json", type=Path, required=True)
    cluster.add_argument("--output-file", type=Path, required=True)

    lineage = sub.add_parser("lineage-distance", help="Plot lineage distance panels.")
    lineage.add_argument("--dist-file", type=Path, required=True)
    lineage.add_argument("--scatter-output", type=Path, required=True)
    lineage.add_argument("--boxplot-output", type=Path, required=True)
    return parser


def main() -> None:
    args = _resolve_arg_paths(build_parser().parse_args())
    if args.plot == "dice":
        stats_df = pd.read_csv(args.stats_file)
        plot_dice_barplot(stats_df, args.output_file)
    elif args.plot == "microbiome":
        genus_df = pd.read_csv(args.genus_file, sep="\t")
        plot_microbiome_spatial(
            genus_df, args.image, args.scalefactors_json, args.output_file
        )
    elif args.plot == "cluster":
        obs_df = pd.read_csv(args.obs_file, sep="\t")
        plot_cluster_spatial(obs_df, args.image, args.scalefactors_json, args.output_file)
    elif args.plot == "lineage-distance":
        dist_df = pd.read_csv(args.dist_file, sep="\t")
        plot_lineage_distance_scatter(dist_df, args.scatter_output)
        if "group" in dist_df.columns:
            plot_depth_group_boxplot(dist_df, args.boxplot_output)


if __name__ == "__main__":
    main()
