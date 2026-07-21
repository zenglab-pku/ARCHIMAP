#!/usr/bin/env python3
"""Plotting helpers for microbiome FISH validation."""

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

_mod_5_microbiome_validation = import_module("5_microbiome_validation")
ensure_dir = _mod_5_microbiome_validation.ensure_dir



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


def plot_fish_spatial(
    fish_df: pd.DataFrame,
    output_file: str | Path,
    *,
    cy3_clip: float = 20.0,
    subsample_n: int = 10000,
    figsize: tuple[float, float] = (10, 10),
    dpi: int = 300,
) -> Path:
    """Spatial scatter of FISH Cy3 signal."""
    setup_style()
    plot_df = fish_df.copy()
    if len(plot_df) > subsample_n:
        plot_df = plot_df.sample(subsample_n, random_state=42)
    if "Cy3 Copies" in plot_df.columns:
        plot_df["Cy3 Copies"] = plot_df["Cy3 Copies"].clip(upper=cy3_clip)
    fig, ax = plt.subplots(figsize=figsize)
    sns.scatterplot(
        data=plot_df,
        x="x_center",
        y="y_center",
        hue="Cy3 Copies",
        palette="Reds",
        s=8,
        alpha=0.6,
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


def plot_microbiome_fish_overlay(
    genus_df: pd.DataFrame,
    fish_df: pd.DataFrame,
    image_path: str | Path,
    output_file: str | Path,
    *,
    figsize: tuple[float, float] = (10, 10),
    dpi: int = 300,
) -> Path:
    """Overlay microbiome genus scatter and FISH rectangles on HE."""
    setup_style()
    image = np.array(Image.open(image_path))
    fig, ax = plt.subplots(figsize=figsize)
    ax.imshow(image)
    sns.scatterplot(
        data=genus_df,
        x="x",
        y="y",
        hue="Name",
        s=8,
        alpha=0.6,
        linewidth=0,
        ax=ax,
    )
    for _, row in fish_df.iterrows():
        rect = plt.Rectangle(
            (row["XMin"], row["YMin"]),
            row["XMax"] - row["XMin"],
            row["YMax"] - row["YMin"],
            fill=False,
            edgecolor="red",
            linewidth=0.5,
        )
        ax.add_patch(rect)
    ax.set_xticks([])
    ax.set_yticks([])
    output_file = Path(output_file)
    ensure_dir(output_file.parent)
    fig.savefig(output_file, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return output_file


def plot_ssim_validation(
    validation: dict,
    output_file: str | Path,
    *,
    figsize: tuple[float, float] = (7, 3),
    dpi: int = 300,
) -> Path:
    """Side-by-side heatmaps of FISH vs microbiome density and SSIM null."""
    setup_style()
    fig, axes = plt.subplots(1, 2, figsize=figsize)
    axes[0].imshow(validation["fish_matrix"], cmap="Reds")
    axes[0].set_title(f"FISH density\nSSIM={validation['ssim']:.2f}, p={validation['p_value']:.2e}")
    axes[0].set_xticks([])
    axes[0].set_yticks([])
    axes[1].hist(validation["permuted_ssim"], bins=30, color="gray")
    axes[1].axvline(validation["ssim"], color="red")
    axes[1].set_title("Permuted SSIM null")
    output_file = Path(output_file)
    ensure_dir(output_file.parent)
    fig.savefig(output_file, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return output_file


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="plot", required=True)

    fish = sub.add_parser("fish", help="Plot FISH Cy3 spatial scatter.")
    fish.add_argument("--fish-file", type=Path, required=True)
    fish.add_argument("--output-file", type=Path, required=True)

    overlay = sub.add_parser("overlay", help="Plot microbiome + FISH overlay.")
    overlay.add_argument("--genus-file", type=Path, required=True)
    overlay.add_argument("--fish-file", type=Path, required=True)
    overlay.add_argument("--image", type=Path, required=True)
    overlay.add_argument("--output-file", type=Path, required=True)

    ssim_plot = sub.add_parser("ssim", help="Plot SSIM validation panels.")
    ssim_plot.add_argument("--validation-npz", type=Path, required=True)
    ssim_plot.add_argument("--output-file", type=Path, required=True)
    return parser


def main() -> None:
    args = _resolve_arg_paths(build_parser().parse_args())
    if args.plot == "fish":
        fish_df = pd.read_csv(args.fish_file)
        plot_fish_spatial(fish_df, args.output_file)
    elif args.plot == "overlay":
        genus_df = pd.read_csv(args.genus_file, sep="\t")
        fish_df = pd.read_csv(args.fish_file)
        plot_microbiome_fish_overlay(genus_df, fish_df, args.image, args.output_file)
    elif args.plot == "ssim":
        data = np.load(args.validation_npz, allow_pickle=True)
        validation = {k: data[k].item() if data[k].ndim == 0 else data[k] for k in data.files}
        plot_ssim_validation(validation, args.output_file)


if __name__ == "__main__":
    main()
