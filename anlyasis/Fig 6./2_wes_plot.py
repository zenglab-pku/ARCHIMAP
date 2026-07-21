#!/usr/bin/env python3
"""Plotting helpers for WES CNV/SNV and GO enrichment."""

from __future__ import annotations

from importlib import import_module

import argparse
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

_mod_2_wes = import_module("2_wes")
ensure_dir = _mod_2_wes.ensure_dir
top_go_terms = _mod_2_wes.top_go_terms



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


def plot_cnv_contrast_spatial(
    contrast: pd.Series,
    idx_to_chr: dict[int, str],
    output_file: str | Path,
    *,
    figsize: tuple[float, float] = (10, 3),
    dpi: int = 300,
    cmap: str = "bwr",
    vlim: float = 20.0,
) -> Path:
    """Genome-wide scatter of CD38−CD37 CNV contrast by bin."""
    setup_style()
    chroms = [idx_to_chr.get(i, "?") for i in contrast.index]
    fig, ax = plt.subplots(figsize=figsize)
    sc = ax.scatter(range(len(contrast)), contrast.values, c=contrast.values, cmap=cmap, s=8, vmin=-vlim, vmax=vlim)
    plt.colorbar(sc, ax=ax, label="CD38 − CD37")
    ax.set_xlabel("Genomic bin")
    ax.set_ylabel("CNV contrast")
    ax.set_title("Genome-wide CNV contrast")
    output_file = Path(output_file)
    ensure_dir(output_file.parent)
    fig.savefig(output_file, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return output_file


def plot_cnv_count_barplot(
    counts_df: pd.DataFrame,
    output_file: str | Path,
    *,
    figsize: tuple[float, float] = (6, 4),
    dpi: int = 300,
) -> Path:
    """Bar + stripplot of CNV/SNV event counts per sample."""
    setup_style()
    fig, ax = plt.subplots(figsize=figsize)
    sns.barplot(data=counts_df, x="sample", y="count", hue="type", ax=ax, errorbar="se")
    sns.stripplot(data=counts_df, x="sample", y="count", hue="type", dodge=True, alpha=0.5, ax=ax, legend=False)
    ax.set_ylabel("Event count")
    sns.despine(ax=ax)
    output_file = Path(output_file)
    ensure_dir(output_file.parent)
    fig.savefig(output_file, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return output_file


def plot_go_dotplot(
    go_df: pd.DataFrame,
    output_file: str | Path,
    *,
    title: str = "GO enrichment",
    figsize: tuple[float, float] = (12, 6),
    dpi: int = 300,
) -> Path:
    """Dotplot of top GO terms (fold enrichment vs −log10 FDR)."""
    setup_style()
    plot_df = top_go_terms(go_df).copy()
    term_col = "Term" if "Term" in plot_df.columns else plot_df.columns[0]
    plot_df["neglog10fdr"] = -np.log10(plot_df["fdr"].clip(lower=1e-300)) if "fdr" in plot_df.columns else 1.0
    x_col = "fold_enrichment" if "fold_enrichment" in plot_df.columns else plot_df.columns[1]
    fig, ax = plt.subplots(figsize=figsize)
    sc = ax.scatter(
        plot_df[x_col],
        range(len(plot_df)),
        c=plot_df["neglog10fdr"],
        s=plot_df["neglog10fdr"] * 20,
        cmap="RdYlBu",
    )
    ax.set_yticks(range(len(plot_df)))
    ax.set_yticklabels(plot_df[term_col])
    ax.set_xlabel("Fold enrichment")
    ax.set_title(title)
    plt.colorbar(sc, ax=ax, label="-log10 FDR")
    output_file = Path(output_file)
    ensure_dir(output_file.parent)
    fig.savefig(output_file, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return output_file


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="plot", required=True)

    contrast = sub.add_parser("cnv-contrast", help="Plot genome-wide CNV contrast.")
    contrast.add_argument("--contrast-file", type=Path, required=True)
    contrast.add_argument("--output-file", type=Path, required=True)

    go = sub.add_parser("go", help="Plot GO enrichment dotplot.")
    go.add_argument("--go-file", type=Path, required=True)
    go.add_argument("--output-file", type=Path, required=True)
    go.add_argument("--title", default="GO enrichment")
    return parser


def main() -> None:
    args = _resolve_arg_paths(build_parser().parse_args())
    if args.plot == "cnv-contrast":
        contrast = pd.read_csv(args.contrast_file, sep="\t", index_col=0).iloc[:, 0]
        idx_to_chr = {i: "?" for i in contrast.index}
        plot_cnv_contrast_spatial(contrast, idx_to_chr, args.output_file)
    elif args.plot == "go":
        go_df = pd.read_csv(args.go_file, sep="\t")
        plot_go_dotplot(go_df, args.output_file, title=args.title)


if __name__ == "__main__":
    main()
