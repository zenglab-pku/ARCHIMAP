#!/usr/bin/env python3
"""Plot one clone-family lineage tree with spatial overlay.

can choose which clone family to visualize without rerunning the full pipeline.
"""

from __future__ import annotations

from importlib import import_module

import argparse
import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import seaborn as sns
from networkx.readwrite import json_graph
from PIL import Image

_mod_6_lineage = import_module("6_lineage")
ensure_dir = _mod_6_lineage.ensure_dir
load_filtered_cdr123_with_sequence_ids = _mod_6_lineage.load_filtered_cdr123_with_sequence_ids
load_scale_factor = _mod_6_lineage.load_scale_factor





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



SAMPLE = "libHD847A11"
TREE_SAMPLE = "libHDXL1E11"
SPACERANGER_SAMPLE = "libXL001E11"
TREE_DIR = _resolve(f"1_hd_ffpe/14_XL/tree/{TREE_SAMPLE}")
CDR123_JOINED_FILE = _resolve(f"4_TLS/42_pancancer/421_tree/data/cdr123_{SAMPLE}_concat.tsv")
FR2_CONSTANT_REFERENCE_FILE = _resolve("spatial_pipeline/scripts/sequences.txt")
CDR_GERMLINE_REFERENCE_FILE = _resolve("spatial_pipeline/scripts/sequences_cdr.txt")
TISSUE_HIRES_IMAGE = _resolve(
    f"archimap/hd_xl/20260114/zeng_lab_beta_test_run1_full_outs/hd_out/spaceranger/{SPACERANGER_SAMPLE}/outs/binned_outputs/square_002um/spatial/tissue_hires_image.png",
    root=EXTERNAL_DATA_ROOT,
)
SCALEFACTORS_JSON = _resolve(
    f"archimap/hd_xl/20260114/zeng_lab_beta_test_run1_full_outs/hd_out/spaceranger/{SPACERANGER_SAMPLE}/outs/binned_outputs/square_002um/spatial/scalefactors_json.json",
    root=EXTERNAL_DATA_ROOT,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--clone-family",
        required=True,
        help="Clone family ID to plot, e.g. IGHV3-23_IGKJ1_0.",
    )
    parser.add_argument(
        "--tree-json",
        type=Path,
        default=None,
        help="Path to <clone_family>.tree.json. Defaults to --tree-dir/<clone_family>.tree.json.",
    )
    parser.add_argument(
        "--tree-dir",
        type=Path,
        default=None,
        help="Directory containing tree JSON files.",
    )
    parser.add_argument(
        "--output-file",
        type=Path,
        default=None,
        help="Output PDF path. Defaults to --tree-dir/<clone_family>.pdf.",
    )
    parser.add_argument("--cdr123-joined-file", type=Path, default=None)
    parser.add_argument(
        "--fr2-constant-reference-file",
        type=Path,
        default=FR2_CONSTANT_REFERENCE_FILE,
    )
    parser.add_argument(
        "--cdr-germline-reference-file",
        type=Path,
        default=CDR_GERMLINE_REFERENCE_FILE,
    )
    parser.add_argument("--min-n-unique-sequence", type=int, default=10)
    parser.add_argument("--min-n-sequence", type=int, default=50)
    parser.add_argument("--tissue-hires-image", type=Path, default=None)
    parser.add_argument("--scalefactors-json", type=Path, default=None)
    parser.add_argument("--figsize-width", type=float, default=12.0)
    parser.add_argument("--figsize-height", type=float, default=5.0)
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--node-size", type=float, default=20.0)
    parser.add_argument("--scatter-size", type=float, default=12.0)
    parser.add_argument("--scatter-alpha", type=float, default=0.7)
    parser.add_argument("--spatial-deviation", type=float, default=30.0)
    parser.add_argument("--spatial-margin", type=float, default=100.0)
    parser.add_argument("--label-fontsize", type=float, default=6.0)
    parser.add_argument("--overwrite", action="store_true")
    return parser


def _fill_sample_defaults(args: argparse.Namespace) -> argparse.Namespace:
    """Apply Local-config sample paths when CLI omitted them."""
    if args.tree_dir is None:
        args.tree_dir = TREE_DIR
    if args.cdr123_joined_file is None:
        args.cdr123_joined_file = CDR123_JOINED_FILE
    if args.tissue_hires_image is None:
        args.tissue_hires_image = TISSUE_HIRES_IMAGE
    if args.scalefactors_json is None:
        args.scalefactors_json = SCALEFACTORS_JSON
    return args


def plot_clone_family_tree(args: argparse.Namespace) -> Path:
    clone_family = args.clone_family
    tree_json = args.tree_json or (args.tree_dir / f"{clone_family}.tree.json")
    output_file = args.output_file or (args.tree_dir / f"{clone_family}.pdf")

    if not tree_json.exists():
        raise FileNotFoundError(f"Tree JSON not found: {tree_json}")
    if output_file.exists() and not args.overwrite:
        print(f"Output already exists, skipping: {output_file}")
        return output_file

    with open(tree_json, encoding="utf-8") as handle:
        data = json.load(handle)
    user_tree = json_graph.node_link_graph(data)

    cdr123_df = pd.read_csv(args.cdr123_joined_file, sep="\t", index_col=0)
    filtered_cdr123_df = load_filtered_cdr123_with_sequence_ids(
        args.cdr123_joined_file,
        args.fr2_constant_reference_file,
        args.cdr_germline_reference_file,
        min_n_unique_sequence=args.min_n_unique_sequence,
        min_n_sequence=args.min_n_sequence,
    )

    image = Image.open(args.tissue_hires_image)
    scale_factor = load_scale_factor(args.scalefactors_json)

    color_cmap = plt.cm.RdYlBu_r
    pos = {node: user_tree.nodes[node]["pos"] for node in user_tree.nodes()}
    min_pos = min(pos[node][1] for node in user_tree.nodes())

    options = {
        "with_labels": False,
        "alpha": 1,
        "node_color": [color_cmap(pos[node][1] / min_pos) for node in user_tree.nodes()],
        "cmap": color_cmap,
        "node_size": args.node_size,
        "node_shape": "s",
        "vmin": 0,
        "vmax": 1,
        "arrowstyle": "-|>",
        "arrowsize": 4,
        "width": 1,
    }

    clone_cdr123_df = cdr123_df[cdr123_df.clone_family == clone_family].copy()
    seq_map = (
        filtered_cdr123_df[filtered_cdr123_df.clone_family == clone_family][
            ["full_seq", "sequence_id"]
        ]
        .set_index("full_seq")["sequence_id"]
    )
    clone_cdr123_df["sequence_id"] = clone_cdr123_df["full_seq"].map(seq_map)

    _, axes = plt.subplots(1, 2, figsize=(args.figsize_width, args.figsize_height))
    axes[0].imshow(image)

    random_dev = np.random.multivariate_normal(
        mean=[0, 0],
        cov=[[args.spatial_deviation**2, 0], [0, args.spatial_deviation**2]],
        size=len(clone_cdr123_df),
    )
    colors = clone_cdr123_df["sequence_id"].map(
        lambda x: color_cmap(pos[f"SEQ{int(x)}"][1] / min_pos)
        if pd.notna(x) and f"SEQ{int(x)}" in pos
        else "black"
    )
    sns.scatterplot(
        x=clone_cdr123_df["pxl_col_in_fullres"] * scale_factor + random_dev[:, 0],
        y=clone_cdr123_df["pxl_row_in_fullres"] * scale_factor + random_dev[:, 1],
        c=colors,
        ax=axes[0],
        s=args.scatter_size,
        alpha=args.scatter_alpha,
        edgecolor="black",
        legend=False,
    )
    axes[0].set_xticks([])
    axes[0].set_yticks([])
    axes[0].set_xlabel("")
    axes[0].set_ylabel("")
    axes[0].set_title(clone_family)

    min_x = cdr123_df["pxl_col_in_fullres"].min() * scale_factor - args.spatial_margin
    max_x = cdr123_df["pxl_col_in_fullres"].max() * scale_factor + args.spatial_margin
    min_y = cdr123_df["pxl_row_in_fullres"].min() * scale_factor - args.spatial_margin
    max_y = cdr123_df["pxl_row_in_fullres"].max() * scale_factor + args.spatial_margin
    axes[0].set_xlim(min_x, max_x)
    axes[0].set_ylim(min_y, max_y)

    nx.draw(user_tree, pos, **options, ax=axes[1])
    for node in user_tree.nodes():
        axes[1].text(
            pos[node][0],
            pos[node][1] + 0.4,
            node.lstrip("SEQ"),
            ha="right",
            va="center",
            fontsize=args.label_fontsize,
        )

    plt.rcParams["pdf.fonttype"] = 42
    ensure_dir(output_file.parent)
    plt.savefig(output_file, dpi=args.dpi, bbox_inches="tight")
    plt.close()
    print(f"Saved plot to {output_file}")
    return output_file


def main() -> None:
    plot_clone_family_tree(_fill_sample_defaults(build_parser().parse_args()))


if __name__ == "__main__":
    main()
