#!/usr/bin/env python3
"""WES CNV/SNV analysis pipeline."""

from __future__ import annotations

from importlib import import_module

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd

_mod_2_wes = import_module("2_wes")
build_cnv_matrix = _mod_2_wes.build_cnv_matrix
contrast_cd38_minus_cd37 = _mod_2_wes.contrast_cd38_minus_cd37
ensure_dir = _mod_2_wes.ensure_dir
find_top_bins = _mod_2_wes.find_top_bins
load_gene_positions = _mod_2_wes.load_gene_positions
load_go_enrichr_table = _mod_2_wes.load_go_enrichr_table
load_sequenza_bed = _mod_2_wes.load_sequenza_bed
load_snv_table = _mod_2_wes.load_snv_table
wilcoxon_paired_cd37_cd38 = _mod_2_wes.wilcoxon_paired_cd37_cd38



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



def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="step", required=True)

    cnv = sub.add_parser("cnv-matrix", help="Build CNV bin matrix from Sequenza BED files.")
    cnv.add_argument("--bed-files", type=Path, nargs="+", required=True)
    cnv.add_argument("--gene-positions", type=Path, required=True)
    cnv.add_argument("--output-file", type=Path, required=True)
    cnv.add_argument("--bin-size", type=int, default=1_000_000)

    contrast = sub.add_parser("contrast", help="Compute CD38−CD37 CNV contrast.")
    contrast.add_argument("--matrix-file", type=Path, required=True)
    contrast.add_argument("--output-file", type=Path, required=True)
    contrast.add_argument("--top-bins-output", type=Path, required=True)

    stats = sub.add_parser("cnv-stats", help="Wilcoxon test on CNV event counts.")
    stats.add_argument("--bed-files", type=Path, nargs="+", required=True)
    stats.add_argument("--output-file", type=Path, required=True)

    go = sub.add_parser("load-go", help="Load Enrichr GO export for plotting.")
    go.add_argument("--go-file", type=Path, required=True)
    go.add_argument("--output-file", type=Path, required=True)
    return parser


def main() -> None:
    BIN_SIZE = 1_000_000
    CD37_INDICES = [0, 2, 4, 6, 8, 10]
    CD38_INDICES = [1, 3, 5, 7, 9, 11]
    GENE_POS = _resolve('spatial_pipeline/scripts/geneEx-h38_human_genes_pos.txt')
    WES_DATA_DIR = _resolve('1_hd_ffpe/11_B_lymphoma/data')
    FIG_DIR = _resolve('1_hd_ffpe/11_B_lymphoma/figure')

    args = _resolve_arg_paths(build_parser().parse_args())
    ensure_dir(FIG_DIR)

    if args.step == "cnv-matrix":
        gene_order = load_gene_positions(args.gene_positions)
        matrix, idx_to_chr = build_cnv_matrix(args.bed_files, gene_order, bin_size=args.bin_size)
        pd.DataFrame(matrix).to_csv(args.output_file, sep="\t", index=False)
        pd.Series(idx_to_chr).to_csv(args.output_file.with_suffix(".chr_map.tsv"), sep="\t", header=False)
    elif args.step == "contrast":
        matrix = pd.read_csv(args.matrix_file, sep="\t").to_numpy()
        contrast = contrast_cd38_minus_cd37(matrix, cd37_indices=CD37_INDICES, cd38_indices=CD38_INDICES)
        contrast.to_csv(args.output_file, sep="\t", header=True)
        find_top_bins(contrast).to_csv(args.top_bins_output, sep="\t", index=False)
    elif args.step == "cnv-stats":
        cd37_counts = [len(load_sequenza_bed(p)) for i, p in enumerate(args.bed_files) if i % 2 == 0]
        cd38_counts = [len(load_sequenza_bed(p)) for i, p in enumerate(args.bed_files) if i % 2 == 1]
        pval = wilcoxon_paired_cd37_cd38(np.array(cd37_counts), np.array(cd38_counts))
        pd.DataFrame({"p_value": [pval]}).to_csv(args.output_file, sep="\t", index=False)
    elif args.step == "load-go":
        go_df = load_go_enrichr_table(args.go_file)
        go_df.to_csv(args.output_file, sep="\t", index=False)

    _ = (BIN_SIZE, GENE_POS, WES_DATA_DIR, load_snv_table)


if __name__ == "__main__":
    main()
