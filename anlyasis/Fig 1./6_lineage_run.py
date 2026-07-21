#!/usr/bin/env python3
"""BCR clone-family lineage pipeline.

This script runs the non-plotting stages of the lineage workflow:

1. ``consensus``  – assemble per-clone CDR3 consensus sequences
2. ``family``     – cluster clones into clone families by CDR3 similarity
3. ``cdr12``      – extract and clean CDR1/CDR2 alignments with spatial barcodes
4. ``join``       – join CDR1/CDR2/CDR3 into a single CDR123 table
5. ``align``      – write per-family FASTA files and run clustalo
6. ``tree``       – build parsimony trees for clone families

For plotting a specific clone family tree, use ``plot_clone_family_tree.py``.
"""

from __future__ import annotations

from importlib import import_module

import argparse
import os
from pathlib import Path

_mod_6_lineage = import_module("6_lineage")
run_cdr12_extraction = _mod_6_lineage.run_cdr12_extraction
run_cdr123_join = _mod_6_lineage.run_cdr123_join
run_cdr3_consensus = _mod_6_lineage.run_cdr3_consensus
run_clone_family_alignment = _mod_6_lineage.run_clone_family_alignment
run_clone_family_clustering = _mod_6_lineage.run_clone_family_clustering
run_tree_construction = _mod_6_lineage.run_tree_construction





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
            # Heuristic: VisiumHD / archimap / data/hd live under external mount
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
TREE_DATA_DIR = _resolve("4_TLS/42_pancancer/421_tree/data")
CDR3_CLONE_FILE = TREE_DATA_DIR / f"{SAMPLE}.redo.bcr.clone.tsv"
CONSENSUS_FILE = TREE_DATA_DIR / f"{SAMPLE}.redo.bcr.clone.assemble.tsv"
FAMILY_FILE = TREE_DATA_DIR / f"{SAMPLE}.redo.bcr.clone.family.tsv"
ALIGNMENT_FILES = [
    TREE_DATA_DIR / f"{SAMPLE}_1.alignments.tsv",
    TREE_DATA_DIR / f"{SAMPLE}.alignments.tsv",
]
SPATIAL_FILE = TREE_DATA_DIR / f"{SAMPLE}.xcr.spatial.tsv"
BARCODE_MAPPING_FILE = _resolve(
    f"data/hd/tls/out/{SAMPLE}/outs/barcode_mappings.parquet",
    root=EXTERNAL_DATA_ROOT,
)
READ_BARCODE_FILE = TREE_DATA_DIR / f"{SAMPLE}.xcr.barcode.tsv"
CDR1_OUTPUT_FILE = TREE_DATA_DIR / f"{SAMPLE}.redo.bcr.cdr1.tsv"
CDR2_OUTPUT_FILE = TREE_DATA_DIR / f"{SAMPLE}.redo.bcr.cdr2.tsv"
CDR1_CLEAN_FILE = TREE_DATA_DIR / f"{SAMPLE}.redo.bcr.cdr1.cleaned.tsv"
CDR2_CLEAN_FILE = TREE_DATA_DIR / f"{SAMPLE}.redo.bcr.cdr2.cleaned.tsv"
CDR12_CONCAT_FILE = TREE_DATA_DIR / f"cdr12_{SAMPLE}_concat.tsv"
CDR123_JOINED_FILE = TREE_DATA_DIR / f"cdr123_{SAMPLE}_concat.tsv"
FASTA_DIR = _resolve(f"4_TLS/42_pancancer/421_tree/fasta/{SAMPLE}")
TREE_OUTPUT_DIR = _resolve(f"1_hd_ffpe/14_XL/tree/{TREE_SAMPLE}")
FR2_CONSTANT_REFERENCE_FILE = _resolve("spatial_pipeline/scripts/sequences.txt")
CDR_GERMLINE_REFERENCE_FILE = _resolve("spatial_pipeline/scripts/sequences_cdr.txt")


def _add_consensus_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--cdr3-clone-file",
        type=Path,
        default=None,
        help="Input clone table with CDR3 alignments.",
    )
    parser.add_argument(
        "--output-file",
        type=Path,
        default=None,
        help="Output assembled CDR3 consensus table.",
    )
    parser.add_argument("--min-max-freq", type=float, default=0.5)
    parser.add_argument("--max-gap-freq", type=float, default=0.5)
    parser.add_argument("--confident-alignment-weight", type=float, default=10.0)
    parser.add_argument("--n-workers", type=int, default=16)
    parser.add_argument("--plot-hist", action="store_true", help="Save clone-length histogram.")
    parser.add_argument(
        "--plot-output",
        type=Path,
        default=SCRIPT_DIR / "clone_length_hist.png",
        help="Histogram output path when --plot-hist is set.",
    )


def _add_family_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--consensus-file", type=Path, default=None)
    parser.add_argument("--cdr3-clone-file", type=Path, default=None)
    parser.add_argument("--output-file", type=Path, default=None)
    parser.add_argument("--multiprocess-threshold", type=int, default=300)
    parser.add_argument("--alignment-n-workers", type=int, default=16)
    parser.add_argument("--process-bar", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--clone-family-threshold", type=float, default=0.8)


def _add_cdr12_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--alignment-files", type=Path, nargs="+", default=None)
    parser.add_argument("--spatial-file", type=Path, default=None)
    parser.add_argument("--barcode-mapping-file", type=Path, default=None)
    parser.add_argument("--read-barcode-file", type=Path, default=None)
    parser.add_argument("--cdr1-output-file", type=Path, default=None)
    parser.add_argument("--cdr2-output-file", type=Path, default=None)
    parser.add_argument("--cdr1-clean-file", type=Path, default=None)
    parser.add_argument("--cdr2-clean-file", type=Path, default=None)
    parser.add_argument("--cdr3-family-file", type=Path, default=None)


def _add_join_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--cdr1-clean-file", type=Path, default=None)
    parser.add_argument("--cdr2-clean-file", type=Path, default=None)
    parser.add_argument("--cdr3-family-file", type=Path, default=None)
    parser.add_argument("--cdr12-concat-file", type=Path, default=None)
    parser.add_argument("--output-file", type=Path, default=None)
    parser.add_argument("--resolution", default="barcode_016um")
    parser.add_argument("--perform-kneighbor-join", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--kneighbor-join-distance", type=float, default=30.0)


def _add_align_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--cdr123-joined-file", type=Path, default=None)
    parser.add_argument("--fasta-dir", type=Path, default=None)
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
    parser.add_argument("--clustalo-n-cpu", type=int, default=3)
    parser.add_argument("--clustalo-n-workers", type=int, default=12)
    parser.add_argument("--clustalo-env", default="bcr", help="Mamba/conda env for clustalo.")
    parser.add_argument("--plot-qc", action="store_true")
    parser.add_argument(
        "--plot-output",
        type=Path,
        default=SCRIPT_DIR / "clone_size_vs_max_frac.png",
    )


def _add_tree_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--fasta-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--max-alignment-sequences", type=int, default=500)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--clone-family",
        default=None,
        help="Build tree for one clone family only. If omitted, process all .aln files.",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    subparsers = parser.add_subparsers(dest="step", required=True)

    consensus = subparsers.add_parser("consensus", help="Assemble per-clone CDR3 consensus.")
    _add_consensus_args(consensus)

    family = subparsers.add_parser("family", help="Cluster clones into clone families.")
    _add_family_args(family)

    cdr12 = subparsers.add_parser("cdr12", help="Extract and clean CDR1/CDR2 tables.")
    _add_cdr12_args(cdr12)

    join = subparsers.add_parser("join", help="Join CDR1/CDR2/CDR3 into CDR123 table.")
    _add_join_args(join)

    align = subparsers.add_parser("align", help="Write FASTA files and run clustalo.")
    _add_align_args(align)

    tree = subparsers.add_parser("tree", help="Build parsimony trees from alignments.")
    _add_tree_args(tree)

    return parser


def _fill_sample_defaults(args: argparse.Namespace) -> argparse.Namespace:
    """Apply Local-config sample paths when CLI omitted them."""
    defaults = {
        "cdr3_clone_file": CDR3_CLONE_FILE,
        "consensus_file": CONSENSUS_FILE,
        "alignment_files": list(ALIGNMENT_FILES),
        "spatial_file": SPATIAL_FILE,
        "barcode_mapping_file": BARCODE_MAPPING_FILE,
        "read_barcode_file": READ_BARCODE_FILE,
        "cdr1_output_file": CDR1_OUTPUT_FILE,
        "cdr2_output_file": CDR2_OUTPUT_FILE,
        "cdr1_clean_file": CDR1_CLEAN_FILE,
        "cdr2_clean_file": CDR2_CLEAN_FILE,
        "cdr3_family_file": FAMILY_FILE,
        "cdr12_concat_file": CDR12_CONCAT_FILE,
        "cdr123_joined_file": CDR123_JOINED_FILE,
        "fasta_dir": FASTA_DIR,
        "output_dir": TREE_OUTPUT_DIR,
    }
    for attr, value in defaults.items():
        if hasattr(args, attr) and getattr(args, attr) is None:
            setattr(args, attr, value)
    # consensus/family/join use --output-file for different artifacts
    if hasattr(args, "output_file") and args.output_file is None:
        if args.step == "consensus":
            args.output_file = CONSENSUS_FILE
        elif args.step == "family":
            args.output_file = FAMILY_FILE
        elif args.step == "join":
            args.output_file = CDR123_JOINED_FILE
    return args


def main() -> None:
    args = _resolve_arg_paths(_fill_sample_defaults(build_parser().parse_args()))

    if args.step == "consensus":
        run_cdr3_consensus(
            args.cdr3_clone_file,
            args.output_file,
            min_max_freq=args.min_max_freq,
            max_gap_freq=args.max_gap_freq,
            confident_alignment_weight=args.confident_alignment_weight,
            n_workers=args.n_workers,
            plot_hist=args.plot_hist,
            plot_output=args.plot_output,
        )
    elif args.step == "family":
        run_clone_family_clustering(
            args.consensus_file,
            args.cdr3_clone_file,
            args.output_file,
            multiprocess_threshold=args.multiprocess_threshold,
            alignment_n_workers=args.alignment_n_workers,
            process_bar=args.process_bar,
            clone_family_threshold=args.clone_family_threshold,
        )
    elif args.step == "cdr12":
        run_cdr12_extraction(
            args.alignment_files,
            args.spatial_file,
            args.barcode_mapping_file,
            args.read_barcode_file,
            args.cdr1_output_file,
            args.cdr2_output_file,
            args.cdr1_clean_file,
            args.cdr2_clean_file,
            args.cdr3_family_file,
        )
    elif args.step == "join":
        run_cdr123_join(
            args.cdr1_clean_file,
            args.cdr2_clean_file,
            args.cdr3_family_file,
            args.cdr12_concat_file,
            args.output_file,
            resolution=args.resolution,
            perform_kneighbor_join=args.perform_kneighbor_join,
            kneighbor_join_distance=args.kneighbor_join_distance,
        )
    elif args.step == "align":
        run_clone_family_alignment(
            args.cdr123_joined_file,
            args.fasta_dir,
            args.fr2_constant_reference_file,
            args.cdr_germline_reference_file,
            min_n_unique_sequence=args.min_n_unique_sequence,
            min_n_sequence=args.min_n_sequence,
            clustalo_n_cpu=args.clustalo_n_cpu,
            clustalo_n_workers=args.clustalo_n_workers,
            clustalo_env=args.clustalo_env,
            plot_qc=args.plot_qc,
            plot_output=args.plot_output,
        )
    elif args.step == "tree":
        built = run_tree_construction(
            args.fasta_dir,
            args.output_dir,
            max_alignment_sequences=args.max_alignment_sequences,
            overwrite=args.overwrite,
            clone_family=args.clone_family,
        )
        print(f"Built {len(built)} tree(s): {', '.join(built)}")


if __name__ == "__main__":
    main()
