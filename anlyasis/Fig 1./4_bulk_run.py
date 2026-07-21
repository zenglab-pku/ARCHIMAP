#!/usr/bin/env python3
"""Bulk vs spatial TCR/BCR concordance pipeline."""

from __future__ import annotations

from importlib import import_module

import argparse
import os
from pathlib import Path

import pandas as pd

_mod_4_bulk = import_module("4_bulk")
assemble_consensus_by_clone = _mod_4_bulk.assemble_consensus_by_clone
build_usage_table = _mod_4_bulk.build_usage_table
compute_concordance = _mod_4_bulk.compute_concordance
ensure_dir = _mod_4_bulk.ensure_dir
load_bulk_tcr = _mod_4_bulk.load_bulk_tcr
load_spatial_tcr = _mod_4_bulk.load_spatial_tcr
normalize_usage = _mod_4_bulk.normalize_usage
threshold_sweep_metrics = _mod_4_bulk.threshold_sweep_metrics
trim_after_last_n = _mod_4_bulk.trim_after_last_n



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



def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="step", required=True)

    consensus = sub.add_parser("consensus", help="Assemble per-clone consensus sequences.")
    consensus.add_argument("--input-file", type=Path, required=True)
    consensus.add_argument("--output-file", type=Path, required=True)
    consensus.add_argument("--clone-col", default="clone_id")
    consensus.add_argument("--seq-col", default="nSeqImputedCDR3")

    compare = sub.add_parser("compare", help="Compare bulk vs spatial usage.")
    compare.add_argument("--bulk-file", type=Path, required=True)
    compare.add_argument("--spatial-file", type=Path, required=True)
    compare.add_argument("--output-file", type=Path, required=True)
    compare.add_argument("--stats-output", type=Path, required=True)

    sweep = sub.add_parser("threshold-sweep", help="Sweep CDR3 length thresholds.")
    sweep.add_argument("--bulk-file", type=Path, required=True)
    sweep.add_argument("--spatial-file", type=Path, required=True)
    sweep.add_argument("--output-file", type=Path, required=True)
    return parser


def main() -> None:
    BULK_SAMPLES = ["TXF", "XY", "LHS", "LXL"]
    SPATIAL_LIB_MAP = {
        "TXF": "libXL001E11",
        "XY": "libXL002E12",
        "LHS": "libHDXL3E11",
        "LXL": "libHDXL4E12",
    }
    ARCHIMAP_BULK_ROOT = _resolve('archimap/bulk/HD-XL', root=EXTERNAL_DATA_ROOT)
    SPATIAL_TEMP_ROOT = _resolve('0_preprocess/_temp')
    TCR_MAX_LEN = 75
    THRESHOLD_RANGE = range(5, 30, 3)

    args = _resolve_arg_paths(build_parser().parse_args())

    if args.step == "consensus":
        df = pd.read_csv(args.input_file, sep="\t")
        if "consensus_seq" not in df.columns and args.seq_col in df.columns:
            df["consensus_seq"] = df[args.seq_col].map(trim_after_last_n)
        consensus = assemble_consensus_by_clone(df, clone_col=args.clone_col, seq_col="consensus_seq")
        consensus.to_csv(args.output_file, sep="\t", index=False)
    elif args.step == "compare":
        bulk_df = pd.read_csv(args.bulk_file, sep="\t")
        spatial_df = load_spatial_tcr(args.spatial_file, max_len=TCR_MAX_LEN)
        if "consensus_seq" not in bulk_df.columns:
            bulk_df = assemble_consensus_by_clone(bulk_df)
        if "consensus_seq" not in spatial_df.columns:
            spatial_df = assemble_consensus_by_clone(spatial_df)
        table = build_usage_table(bulk_df, spatial_df)
        table = normalize_usage(table).reset_index(names="consensus_seq")
        table.to_csv(args.output_file, sep="\t", index=False)
        pd.DataFrame([compute_concordance(build_usage_table(bulk_df, spatial_df))]).to_csv(
            args.stats_output, sep="\t", index=False
        )
    elif args.step == "threshold-sweep":
        bulk_df = pd.read_csv(args.bulk_file, sep="\t")
        spatial_df = load_spatial_tcr(args.spatial_file, max_len=TCR_MAX_LEN)
        if "consensus_seq" not in bulk_df.columns:
            bulk_df = assemble_consensus_by_clone(bulk_df)
        if "consensus_seq" not in spatial_df.columns:
            spatial_df = assemble_consensus_by_clone(spatial_df)
        sweep_df = threshold_sweep_metrics(bulk_df, spatial_df)
        sweep_df.to_csv(args.output_file, sep="\t", index=False)

    _ = (BULK_SAMPLES, SPATIAL_LIB_MAP, ARCHIMAP_BULK_ROOT, SPATIAL_TEMP_ROOT, THRESHOLD_RANGE, load_bulk_tcr, ensure_dir)


if __name__ == "__main__":
    main()
