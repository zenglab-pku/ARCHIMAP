#!/usr/bin/env python3
"""XL spatial analysis pipeline.
"""

from __future__ import annotations

from importlib import import_module

import argparse
import os
from pathlib import Path

import pandas as pd

_mod_2_xl_spatial = import_module("2_xl_spatial")
add_germline_and_full_seq = _mod_2_xl_spatial.add_germline_and_full_seq
aggregate_dice_stats = _mod_2_xl_spatial.aggregate_dice_stats
aggregate_segmentation_across_samples = _mod_2_xl_spatial.aggregate_segmentation_across_samples
assign_depth_tertiles = _mod_2_xl_spatial.assign_depth_tertiles
compute_cdr_dice_per_sample = _mod_2_xl_spatial.compute_cdr_dice_per_sample
compute_chain_dice_per_sample = _mod_2_xl_spatial.compute_chain_dice_per_sample
compute_lineage_spatial_distances = _mod_2_xl_spatial.compute_lineage_spatial_distances
compute_segmentation_metrics = _mod_2_xl_spatial.compute_segmentation_metrics
ensure_dir = _mod_2_xl_spatial.ensure_dir
export_cdr12_from_xcr = _mod_2_xl_spatial.export_cdr12_from_xcr
filter_clone_families_for_lineage = _mod_2_xl_spatial.filter_clone_families_for_lineage
load_cdr_table = _mod_2_xl_spatial.load_cdr_table
load_clustered_h5ad = _mod_2_xl_spatial.load_clustered_h5ad
load_microbiome_spatial = _mod_2_xl_spatial.load_microbiome_spatial
map_barcodes = _mod_2_xl_spatial.map_barcodes
top_genera = _mod_2_xl_spatial.top_genera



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

    export = sub.add_parser("export-cdr12", help="Export CDR1/CDR2 tables from xCR spatial.")
    export.add_argument("--xcr-file", type=Path, required=True)
    export.add_argument("--cdr1-output", type=Path, required=True)
    export.add_argument("--cdr2-output", type=Path, required=True)

    dice = sub.add_parser("benchmark-cdr", help="Compute CDR Dice overlap across samples.")
    dice.add_argument("--sample-config-tsv", type=Path, required=True)
    dice.add_argument("--output-file", type=Path, required=True)
    dice.add_argument("--stats-output", type=Path, required=True)

    seg = sub.add_parser("segmentation", help="Compute cell-segment vs 8um bin metrics.")
    seg.add_argument("--sample-config-tsv", type=Path, required=True)
    seg.add_argument("--output-file", type=Path, required=True)

    micro = sub.add_parser("microbiome", help="Load and filter genus-level microbiome table.")
    micro.add_argument("--micro-file", type=Path, required=True)
    micro.add_argument("--tax-ref", type=Path, required=True)
    micro.add_argument("--output-file", type=Path, required=True)

    lineage = sub.add_parser("lineage-distance", help="Compute lineage depth vs spatial distance.")
    lineage.add_argument("--cdr123-file", type=Path, required=True)
    lineage.add_argument("--tree-dir", type=Path, required=True)
    lineage.add_argument("--fr2-ref", type=Path, required=True)
    lineage.add_argument("--cdr-ref", type=Path, required=True)
    lineage.add_argument("--output-file", type=Path, required=True)
    lineage.add_argument("--top-n", type=int, default=500)
    return parser


def _load_sample_configs(path: Path) -> list[dict]:
    df = pd.read_csv(path, sep="\t")
    return df.to_dict(orient="records")


def main() -> None:
    XL_SAMPLES = [
        "libHDXL001E11",
        "libHDXL002E12",
        "libHDXL003E11",
        "libHDXL004E12",
    ]
    SPATIAL_PIPELINE_ROOT = _resolve('spatial_pipeline')
    FIGURES_DIR = _resolve('1_hd_ffpe/14_XL/figures')
    TEMP_DIR = _resolve('1_hd_ffpe/14_XL/_temp')
    TREE_DIR = _resolve('1_hd_ffpe/14_XL/tree')
    FR2_REF = _resolve('spatial_pipeline/scripts/sequences.txt')
    CDR_REF = _resolve('spatial_pipeline/scripts/sequences_cdr.txt')
    SILVA_TAX = _resolve('spatial_pipeline/data/kraken_bac_fungi/kraken_silva/data/tax_slv_ssu_138.1.txt')
    CLUSTERED_H5 = _resolve('1_hd_ffpe/14_XL/h5_files/XL-merge_clustered_15.h5')
    TLS_SAMPLE = "H2-8ZTVNGT-A1"

    args = _resolve_arg_paths(build_parser().parse_args())
    ensure_dir(FIGURES_DIR)
    ensure_dir(TEMP_DIR)

    if args.step == "export-cdr12":
        xcr_df = pd.read_csv(args.xcr_file, sep="\t", index_col=0)
        export_cdr12_from_xcr(xcr_df, args.cdr1_output, args.cdr2_output)
    elif args.step == "benchmark-cdr":
        configs = _load_sample_configs(args.sample_config_tsv)
        dice_df = compute_cdr_dice_per_sample(configs)
        chain_df = compute_chain_dice_per_sample(configs)
        combined = pd.concat([dice_df, chain_df], ignore_index=True)
        combined.to_csv(args.output_file, sep="\t", index=False)
        aggregate_dice_stats(combined).to_csv(args.stats_output, sep="\t", index=False)
    elif args.step == "segmentation":
        configs = _load_sample_configs(args.sample_config_tsv)
        sample_metrics: dict[str, dict] = {}
        for cfg in configs:
            clone_df = load_cdr_table(cfg["clone_path"])
            mapping = pd.read_parquet(cfg["barcode_mapping"])
            clone_df = map_barcodes(clone_df, mapping)
            sample_metrics[cfg["sample"]] = compute_segmentation_metrics(clone_df)
        agg = aggregate_segmentation_across_samples(sample_metrics)
        agg.to_csv(args.output_file, sep="\t", index=False)
    elif args.step == "microbiome":
        genus_df = load_microbiome_spatial(args.micro_file, args.tax_ref)
        genus_df.to_csv(args.output_file, sep="\t", index=False)
    elif args.step == "lineage-distance":
        cdr123_df = pd.read_csv(args.cdr123_file, sep="\t", index_col=0)
        cdr123_df = add_germline_and_full_seq(cdr123_df, args.fr2_ref, args.cdr_ref)
        filtered = filter_clone_families_for_lineage(cdr123_df)
        dist_df = compute_lineage_spatial_distances(filtered, args.tree_dir, top_n=args.top_n)
        dist_df = assign_depth_tertiles(dist_df)
        dist_df.to_csv(args.output_file, sep="\t", index=False)

    _ = (XL_SAMPLES, SPATIAL_PIPELINE_ROOT, TREE_DIR, FR2_REF, CDR_REF, SILVA_TAX, CLUSTERED_H5, TLS_SAMPLE, top_genera)


if __name__ == "__main__":
    main()
