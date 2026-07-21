#!/usr/bin/env python3
"""RCTD deconvolution pipeline for HD Visium spatial data."""

from __future__ import annotations

from importlib import import_module

import argparse
import os
from pathlib import Path

import pandas as pd

_mod_3_rctd = import_module("3_rctd")
assign_rctd_first_type = _mod_3_rctd.assign_rctd_first_type
attach_rctd_to_segmentations = _mod_3_rctd.attach_rctd_to_segmentations
filter_segmentations_roi = _mod_3_rctd.filter_segmentations_roi
load_config = _mod_3_rctd.load_config
load_scaled_segmentations = _mod_3_rctd.load_scaled_segmentations
prepare_rctd_demo = _mod_3_rctd.prepare_rctd_demo
run_rctd_rscript = _mod_3_rctd.run_rctd_rscript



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

    export = sub.add_parser("export", help="Export RCTD input matrices from config.")
    export.add_argument("--config", type=Path, required=True)

    run = sub.add_parser("run", help="Run RCTD via R wrapper.")
    run.add_argument("--input-dir", type=Path, required=True)
    run.add_argument("--prefix", required=True)
    run.add_argument("--max-cores", type=int, default=4)
    run.add_argument("--doublet-mode", default="doublet")
    run.add_argument("--r-script", type=Path, default=None)

    annotate = sub.add_parser("annotate", help="Attach RCTD weights to segmentations.")
    annotate.add_argument("--config", type=Path, required=True)
    annotate.add_argument("--weights-file", type=Path, required=True)
    annotate.add_argument("--output-file", type=Path, required=True)
    return parser


def main() -> None:
    CONFIG_PATH = _resolve('1_hd_ffpe/14_XL/F_rctd_config.yaml')
    OUTPUT_DIR = _resolve('1_hd_ffpe/14_XL/rctd_output')
    DEMO_DIR = _resolve('1_hd_ffpe/14_XL/rctd_demo')
    PREFIX = "tls_roi_plasma"
    MAX_CORES = 4
    DOUBLET_MODE = "doublet"
    R_SCRIPT = Path(__file__).with_name("3_rctd_run.R")

    args = _resolve_arg_paths(build_parser().parse_args())

    if args.step == "export":
        cfg = load_config(args.config)
        spatial, ref, paths = prepare_rctd_demo(cfg)
        print(f"Exported RCTD inputs for {spatial.n_obs} spots, {ref.n_obs} reference cells")
        for key, path in paths.items():
            print(f"  {key}: {path}")
    elif args.step == "run":
        weights_path = run_rctd_rscript(
            args.input_dir,
            args.prefix,
            max_cores=args.max_cores,
            doublet_mode=args.doublet_mode,
            script_path=args.r_script or R_SCRIPT,
        )
        print(f"RCTD weights: {weights_path}")
    elif args.step == "annotate":
        cfg = load_config(args.config)
        segments = load_scaled_segmentations(cfg)
        segments = filter_segmentations_roi(segments, cfg)
        weights = pd.read_csv(args.weights_file, index_col=0)
        first_type, max_weight = assign_rctd_first_type(
            weights, plasma_min=cfg["rctd"].get("plasma_call_threshold")
        )
        segments["rctd_first_type"] = segments["cell_id"].map(first_type)
        segments["rctd_max_weight"] = segments["cell_id"].map(max_weight)
        segments.to_file(args.output_file, driver="GeoJSON")
        print(f"Annotated segmentations: {args.output_file}")

    _ = (CONFIG_PATH, OUTPUT_DIR, DEMO_DIR, PREFIX, MAX_CORES, DOUBLET_MODE, attach_rctd_to_segmentations)


if __name__ == "__main__":
    main()
