#!/usr/bin/env python3
"""Microbiome FISH validation pipeline."""

from __future__ import annotations

from importlib import import_module

import argparse
import json
import os
from pathlib import Path

import numpy as np

_mod_5_microbiome_validation = import_module("5_microbiome_validation")
compute_affine_from_landmarks = _mod_5_microbiome_validation.compute_affine_from_landmarks
compute_ssim_validation = _mod_5_microbiome_validation.compute_ssim_validation
ensure_dir = _mod_5_microbiome_validation.ensure_dir
load_contaminant_reference = _mod_5_microbiome_validation.load_contaminant_reference
load_fish_table = _mod_5_microbiome_validation.load_fish_table
load_microbiome_genus = _mod_5_microbiome_validation.load_microbiome_genus
transform_fish_boxes = _mod_5_microbiome_validation.transform_fish_boxes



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

    align = sub.add_parser("align-fish", help="Affine-transform FISH coordinates to spatial space.")
    align.add_argument("--fish-file", type=Path, required=True)
    align.add_argument("--landmarks-json", type=Path, required=True)
    align.add_argument("--output-file", type=Path, required=True)

    validate = sub.add_parser("validate", help="Compute SSIM between FISH and microbiome grids.")
    validate.add_argument("--fish-file", type=Path, required=True)
    validate.add_argument("--micro-file", type=Path, required=True)
    validate.add_argument("--tax-ref", type=Path, required=True)
    validate.add_argument("--scale-factor", type=float, default=1.0)
    validate.add_argument("--output-file", type=Path, required=True)
    validate.add_argument("--npz-output", type=Path, required=True)
    validate.add_argument("--n-permutations", type=int, default=100)

    ref = sub.add_parser("load-contaminants", help="Load positive-control contaminant table.")
    ref.add_argument("--reference-file", type=Path, required=True)
    ref.add_argument("--output-file", type=Path, required=True)
    return parser


def main() -> None:
    SAMPLE_PREFIX = "libHDXL3E11"
    FISH_FILE = _resolve('1_hd_ffpe/13_PD1/data/FISH-Object.csv')
    CONTAMINANT_REF = _resolve('1_hd_ffpe/13_PD1/data/aay9189_TableS2.xlsx')
    SILVA_TAX = _resolve('spatial_pipeline/data/kraken_bac_fungi/kraken_silva/data/tax_slv_ssu_138.1.txt')
    SCALE_SIZE = 1
    FISH_CY3_CLIP = 20
    X_SCALE_FACTOR = 0.9

    args = _resolve_arg_paths(build_parser().parse_args())

    if args.step == "align-fish":
        fish_df = load_fish_table(args.fish_file)
        with open(args.landmarks_json, encoding="utf-8") as handle:
            landmarks = json.load(handle)
        transform = compute_affine_from_landmarks(
            np.array(landmarks["src"]),
            np.array(landmarks["dst"]),
            x_scale_factor=X_SCALE_FACTOR,
        )
        aligned = transform_fish_boxes(fish_df, transform)
        aligned.to_csv(args.output_file, index=False)
    elif args.step == "validate":
        fish_df = load_fish_table(args.fish_file)
        genus_df = load_microbiome_genus(args.micro_file, args.tax_ref, scale_factor=args.scale_factor)
        result = compute_ssim_validation(
            fish_df,
            genus_df,
            scale_size=SCALE_SIZE,
            n_permutations=args.n_permutations,
        )
        summary = {k: result[k] for k in ("ssim", "p_value", "pearson_r")}
        with open(args.output_file, "w", encoding="utf-8") as handle:
            json.dump(summary, handle, indent=2)
        np.savez(
            args.npz_output,
            ssim=result["ssim"],
            p_value=result["p_value"],
            pearson_r=result["pearson_r"],
            permuted_ssim=np.array(result["permuted_ssim"]),
            fish_matrix=result["fish_matrix"],
            micro_matrix=result["micro_matrix"],
        )
    elif args.step == "load-contaminants":
        ref_df = load_contaminant_reference(args.reference_file)
        ref_df.to_csv(args.output_file, sep="\t", index=False)

    _ = (SAMPLE_PREFIX, FISH_FILE, CONTAMINANT_REF, SILVA_TAX, FISH_CY3_CLIP, ensure_dir)


if __name__ == "__main__":
    main()
