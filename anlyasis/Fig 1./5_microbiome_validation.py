"""Shared helpers for microbiome FISH validation.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from skimage.metrics import structural_similarity as ssim


def ensure_dir(path: str | Path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def load_contaminant_reference(path: str | Path) -> pd.DataFrame:
    return pd.read_excel(path)


def load_fish_table(path: str | Path) -> pd.DataFrame:
    fish_df = pd.read_csv(path)
    keep_cols = ["XMin", "XMax", "YMin", "YMax", "Cy3 Copies", "Cy3 Avg Intensity"]
    fish_df = fish_df[[c for c in keep_cols if c in fish_df.columns]].copy()
    if "Cy3 Copies" in fish_df.columns:
        fish_df = fish_df[fish_df["Cy3 Copies"] > 0].copy()
    return fish_df


def compute_affine_from_landmarks(
    src: np.ndarray,
    dst: np.ndarray,
    *,
    x_scale_factor: float = 0.9,
) -> dict[str, float]:
    src_vec = np.array([src[0] - src[1], src[0] - src[1]])
    dst_vec = np.array([dst[0] - dst[1], dst[0] - dst[1]])
    scale_x = (dst_vec[:, 0] / src_vec[:, 0]).mean() * x_scale_factor
    scale_y = (dst_vec[:, 1] / src_vec[:, 1]).mean()
    offset_x = dst[0, 0] - scale_x * src[0, 0]
    offset_y = dst[0, 1] - scale_y * src[0, 1]
    return {"scale_x": float(scale_x), "scale_y": float(scale_y), "offset_x": float(offset_x), "offset_y": float(offset_y)}


def transform_fish_boxes(fish_df: pd.DataFrame, transform: dict[str, float]) -> pd.DataFrame:
    out = fish_df.copy()
    for col, axis in (("XMin", "x"), ("XMax", "x"), ("YMin", "y"), ("YMax", "y")):
        scale = transform[f"scale_{axis}"]
        offset = transform[f"offset_{axis}"]
        out[col] = out[col] * scale + offset
    out["x_center"] = (out["XMin"] + out["XMax"]) / 2
    out["y_center"] = (out["YMin"] + out["YMax"]) / 2
    return out


def load_microbiome_genus(
    micro_path: str | Path,
    tax_ref_path: str | Path,
    *,
    scale_factor: float = 1.0,
) -> pd.DataFrame:
    spatial_df = pd.read_csv(micro_path, sep="\t")
    spatial_df = spatial_df[spatial_df["barcode"].notna()].copy()
    if "is_mapped" in spatial_df.columns:
        spatial_df = spatial_df[spatial_df["is_mapped"] == "C"].copy()
    spatial_df = spatial_df.drop_duplicates(subset=["barcode", "umi", "tax"])
    tax_df = pd.read_csv(tax_ref_path, sep="\t", header=None, names=["tax", "Name", "type"])
    spatial_df = spatial_df.merge(tax_df, on="tax", how="left")
    spatial_df = spatial_df[spatial_df["type"] == "genus"].copy()
    spatial_df = spatial_df[~spatial_df["Name"].astype(str).str.contains("uncultured", case=False, na=False)]
    spatial_df["x"] = spatial_df["pxl_col_in_fullres"] * scale_factor
    spatial_df["y"] = spatial_df["pxl_row_in_fullres"] * scale_factor
    return spatial_df


def build_density_matrix(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    value_col: str | None = None,
    *,
    scale_size: int = 1,
) -> tuple[np.ndarray, tuple[int, int]]:
    x = (df[x_col] / scale_size).astype(int)
    y = (df[y_col] / scale_size).astype(int)
    x = x - x.min()
    y = y - y.min()
    shape = (x.max() + 1, y.max() + 1)
    matrix = np.zeros(shape, dtype=float)
    if value_col is None:
        for xi, yi in zip(x, y):
            matrix[xi, yi] += 1
    else:
        for xi, yi, val in zip(x, y, df[value_col]):
            matrix[xi, yi] += val
    return matrix, shape


def crop_to_common_shape(mat_a: np.ndarray, mat_b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    min_x = min(mat_a.shape[0], mat_b.shape[0])
    min_y = min(mat_a.shape[1], mat_b.shape[1])
    return mat_a[:min_x, :min_y], mat_b[:min_x, :min_y]


def compute_ssim_validation(
    fish_df: pd.DataFrame,
    genus_df: pd.DataFrame,
    *,
    scale_size: int = 1,
    n_permutations: int = 100,
    seed: int = 0,
) -> dict[str, Any]:
    fish_matrix, _ = build_density_matrix(
        fish_df, "x_center", "y_center", "Cy3 Copies", scale_size=scale_size
    )
    micro_matrix, _ = build_density_matrix(genus_df, "x", "y", scale_size=scale_size)
    fish_matrix, micro_matrix = crop_to_common_shape(fish_matrix, micro_matrix)
    observed = float(ssim(fish_matrix, micro_matrix, data_range=max(fish_matrix.max(), micro_matrix.max(), 1)))
    rng = np.random.default_rng(seed)
    micro_flat = micro_matrix.ravel()
    permuted = []
    for _ in range(n_permutations):
        shuffled = rng.permutation(micro_flat).reshape(micro_matrix.shape)
        permuted.append(float(ssim(fish_matrix, shuffled, data_range=max(fish_matrix.max(), shuffled.max(), 1))))
    p_value = float(np.mean(np.array(permuted) >= observed))
    pearson_r = float(np.corrcoef(fish_matrix.ravel(), micro_matrix.ravel())[0, 1])
    return {
        "ssim": observed,
        "p_value": p_value,
        "pearson_r": pearson_r,
        "permuted_ssim": permuted,
        "fish_matrix": fish_matrix,
        "micro_matrix": micro_matrix,
    }
