"""Plotting helpers for TLS hierarchy Figure 2 panels."""

from __future__ import annotations

from importlib import import_module

import colorsys
from typing import Any

import geopandas as gpd
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
import seaborn as sns
from PIL import Image
from scipy.cluster.hierarchy import linkage, leaves_list
from scipy.stats import chi2_contingency
from shapely.geometry import MultiPolygon, Point, Polygon

_mod_1_tls_hierarchy = import_module("1_tls_hierarchy")
AGG_LABEL_COLORS = _mod_1_tls_hierarchy.AGG_LABEL_COLORS
CLUSTER_NAME_MAP = _mod_1_tls_hierarchy.CLUSTER_NAME_MAP


DEFAULT_CLUSTER_PALETTE = {
    0: "cadetblue",
    1: "#FFFF99",
    2: "#00CC99",
    3: "#008080",
    4: "#990066",
    5: "#DFC57B",
    6: "#FF9999",
    7: "#990000",
    8: "#3366CC",
    9: "#0D5886",
}


def desaturate(hex_color: str, factor: float = 0.5) -> str:
    """Return a desaturated hex color."""
    color = mcolors.to_hex(hex_color).lstrip("#")
    if len(color) == 3:
        color = "".join(ch * 2 for ch in color)
    rgb = tuple(int(color[i : i + 2], 16) for i in (0, 2, 4))
    r, g, b = [value / 255.0 for value in rgb]
    h, lightness, s = colorsys.rgb_to_hls(r, g, b)
    r2, g2, b2 = colorsys.hls_to_rgb(h, lightness, s * factor)
    return "#{:02x}{:02x}{:02x}".format(int(r2 * 255), int(g2 * 255), int(b2 * 255))


def get_cluster_palette(*, desaturate_rate: float = 0.7) -> dict[int, str]:
    """Return the standard spatial-cluster palette."""
    return {
        cluster_id: desaturate(color, desaturate_rate)
        for cluster_id, color in DEFAULT_CLUSTER_PALETTE.items()
    }


def plot_spatial_scatter(
    obs_df: pd.DataFrame,
    *,
    hue_col: str = "cluster",
    palette: dict[Any, str] | None = None,
    scale_factor: float = 1.0,
    image: Image.Image | None = None,
    point_size: float = 3.0,
    alpha: float = 1.0,
    show_legend: bool = True,
    draw_boundary: bool = True,
    ax: plt.Axes | None = None,
    x_col: str = "pxl_col_in_fullres",
    y_col: str = "pxl_row_in_fullres",
    title: str = "",
) -> plt.Axes:
    """Spatial scatter of Visium bins colored by a categorical column."""
    palette = palette or get_cluster_palette()
    created_fig = ax is None
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 7))

    min_x = obs_df[x_col].min() * scale_factor
    max_x = obs_df[x_col].max() * scale_factor
    min_y = obs_df[y_col].min() * scale_factor
    max_y = obs_df[y_col].max() * scale_factor

    if image is not None:
        ax.imshow(image)

    sns.scatterplot(
        x=obs_df[x_col] * scale_factor,
        y=obs_df[y_col] * scale_factor,
        s=point_size,
        palette=palette,
        edgecolor="none",
        hue=obs_df[hue_col].tolist(),
        alpha=alpha,
        ax=ax,
        legend=show_legend,
    )

    if show_legend:
        ax.legend(
            bbox_to_anchor=(1, 1),
            loc="upper left",
            borderaxespad=0,
            frameon=False,
            title="",
            markerscale=5,
        )

    if draw_boundary:
        ax.plot([min_x, max_x], [min_y, min_y], "--", linewidth=2, color="black")
        ax.plot([min_x, max_x], [max_y, max_y], "--", linewidth=2, color="black")
        ax.plot([min_x, min_x], [min_y, max_y], "--", linewidth=2, color="black")
        ax.plot([max_x, max_x], [min_y, max_y], "--", linewidth=2, color="black")
        ax.set_xlim(min_x - 100, max_x + 100)
        ax.set_ylim(min_y - 100, max_y + 100)

    sns.despine(left=True, bottom=True)
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.set_title(title)
    if created_fig:
        plt.tight_layout()
    return ax


def plot_spatial_tls_overlay(
    obs_df: pd.DataFrame,
    tls_polys: gpd.GeoDataFrame,
    *,
    scale_factor: float,
    palette: dict[Any, str] | None = None,
    highlight_idx: int = 1,
    output_path: str | None = None,
    dpi: int = 300,
) -> plt.Axes:
    """Spatial scatter with TLS polygon outlines overlaid on cluster-colored bins."""
    palette = palette or get_cluster_palette()
    _, ax = plt.subplots(figsize=(10, 10))
    plot_spatial_scatter(
        obs_df,
        palette=palette,
        scale_factor=scale_factor,
        point_size=5,
        alpha=0.8,
        show_legend=False,
        draw_boundary=False,
        ax=ax,
    )

    min_x = obs_df["pxl_col_in_fullres"].min() * scale_factor
    max_x = obs_df["pxl_col_in_fullres"].max() * scale_factor
    min_y = obs_df["pxl_row_in_fullres"].min() * scale_factor
    max_y = obs_df["pxl_row_in_fullres"].max() * scale_factor

    for idx, row in tls_polys.iterrows():
        poly = row.geometry.buffer(-2 if idx == highlight_idx else -10)
        if isinstance(poly, MultiPolygon):
            poly = max(poly.geoms, key=lambda geom: geom.area)
        facecolor = "navy" if idx == highlight_idx else "black"
        ax.fill(*poly.exterior.xy, alpha=0.4, fc=facecolor, ec="none")
        ax.plot(*poly.exterior.xy, c=facecolor, linewidth=2)

    ax.set_aspect("equal")
    ax.set_xlim(min_x, max_x)
    ax.set_ylim(min_y, max_y)
    ax.set_xticks([])
    ax.set_yticks([])
    plt.tight_layout()
    if output_path:
        plt.savefig(output_path, dpi=dpi, bbox_inches="tight")
    return ax


def plot_infiltration_quadrants(
    fdata: sc.AnnData,
    plot_data: pd.DataFrame,
    *,
    image: Image.Image,
    scale_factor: float,
    cluster_to_label: dict[int, str],
    palette: dict[Any, str] | None = None,
    output_path: str | None = None,
) -> plt.Figure:
    """Four-panel spatial map of clone infiltration labels."""
    palette = palette or get_cluster_palette()
    colors = {i: plt.cm.get_cmap("tab20b", 7)(i) for i in range(1, 7)}
    size_dict = {
        "Tumor infiltrating": 12,
        "Lymphoid structure": 7,
        "Mucosal response": 5,
        "Tumor border": 2,
    }
    min_x = fdata.obs["pxl_col_in_fullres"].min() * scale_factor
    max_x = fdata.obs["pxl_col_in_fullres"].max() * scale_factor
    min_y = fdata.obs["pxl_row_in_fullres"].min() * scale_factor
    max_y = fdata.obs["pxl_row_in_fullres"].max() * scale_factor

    fig, axes = plt.subplots(1, len(cluster_to_label), figsize=(25, 6))
    if len(cluster_to_label) == 1:
        axes = [axes]

    for i, (cluster_id, label) in enumerate(cluster_to_label.items()):
        ax = axes[i]
        ax.imshow(image, alpha=0.5)
        sns.scatterplot(
            x=fdata.obs["pxl_col_in_fullres"] * scale_factor,
            y=fdata.obs["pxl_row_in_fullres"] * scale_factor,
            s=1,
            palette=palette,
            edgecolor="none",
            hue=fdata.obs["cluster"].tolist(),
            alpha=0.2,
            ax=ax,
        )
        subset = plot_data[plot_data["clone_label"] == label]
        sns.scatterplot(
            x=subset["pxl_col_in_fullres_shifted"] * scale_factor,
            y=subset["pxl_row_in_fullres_shifted"] * scale_factor,
            s=size_dict.get(label, 5),
            marker="s",
            color=colors[i + 1],
            edgecolor="black",
            linewidth=0.1,
            legend=False,
            alpha=1,
            ax=ax,
        )
        ax.set_title(label, fontweight="bold")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.plot([min_x, max_x], [min_y, min_y], "--", linewidth=2, color="black")
        ax.plot([min_x, max_x], [max_y, max_y], "--", linewidth=2, color="black")
        ax.plot([min_x, min_x], [min_y, max_y], "--", linewidth=2, color="black")
        ax.plot([max_x, max_x], [min_y, max_y], "--", linewidth=2, color="black")
        ax.set_xlim(min_x - 100, max_x + 100)
        ax.set_ylim(min_y - 100, max_y + 100)

    sns.despine(left=True, bottom=True)
    plt.tight_layout()
    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches="tight")
    return fig


def plot_proportion_boxplot(
    merged_df: pd.DataFrame,
    sample: str,
    *,
    palette: dict[str, str] | None = None,
    output_path: str | None = None,
) -> plt.Axes:
    """Boxplot of clone proportions across spatial clusters for one sample."""
    palette = palette or {str(k): v for k, v in DEFAULT_CLUSTER_PALETTE.items()}
    cluster_cols = [str(i) for i in range(10) if str(i) in merged_df.columns or i in merged_df.columns]
    if not cluster_cols:
        cluster_cols = merged_df.columns[:10].tolist()
    sample_df = merged_df[merged_df["sample"] == sample]
    means = sample_df[cluster_cols].mean(axis=0)
    sorted_cols = means.sort_values(ascending=False).index.tolist()
    cluster_count_df = sample_df[sorted_cols].melt()

    _, ax = plt.subplots(figsize=(4, 3))
    sns.boxplot(
        cluster_count_df,
        x="variable",
        y="value",
        hue="variable",
        legend=False,
        palette=palette,
        fliersize=1,
        order=sorted_cols,
        hue_order=sorted_cols,
        ax=ax,
    )
    sns.despine()
    ax.set_ylabel("BCR proportion in each cluster\n(across clones)")
    ax.set_xlabel("")
    plt.tight_layout()
    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches="tight")
    return ax


def plot_proportion_clustermap(
    merged_df: pd.DataFrame,
    *,
    sample: str | None = None,
    cluster_name_map: dict[int, str] | None = None,
    output_path: str | None = None,
) -> Any:
    """Clustermap of clone cluster proportions with infiltration annotations."""
    cluster_name_map = cluster_name_map or CLUSTER_NAME_MAP
    subset = merged_df if sample is None else merged_df[merged_df["sample"] == sample]
    proportion_df_clustered = subset.iloc[:, :-3].reset_index(drop=True).copy()
    proportion_df_clustered["cluster_label"] = subset["agg_label"].tolist()
    proportion_df_clustered.columns = [
        cluster_name_map[int(col)] if col != "cluster_label" else col
        for col in proportion_df_clustered.columns
    ]

    ordered_indices: list[int] = []
    for label in sorted(proportion_df_clustered["cluster_label"].unique()):
        subdf = proportion_df_clustered[
            proportion_df_clustered["cluster_label"] == label
        ].drop(columns=["cluster_label"])
        if len(subdf) == 1:
            ordered_indices.extend(subdf.index.tolist())
        else:
            z_sub = linkage(subdf.fillna(0), method="ward")
            ordered_indices.extend(subdf.index[leaves_list(z_sub)].tolist())
    ordered_indices = ordered_indices[::-1]
    proportion_df_ordered = proportion_df_clustered.loc[ordered_indices].iloc[:, :-1]

    sample_list = subset.reset_index(drop=True).loc[ordered_indices, "sample"].tolist()
    unique_samples = sorted(set(sample_list))
    sample_palette = sns.color_palette("tab20b", n_colors=len(unique_samples) * 3)
    sample_color_dict = {s: c for s, c in zip(unique_samples, sample_palette[::3])}
    row_colors_df = pd.DataFrame(
        {
            "Sample": [sample_color_dict[s] for s in sample_list],
            "Cluster": [
                AGG_LABEL_COLORS.get(label, "gray")
                for label in proportion_df_clustered.loc[ordered_indices]["cluster_label"]
            ],
        },
        index=proportion_df_ordered.index,
    )

    grid = sns.clustermap(
        proportion_df_ordered,
        figsize=(3, 10),
        vmax=1,
        cmap="magma",
        yticklabels=False,
        row_cluster=False,
        col_cluster=True,
        row_colors=row_colors_df,
        cbar_kws={"shrink": 0.1},
        dendrogram_ratio=1e-10,
        cbar_pos=(1, 0.6, 0.05, 0.1),
    )
    grid.ax_heatmap.set_ylabel("Clones", fontweight="bold")
    if output_path:
        grid.savefig(output_path, dpi=300, bbox_inches="tight")
    return grid


def plot_tls_distance_boxplot(
    plot_df: pd.DataFrame,
    *,
    output_path: str | None = None,
) -> plt.Axes:
    """Boxplot of TLS distance to tumor by maturity status."""
    maturity_palette = {"Mature": "coral", "Immature": "skyblue"}
    plt.rcParams["figure.dpi"] = 120
    fig, ax = plt.subplots(figsize=(3, 4))
    sns.boxplot(
        data=plot_df,
        x="Maturity",
        y="Distance",
        hue="Maturity",
        palette=maturity_palette,
        ax=ax,
        dodge=False,
        legend=False,
    )
    ax.set_ylabel("Distance\n(mm)")
    ax.set_xlabel("")
    sns.despine()
    plt.tight_layout()
    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches="tight")
    return ax


def plot_tls_destination_barplot(
    all_tls_counts_df: pd.DataFrame,
    *,
    mature_tls: set[str],
    normalize: bool = True,
    output_path: str | None = None,
) -> plt.Axes:
    """Stacked barplot of clone-label composition in mature vs immature TLS."""
    grouped_df = all_tls_counts_df.copy()
    grouped_df["TLS_group"] = [
        "Mature" if tls in mature_tls else "Immature" for tls in grouped_df.index
    ]
    grouped_bar_df = grouped_df.groupby("TLS_group").sum()
    plot_df = (
        grouped_bar_df.div(grouped_bar_df.sum(axis=1), axis=0)
        if normalize
        else grouped_bar_df
    )
    if "Tumor infiltrating" in grouped_bar_df.columns:
        sorted_index = (
            grouped_bar_df["Tumor infiltrating"].sort_values(ascending=False).index
        )
    else:
        sorted_index = grouped_bar_df.index

    tls_label_colors = {
        "Tumor infiltrating": "indianred",
        "Mucosal response": "cadetblue",
        "Fibroblast": "khaki",
        "Tumor border": "tan",
    }
    default_colors = [
        "mediumslateblue",
        "limegreen",
        "lightblue",
        "orchid",
        "gold",
        "coral",
        "teal",
        "crimson",
    ]
    bar_colors = [
        tls_label_colors.get(label, default_colors[i % len(default_colors)])
        for i, label in enumerate(grouped_bar_df.columns)
    ]

    fig, ax = plt.subplots(figsize=(max(6, 0.3 * len(plot_df)), 4))
    plot_df.loc[sorted_index].plot(
        kind="bar",
        stacked=True,
        color=bar_colors,
        width=0.9,
        ax=ax,
        alpha=0.9,
    )
    ax.legend(title="Clone Label", bbox_to_anchor=(1.05, 1), loc="upper left", frameon=False)
    ax.set_ylabel("Proportion" if normalize else "Count")
    ax.set_xlabel("")
    sns.despine()

    if normalize and {"Tumor infiltrating", "Mucosal response", "Tumor border"}.issubset(
        grouped_bar_df.columns
    ):
        chi_df = [
            [
                grouped_bar_df.loc["Mature", "Tumor infiltrating"],
                grouped_bar_df.loc["Mature", ["Mucosal response", "Tumor border"]].sum(),
            ],
            [
                grouped_bar_df.loc["Immature", "Tumor infiltrating"],
                grouped_bar_df.loc["Immature", ["Mucosal response", "Tumor border"]].sum(),
            ],
        ]
        _, pval, _, _ = chi2_contingency(chi_df)
        if pval < 0.05 and len(sorted_index) >= 2:
            xticks_locs = np.arange(len(sorted_index))
            y_min, y_max = ax.get_ylim()
            bar_y = y_min - 0.05 * (y_max - y_min)
            ax.plot(
                [xticks_locs[0], xticks_locs[1]],
                [bar_y, bar_y],
                color="k",
                lw=1.5,
                clip_on=False,
            )
            ax.text(
                (xticks_locs[0] + xticks_locs[1]) / 2,
                bar_y - 0.01,
                "*",
                ha="center",
                va="top",
                fontsize=16,
            )
            ax.set_ylim(y_min - 0.10 * (y_max - y_min), y_max)

    plt.tight_layout()
    if output_path:
        plt.rcParams["pdf.fonttype"] = 42
        plt.savefig(output_path, dpi=72, bbox_inches="tight")
    return ax


def plot_max_tls_clustermap(
    clone_tls_proportion_df: pd.DataFrame,
    max_tls: pd.Series,
    *,
    n_tls: int = 7,
    output_path: str | None = None,
) -> Any:
    """Clustermap of per-clone TLS proportions colored by max TLS assignment."""
    row_colors = max_tls.map(
        {f"TLS_{i}": plt.cm.tab20b(i * 2) for i in range(1, n_tls + 1)}
    )
    grid = sns.clustermap(
        clone_tls_proportion_df,
        method="average",
        metric="cosine",
        cmap="magma",
        row_cluster=True,
        col_cluster=False,
        dendrogram_ratio=1e-10,
        cbar_pos=(0.7, 0.6, 0.05, 0.1),
        cbar_kws={"shrink": 0.5},
        figsize=(3, 6),
        vmax=1,
        row_colors=row_colors,
    )
    grid.ax_heatmap.set_yticks([])
    grid.ax_heatmap.set_xticks(
        np.arange(0, n_tls) + 0.5,
        [f"TLS_{i}" for i in range(1, n_tls + 1)],
        rotation=45,
        ha="right",
    )
    for i in range(1, n_tls + 1):
        grid.ax_row_dendrogram.bar(
            0, 0, color=plt.cm.tab20b(i * 2), label=f"TLS_{i}", linewidth=0
        )
    grid.ax_row_dendrogram.legend(
        title="Max TLS", bbox_to_anchor=(1.3, 1), loc="upper right", frameon=False
    )
    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches="tight")
    return grid


def plot_tls_pie_grid(
    plot_data: pd.DataFrame,
    tls_polys: gpd.GeoDataFrame,
    max_tls: pd.Series,
    *,
    sample: str,
    scale_factor: float,
    output_path: str | None = None,
) -> plt.Figure:
    """Pie-chart grid showing max-TLS assignment fractions within each TLS."""
    import matplotlib.patches as mpatches

    polygons = [Polygon(poly) for poly in tls_polys.geometry.tolist()]
    tls_names = [f"{sample}_TLS_{i + 1}" for i in range(len(polygons))]
    palette = sns.color_palette("tab20b", n_colors=max(len(polygons), 7))
    tls_color_map = dict(zip(tls_names, palette))

    pie_data: list[tuple[dict[str, float], str]] = []
    for i, tls_poly in enumerate(polygons, start=1):
        xs = plot_data["pxl_col_in_fullres_shifted"] * scale_factor
        ys = plot_data["pxl_row_in_fullres_shifted"] * scale_factor
        inside = [tls_poly.contains(Point(x, y)) for x, y in zip(xs, ys)]
        plot_data_in_tls = plot_data.loc[inside].copy()
        plot_data_in_tls["assigned_tls"] = plot_data_in_tls["clone"].map(
            lambda clone: f"{sample}_{clone}"
        ).map(max_tls)
        target_tls_col = f"{sample}_TLS_{i}"
        count_within = (plot_data_in_tls["assigned_tls"] == target_tls_col).sum()
        other_counts = plot_data_in_tls.loc[
            plot_data_in_tls["assigned_tls"] != target_tls_col, "assigned_tls"
        ].value_counts()
        total = count_within + other_counts.sum()
        percentages = {"within": count_within / total * 100 if total else 0.0}
        percentages.update((other_counts / total * 100).to_dict() if total else {})
        pie_data.append((percentages, target_tls_col))

    fig, axs = plt.subplots(1, len(polygons), figsize=(3 * len(polygons), 3))
    if len(polygons) == 1:
        axs = [axs]
    for i, (percentages, target_tls_col) in enumerate(pie_data):
        labels, data, colors = [], [], []
        labels.append(
            f'{target_tls_col.split("_")[-1]} assigned\n{percentages.get("within", 0):.1f}%'
        )
        data.append(percentages.get("within", 0))
        colors.append(tls_color_map[target_tls_col])
        for tls_label, pct in percentages.items():
            if tls_label == "within":
                continue
            labels.append("")
            colors.append(tls_color_map.get(tls_label, "lightgray"))
            data.append(pct)
        axs[i].pie(
            data,
            labels=labels,
            colors=colors,
            startangle=90,
            counterclock=False,
            wedgeprops={"edgecolor": "black", "linewidth": 0.5},
        )
        axs[i].set_title(f"TLS {i + 1}")

    legend_handles = [
        mpatches.Patch(color=color, label=f'TLS {name.split("_")[-1]}')
        for name, color in tls_color_map.items()
    ]
    plt.legend(handles=legend_handles, bbox_to_anchor=(1.02, 1), loc="upper left")
    plt.suptitle(f"max_tls assignment fractions ({sample})")
    plt.tight_layout()
    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches="tight")
    return fig
