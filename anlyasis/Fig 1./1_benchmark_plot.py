"""Plotting helpers for TBCR benchmarking figures.
"""

from __future__ import annotations

from importlib import import_module

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
import seaborn as sns
from matplotlib_venn import venn2
from PIL import Image, ImageEnhance, ImageFile

_mod_1_benchmark = import_module("1_benchmark")
significance_marker = _mod_1_benchmark.significance_marker


ImageFile.LOAD_TRUNCATED_IMAGES = True
Image.MAX_IMAGE_PIXELS = None


def _save_or_show(fig: plt.Figure, output_file: str | Path | None, *, dpi: int = 300) -> None:
    if output_file:
        fig.savefig(output_file, dpi=dpi, bbox_inches="tight")
        plt.close(fig)
    else:
        plt.show()


def _apply_pdf_fonttype() -> None:
    plt.rcParams["pdf.fonttype"] = 42


def plot_chain_overlap_bar(
    overlap_df: pd.DataFrame,
    output_file: str | Path | None = None,
) -> plt.Figure:
    """Bar/strip plot of Dice coefficients for IGH+IGKL and TRA+TRB chain overlap."""
    plt.rcParams["figure.dpi"] = 300
    fig, ax = plt.subplots(figsize=(2, 4))
    sns.barplot(
        y="dice",
        x="chain",
        data=overlap_df,
        hue="chain",
        palette=["blue", "red"],
        width=0.8,
        ax=ax,
        legend=False,
    )
    sns.stripplot(y="dice", x="chain", data=overlap_df, color="black", ax=ax)
    ax.set_ylabel("Dice coefficient")
    ax.set_xlabel("")
    ax.set_xticks([0, 1], ["IGH+IGKL", "TRA+TRB"])
    sns.despine(ax=ax)
    _apply_pdf_fonttype()
    _save_or_show(fig, output_file)
    return fig


def plot_chain_venn(
    set_a: set,
    set_b: set,
    labels: tuple[str, str],
    title: str,
    output_file: str | Path | None = None,
) -> plt.Figure:
    """Venn diagram of spatial bin overlap between two receptor chains."""
    fig, ax = plt.subplots(figsize=(4, 4))
    venn2([set_a, set_b], set_labels=labels, ax=ax)
    ax.set_title(title)
    _apply_pdf_fonttype()
    _save_or_show(fig, output_file)
    return fig


def plot_gene_umi_scatter(
    gene_df: pd.DataFrame,
    stats: dict[str, float],
    output_file: str | Path | None = None,
) -> plt.Figure:
    """Log-log scatter of per-gene UMI totals with vs without TBCR plus regression line."""
    fig, ax = plt.subplots(figsize=(5, 5))
    sns.scatterplot(
        x=gene_df["count_with_TBCR"],
        y=gene_df["count_without_TBCR"],
        color="k",
        s=3,
        alpha=0.5,
        edgecolor="none",
        ax=ax,
    )
    x_vals = np.linspace(
        gene_df["count_with_TBCR"].min(),
        gene_df["count_with_TBCR"].max(),
        100,
    )
    y_pred = stats["slope"] * x_vals + stats["intercept"]
    ax.plot(
        x_vals,
        y_pred,
        color="red",
        linestyle="--",
        label=f"$R^2$ = {stats['r_squared']:.3f}",
    )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Count with TBCR")
    ax.set_ylabel("Count without TBCR")
    ax.set_title(
        "Count of genes with and without TBCR\n"
        f"Pearson r = {stats['pearson_corr']:.3f} (p={stats['pearson_p']:.1e})"
    )
    ax.legend()
    sns.despine(ax=ax)
    _apply_pdf_fonttype()
    _save_or_show(fig, output_file)
    return fig


def plot_gene_umi_per_bin_bar(
    qc_df: pd.DataFrame,
    saturation_rates: list[float],
    output_file: str | Path | None = None,
) -> plt.Figure:
    """Bar plot of mean genes per bin with saturation-rate annotations."""
    fig, ax = plt.subplots(figsize=(3, 5))
    ax.bar(
        qc_df["group"],
        qc_df["mean"],
        yerr=qc_df["std_error"],
        color=["red", "blue"],
        edgecolor="none",
        alpha=0.8,
        capsize=3,
    )
    ax.text(0.5, 250, "Saturation rate", ha="center", va="bottom", fontsize=12)
    for idx, (mean_val, sat_rate) in enumerate(zip(qc_df["mean"], saturation_rates)):
        ax.text(idx, mean_val + 20, f"{sat_rate:.2f}", ha="center", va="bottom", fontsize=12)
        ax.text(idx, mean_val + 5, f"{mean_val:.2f}", ha="center", va="bottom", fontsize=12)
    ax.set_xlabel("Group")
    ax.set_ylabel("Mean No. UMIs per Bin")
    sns.despine(ax=ax)
    _apply_pdf_fonttype()
    _save_or_show(fig, output_file)
    return fig


def plot_gene_umi_per_bin_hist(
    with_data: sc.AnnData,
    without_data: sc.AnnData,
    output_file: str | Path | None = None,
) -> plt.Figure:
    """Overlaid histogram of genes-per-bin for with vs without TBCR libraries."""
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.histplot(
        with_data.obs["n_genes_by_counts"],
        kde=True,
        edgecolor="none",
        label="with TBCR",
        color="red",
        ax=ax,
    )
    sns.histplot(
        without_data.obs["n_genes_by_counts"],
        kde=True,
        edgecolor="none",
        label="without TBCR",
        color="blue",
        ax=ax,
    )
    ax.set_xlabel("No. UMIs per Bin")
    ax.set_ylabel("Frequency")
    ax.set_xlim(0, 1000)
    ax.legend(bbox_to_anchor=(0.7, 1), loc="upper left", frameon=False)
    sns.despine(ax=ax)
    _apply_pdf_fonttype()
    _save_or_show(fig, output_file)
    return fig


def plot_grouped_bar_with_strip(
    values_a: list[float],
    values_b: list[float],
    labels: tuple[str, str],
    ylabel: str,
    output_file: str | Path | None = None,
    *,
    yscale: str = "log",
    ylim: tuple[float, float] | None = None,
    palette: tuple[str, str] = ("navy", "red"),
) -> plt.Figure:
    """Generic IG vs TR bar plot with strip points and standard-error bars."""
    x_vals = [0] * len(values_a) + [1] * len(values_b)
    y_vals = list(values_a) + list(values_b)
    hue_vals = [0] * len(values_a) + [1] * len(values_b)
    fig, ax = plt.subplots(figsize=(2, 3))
    sns.barplot(
        x=x_vals,
        y=y_vals,
        hue=hue_vals,
        palette=list(palette),
        legend=False,
        errorbar="se",
        ax=ax,
    )
    sns.stripplot(
        x=x_vals,
        y=y_vals,
        hue=hue_vals,
        color="black",
        s=4,
        legend=False,
        ax=ax,
    )
    ax.set_xticks([0, 1], list(labels), rotation=45, fontsize=9, ha="right")
    ax.set_ylabel(ylabel)
    ax.set_xlabel("")
    if yscale:
        ax.set_yscale(yscale)
    if ylim:
        ax.set_ylim(*ylim)
    sns.despine(ax=ax)
    fig.tight_layout()
    _apply_pdf_fonttype()
    _save_or_show(fig, output_file)
    return fig


def plot_tbcr_sidebyside_bar(
    archimap_ig: list[float],
    archimap_tr: list[float],
    vdj_ig: list[float],
    vdj_tr: list[float],
    output_file: str | Path | None = None,
) -> plt.Figure:
    """Paired bar plots comparing ARCHIMAP and SpatialVDJ UMI density (IG vs TR)."""
    fig, axs = plt.subplots(1, 2, figsize=(4, 3), sharey=True)

    barplot0 = sns.barplot(
        ax=axs[0],
        x=[0] * len(archimap_ig) + [1] * len(archimap_tr),
        y=archimap_ig + archimap_tr,
        hue=[0] * len(archimap_ig) + [1] * len(archimap_tr),
        palette=["navy", "red"],
        legend=False,
        errorbar="se",
    )
    axs[0].set_xticks([0, 1])
    axs[0].set_xticklabels(["IG", "TR"], rotation=45, fontsize=9, ha="right")
    axs[0].set_ylabel("N UMIs per square mm")
    axs[0].set_xlabel("Archimap")
    mean_ig = float(np.nanmean(archimap_ig)) if archimap_ig else 0.0
    mean_tr = float(np.nanmean(archimap_tr)) if archimap_tr else 0.0
    for rect, val in zip(barplot0.patches, [mean_ig, mean_tr]):
        axs[0].annotate(
            f"{val:.1f}",
            xy=(rect.get_x() + rect.get_width() / 2, rect.get_height()),
            xytext=(0, 2),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8,
        )

    barplot1 = sns.barplot(
        ax=axs[1],
        x=[0] * len(vdj_ig) + [1] * len(vdj_tr),
        y=vdj_ig + vdj_tr,
        hue=[0] * len(vdj_ig) + [1] * len(vdj_tr),
        palette=["navy", "red"],
        legend=False,
        errorbar="se",
    )
    axs[1].set_xticks([0, 1])
    axs[1].set_xticklabels(["LRIG", "LRTR"], rotation=45, fontsize=9, ha="right")
    axs[1].set_ylabel("")
    axs[1].set_xlabel("SpatialVDJ")
    mean_lrig = float(np.nanmean(vdj_ig)) if vdj_ig else 0.0
    mean_lrtr = float(np.nanmean(vdj_tr)) if vdj_tr else 0.0
    for rect, val in zip(barplot1.patches, [mean_lrig, mean_lrtr]):
        axs[1].annotate(
            f"{val:.1f}",
            xy=(rect.get_x() + rect.get_width() / 2, rect.get_height()),
            xytext=(0, 2),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8,
        )

    for ax in axs:
        sns.despine(ax=ax)
    fig.tight_layout()
    _apply_pdf_fonttype()
    _save_or_show(fig, output_file)
    return fig


def plot_signature_bar(
    count_df: pd.DataFrame,
    *,
    label_col: str = "expression_label",
    value_col: str = "n_receptor",
    p_value: float,
    x_labels: tuple[str, str] = ("High", "Low"),
    palette: dict[str, str] | None = None,
    output_file: str | Path | None = None,
) -> plt.Figure:
    """Bar plot of receptor UMIs in high vs low signature-expression bins with significance."""
    if palette is None:
        palette = {"High": "red", "Low": "blue"}
    fig, ax = plt.subplots(figsize=(3, 5))
    sns.barplot(
        x=count_df[label_col],
        y=count_df[value_col],
        hue=count_df[label_col],
        palette=palette,
        errorbar="se",
        ax=ax,
        legend=False,
    )
    sig_marker = significance_marker(p_value)
    y_pos = float(np.quantile(count_df[value_col], 0.95))
    ax.text(0.5, y_pos, sig_marker, ha="center", va="bottom", fontsize=10)
    ax.set_xticks(range(len(x_labels)), x_labels)
    sns.despine(ax=ax)
    _apply_pdf_fonttype()
    _save_or_show(fig, output_file)
    return fig


def plot_rescue_per_clone_barh(
    rescue_df: pd.DataFrame,
    title: str,
    output_file: str | Path | None = None,
) -> plt.Figure:
    """Horizontal stacked bar chart of unrescued vs rescued UMIs per clone."""
    fig, ax = plt.subplots(figsize=(7, 2))
    plot_df = rescue_df.T
    plot_df.plot(
        kind="barh",
        stacked=True,
        ax=ax,
        colormap="bone",
        edgecolor="black",
        linewidth=0.2,
        width=0.8,
        alpha=0.8,
        legend=False,
    )
    ax.set_xlabel("UMI counts")
    ax.set_ylabel("")
    ax.set_title(title)
    ax.set_yticks([0, 1], ["Unrescued", "Rescued"])
    sns.despine(ax=ax)
    fig.tight_layout()
    _apply_pdf_fonttype()
    _save_or_show(fig, output_file)
    return fig


def plot_rescue_by_sample_bar(
    rescue_df: pd.DataFrame,
    output_file: str | Path | None = None,
) -> plt.Figure:
    """Bar/strip plot of paired unrescued vs rescued totals across samples."""
    fig, ax = plt.subplots(figsize=(3, 5))
    sns.barplot(
        data=rescue_df,
        y="count",
        x="type",
        errorbar="se",
        palette=["blue", "red"],
        ax=ax,
    )
    sns.stripplot(
        data=rescue_df,
        y="count",
        x="type",
        dodge=False,
        jitter=0,
        color="black",
        ax=ax,
    )
    unrescued = rescue_df[rescue_df.type == "unrescued"]["count"].tolist()
    rescued = rescue_df[rescue_df.type == "rescued"]["count"].tolist()
    for i, (u_val, r_val) in enumerate(zip(unrescued, rescued)):
        ax.plot([0, 1], [u_val, r_val], color="gray", linestyle="-", linewidth=1, alpha=0.6, zorder=5)
    ax.set_yscale("log")
    sns.despine(ax=ax)
    _apply_pdf_fonttype()
    _save_or_show(fig, output_file)
    return fig


def plot_umi_barcode_ratio_bar(
    ratio_df: pd.DataFrame,
    output_file: str | Path | None = None,
) -> plt.Figure:
    """Bar/strip plot of UMI-per-barcode ratios for IG, TR, and GEX."""
    fig, ax = plt.subplots(figsize=(3, 3))
    sns.barplot(x="Type", y="Ratio", data=ratio_df, ax=ax, palette="Set2")
    sns.stripplot(
        x="Type",
        y="Ratio",
        data=ratio_df,
        color="black",
        size=1,
        jitter=True,
        alpha=1,
        ax=ax,
    )
    ax.set_yscale("log")
    ax.set_ylabel("UMI / Barcode Ratio")
    ax.set_xlabel("")
    ax.tick_params(axis="x", rotation=45)
    sns.despine(ax=ax)
    fig.tight_layout()
    _apply_pdf_fonttype()
    _save_or_show(fig, output_file)
    return fig


def plot_spatial_he_categorical(
    image_path: str | Path,
    spatial_df: pd.DataFrame,
    *,
    scale_factor: float,
    hue_col: str = "clustergroup",
    in_tissue_col: str = "in_tissue",
    brightness: float = 1.5,
    output_file: str | Path | None = None,
) -> plt.Figure:
    """H&E overlay with categorical cluster labels (representative SpatialVDJ spatial map)."""
    image = Image.open(image_path)
    image = ImageEnhance.Brightness(image).enhance(brightness)
    tissue = spatial_df[spatial_df[in_tissue_col] == 1]
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.imshow(image, alpha=1)
    sns.scatterplot(
        x=tissue["pxl_col_in_fullres"] * scale_factor,
        y=tissue["pxl_row_in_fullres"] * scale_factor,
        hue=tissue[hue_col],
        s=10,
        palette="turbo",
        alpha=0.8,
        edgecolor="none",
        ax=ax,
    )
    ax.legend(title="Cluster", fontsize=10, frameon=False, bbox_to_anchor=(1.05, 1))
    ax.set_xlim(
        spatial_df["pxl_col_in_fullres"].min() * scale_factor - 10,
        spatial_df["pxl_col_in_fullres"].max() * scale_factor + 10,
    )
    ax.set_ylim(
        spatial_df["pxl_row_in_fullres"].min() * scale_factor - 10,
        spatial_df["pxl_row_in_fullres"].max() * scale_factor + 10,
    )
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.invert_yaxis()
    _apply_pdf_fonttype()
    _save_or_show(fig, output_file)
    return fig


def plot_spatial_he_continuous(
    image_path: str | Path,
    scatter_df: pd.DataFrame,
    *,
    scale_factor: float,
    row_col: str = "pxl_row_in_fullres_shifted",
    col_col: str = "pxl_col_in_fullres_shifted",
    value_col: str = "n_umi",
    title: str = "",
    vmax: float = 40.0,
    brightness: float = 1.5,
    output_file: str | Path | None = None,
) -> plt.Figure:
    """H&E overlay with continuous clone UMI counts (representative ARCHIMAP spatial map)."""
    image = Image.open(image_path)
    image = ImageEnhance.Brightness(image).enhance(brightness)
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.imshow(image, alpha=0.6)
    sc_obj = ax.scatter(
        scatter_df[col_col] * scale_factor,
        scatter_df[row_col] * scale_factor,
        c=scatter_df[value_col],
        s=(scatter_df[value_col].clip(1, 2) - 1) * 3,
        cmap="viridis",
        vmax=vmax,
        edgecolor="none",
        alpha=1,
    )
    ax.set_xlim(
        scatter_df[col_col].min() * scale_factor,
        scatter_df[col_col].max() * scale_factor,
    )
    ax.set_ylim(
        scatter_df[row_col].min() * scale_factor,
        scatter_df[row_col].max() * scale_factor,
    )
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.invert_yaxis()
    ax.set_title(title)
    plt.colorbar(sc_obj, ax=ax, fraction=0.046, pad=0.04, shrink=0.7)
    _apply_pdf_fonttype()
    _save_or_show(fig, output_file)
    return fig


def plot_barcode_resolution_comparison(
    bcr_counts: list[int],
    tcr_counts: list[int],
    output_file: str | Path | None = None,
) -> plt.Figure:
    """Bar plot of unique barcodes with UMIs at 2/8/40 µm for BCR and TCR."""
    x = [0, 1, 2, 0, 1, 2]
    hue = [0] * len(bcr_counts) + [1] * len(tcr_counts)
    y_vals = list(bcr_counts) + list(tcr_counts)
    fig, ax = plt.subplots(figsize=(3, 3))
    sns.barplot(x=x, y=y_vals, hue=hue, palette=["navy", "maroon"], legend=False, ax=ax)
    sns.stripplot(x=x, y=y_vals, hue=hue, color="black", s=4, legend=False, ax=ax)
    ax.set_xticks([0, 1, 2, 2.5, 3, 4, 5])
    ax.set_xticklabels(
        ["BCR_2um", "BCR_8um", "BCR_40um", "", "TCR_2um", "TCR_8um", "TCR_40um"],
        rotation=45,
        fontsize=9,
        ha="right",
    )
    ax.axvline(x=2.5, color="gray", linestyle="--", linewidth=1)
    ax.set_ylabel("N barcodes with UMI")
    ax.set_yscale("symlog")
    ax.set_ylim(0, 2e5)
    sns.despine(ax=ax)
    fig.tight_layout()
    _apply_pdf_fonttype()
    _save_or_show(fig, output_file)
    return fig
