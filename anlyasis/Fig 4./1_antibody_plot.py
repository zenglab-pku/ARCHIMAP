"""Plotting helpers for clone-family antibody figures (Fig 4).
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any, Callable, Iterable

import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.patches import Patch
from scipy.cluster.hierarchy import dendrogram, linkage, to_tree
from scipy.spatial.distance import squareform
from scipy.stats import gaussian_kde


def _save_or_show(fig: plt.Figure, output_file: str | Path | None, *, dpi: int = 300) -> None:
    if output_file:
        fig.savefig(output_file, dpi=dpi, bbox_inches="tight")
        plt.close(fig)
    else:
        plt.show()


def _apply_pdf_fonttype() -> None:
    plt.rcParams["pdf.fonttype"] = 42


def _spatial_scatter(
    ax: plt.Axes,
    x: pd.Series | np.ndarray,
    y: pd.Series | np.ndarray,
    *,
    color: str | np.ndarray = "gray",
    size: float = 20.0,
    alpha: float = 1.0,
    edgecolor: str | None = "none",
    zorder: int = 2,
) -> plt.PathCollection:
    """Shared styled scatter used by all Fig 4 antibody scatter panels."""
    return ax.scatter(
        x,
        y,
        c=color,
        s=size,
        alpha=alpha,
        edgecolors=edgecolor,
        linewidths=0.5 if edgecolor else 0.0,
        zorder=zorder,
    )


def _sort_column_order_per_bar(counts_df: pd.DataFrame) -> list[str]:
    all_orders = []
    for _, row in counts_df.iterrows():
        all_orders.append(list(row.sort_values(ascending=True).index))
    flat_orders = sum(all_orders, [])
    most_common = [item for item, _ in Counter(flat_orders).most_common()]
    colnames = [c for c in most_common if c in counts_df.columns]
    colnames += [c for c in counts_df.columns if c not in colnames]
    return colnames


def _pick_gene_color(gene: str) -> str:
    if gene.startswith("IGKV") or gene.startswith("KV"):
        return "KV"
    if gene.startswith("IGHV") or gene.startswith("HV"):
        return "HV"
    if gene.startswith("IGLV") or gene.startswith("LV"):
        return "LV"
    return "OTHER"


def _build_v_gene_color_map(columns: Iterable[str]) -> dict[str, tuple[float, float, float, float]]:
    kv_cols = [g for g in columns if _pick_gene_color(g) == "KV"]
    hv_cols = [g for g in columns if _pick_gene_color(g) == "HV"]
    lv_cols = [g for g in columns if _pick_gene_color(g) == "LV"]
    other_cols = [g for g in columns if _pick_gene_color(g) == "OTHER"]
    color_dict: dict[str, tuple[float, float, float, float]] = {}
    if kv_cols:
        colors = mpl.cm.Blues_r(np.linspace(0.45, 0.95, len(kv_cols)))
        color_dict.update({g: colors[i] for i, g in enumerate(kv_cols)})
    if hv_cols:
        colors = mpl.cm.Reds_r(np.linspace(0.45, 0.95, len(hv_cols)))
        color_dict.update({g: colors[i] for i, g in enumerate(hv_cols)})
    if lv_cols:
        colors = mpl.cm.Oranges_r(np.linspace(0.45, 0.95, len(lv_cols)))
        color_dict.update({g: colors[i] for i, g in enumerate(lv_cols)})
    if other_cols:
        colors = mpl.cm.Greys(np.linspace(0.5, 0.8, len(other_cols)))
        color_dict.update({g: colors[i] for i, g in enumerate(other_cols)})
    return color_dict


def plot_clone_length_hist(
    clone_lengths: list[int],
    output_file: str | Path | None = None,
) -> plt.Figure:
    """Histogram of assembled CDR3 consensus sequence lengths."""
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(clone_lengths, bins=100, color="skyblue", edgecolor="none")
    ax.set_title("Assembled Clone Sequence Lengths")
    ax.set_xlabel("Sequence Length")
    ax.set_ylabel("Number of Clones")
    ax.set_yscale("log")
    sns.despine(ax=ax)
    _apply_pdf_fonttype()
    _save_or_show(fig, output_file)
    return fig


def plot_aa_cluster_v_gene_stacked_bar(
    full_seq_df: pd.DataFrame,
    top_clone_families: Iterable[str],
    output_file: str | Path | None = None,
) -> plt.Figure:
    """Stacked bar chart of CDR3_v usage within top aa_cluster families."""
    counts = (
        full_seq_df[full_seq_df.aa_cluster.isin(top_clone_families)]
        .groupby("aa_cluster")["CDR3_v_gene"]
        .value_counts()
        .unstack(fill_value=0)
    )
    stacked_columns_order = _sort_column_order_per_bar(counts)
    counts_sorted = counts.reindex(columns=stacked_columns_order)
    counts_sorted = counts_sorted.loc[counts_sorted.sum(axis=1).sort_values(ascending=False).index]
    color_dict = _build_v_gene_color_map(counts_sorted.columns)
    bar_colors = [color_dict.get(g, (0.7, 0.7, 0.7, 1)) for g in counts_sorted.columns]

    fig, ax = plt.subplots(figsize=(6, 6))
    counts_sorted.plot(kind="bar", stacked=True, ax=ax, color=bar_colors, width=0.9, edgecolor="none")
    ax.set_ylabel("Clone Count")
    ax.set_xlabel("aa_cluster")
    ax.set_title("Top aa_cluster families by CDR3_v usage")

    patches = []
    for cmap, label in [(mpl.cm.Blues, "KV (Blue)"), (mpl.cm.Reds, "HV (Red)"), (mpl.cm.Oranges, "LV (Orange)")]:
        patches.append(mpatches.Patch(color=cmap(0.8), label=label))
    patches.append(mpatches.Patch(color=mpl.cm.Greys(0.7), label="Other"))
    legend1 = ax.legend(handles=patches, loc="upper left", bbox_to_anchor=(1.01, 1.02), title="Family", frameon=False)
    ax.add_artist(legend1)
    ax.legend(
        list(counts_sorted.columns),
        title="CDR3_v",
        bbox_to_anchor=(1.05, 0.5),
        loc="upper left",
        borderaxespad=0.0,
        frameon=False,
    )
    fig.tight_layout()
    sns.despine(ax=ax)
    _apply_pdf_fonttype()
    _save_or_show(fig, output_file)
    return fig


def plot_shared_patient_hist(
    full_seq_df: pd.DataFrame,
    patients: Iterable[str],
    output_file: str | Path | None = None,
    *,
    yscale: str = "log",
) -> plt.Figure:
    """Histogram of shared-patient counts per aa_cluster family."""
    data = (
        full_seq_df[full_seq_df["patient"].notna() & full_seq_df["patient"].isin(patients)]
        .groupby("aa_cluster")["patient"]
        .nunique()
    )
    fig, ax = plt.subplots(figsize=(5, 4))
    counts, bins, _ = ax.hist(data, bins=5, color="k", edgecolor="black", alpha=1)
    for count, bin_left, bin_right in zip(counts, bins[:-1], bins[1:]):
        if count > 0:
            ax.text((bin_left + bin_right) / 2, count, str(int(count)), ha="center", va="bottom", fontsize=10)
    ax.set_xticks([1.4, 2.2, 3.0, 3.8, 4.6, 5.4], [1, 2, 3, 4, 5, 6])
    ax.set_xlabel("No. shared patient\nper family")
    ax.set_ylabel("Frequency")
    ax.grid(axis="y", linestyle="--", alpha=0.7)
    if yscale:
        ax.set_yscale(yscale)
    sns.despine(ax=ax)
    fig.tight_layout()
    _apply_pdf_fonttype()
    _save_or_show(fig, output_file)
    return fig


def plot_shared_patient_by_chain(
    full_seq_df: pd.DataFrame,
    patients: Iterable[str],
    output_file: str | Path | None = None,
    *,
    exclude_responders: bool = False,
) -> plt.Figure:
    """Stacked bar of shared-patient frequency split by IGH/IGK/IGL."""
    df = full_seq_df.copy()
    df["topChains"] = df["CDR3_v_gene"].str.split("V").str[0]
    mask = df["patient"].notna()
    if exclude_responders:
        mask &= ~df["patient"].isin(patients)
    else:
        mask &= df["patient"].isin(patients)

    chain_frames = []
    for chain in ["IGH", "IGK", "IGL"]:
        chain_data = (
            df[mask & df["topChains"].str.contains(chain)]
            .groupby("aa_cluster")["patient"]
            .nunique()
            .value_counts()
        )
        chain_frames.append(chain_data)
    data = pd.concat(chain_frames, axis=1).fillna(0)
    data.columns = ["IGH", "IGK", "IGL"]

    fig, ax = plt.subplots(figsize=(5, 4))
    data.plot(kind="bar", width=0.8, stacked=True, color=["navy", "royalblue", "skyblue"], ax=ax, edgecolor="black")
    for patch_group in ax.containers:
        for patch in patch_group:
            height = patch.get_height()
            if height > 0:
                ax.text(
                    patch.get_x() + patch.get_width() / 2,
                    patch.get_y() + height / 2,
                    f"{int(height)}",
                    ha="center",
                    va="center",
                    fontsize=9,
                    color="white" if height > 15 else "black",
                )
    ax.set_xlabel("No. shared patient per family")
    ax.set_ylabel("Frequency")
    ax.grid(axis="y", linestyle="--", alpha=0.7)
    ax.legend(title="Chain", frameon=False)
    sns.despine(ax=ax)
    fig.tight_layout()
    _apply_pdf_fonttype()
    _save_or_show(fig, output_file)
    return fig


def plot_responder_expand_stacked(
    full_seq_df: pd.DataFrame,
    responder_patients: Iterable[str],
    output_file: str | Path | None = None,
) -> plt.Figure:
    """Stacked bar of shared-patient counts by expansion category (responders)."""
    tmp = (
        full_seq_df[full_seq_df["patient"].notna() & full_seq_df["patient"].isin(responder_patients)]
        .groupby(["aa_cluster", "expand"])["patient"]
        .nunique()
        .reset_index()
    )
    pivot = tmp.pivot_table(index="aa_cluster", columns="expand", values="patient", fill_value=0)
    pivot["shared_patient"] = pivot.sum(axis=1)
    count_df = pivot.groupby("shared_patient").size().unstack(fill_value=0).loc[[1, 2, 3, 4, 5], :]

    fig, ax = plt.subplots(figsize=(5, 4))
    bottom = np.zeros(len(count_df))
    palette = sns.color_palette("Set2", n_colors=count_df.shape[1])
    for idx, col in enumerate(count_df.columns):
        ax.bar(count_df.index.astype(str), count_df[col], bottom=bottom, label=col, color=palette[idx], edgecolor="black")
        bottom += count_df[col].values
    ax.set_xlabel("No. shared patient per family")
    ax.set_ylabel("Frequency")
    ax.legend(title="Expansion", frameon=False)
    sns.despine(ax=ax)
    fig.tight_layout()
    _apply_pdf_fonttype()
    _save_or_show(fig, output_file)
    return fig


def _assign_sig_colors(plot_df: pd.DataFrame, sig_cutoff: float = 0.05) -> pd.Series:
    sig_before = plot_df["before_pvalue"].notnull() & (plot_df["before_pvalue"] < sig_cutoff)
    sig_after = plot_df["after_pvalue"].notnull() & (plot_df["after_pvalue"] < sig_cutoff)
    colors = []
    for b, a in zip(sig_before, sig_after):
        if b and a:
            colors.append("purple")
        elif a:
            colors.append("royalblue")
        elif b:
            colors.append("tomato")
        else:
            colors.append("gray")
    return pd.Series(colors, index=plot_df.index)


def plot_niche_enrichment_scatter(
    stat_results_df: pd.DataFrame,
    output_file: str | Path | None = None,
    *,
    sig_cutoff: float = 0.05,
    annotate_clusters: Iterable[str] = ("IGHJ4_IGHV4-39_16_0", "IGKJ1_IGKV1-17_11_0"),
) -> plt.Figure:
    """Scatter of before-malignant vs after-aggregate niche enrichment odds ratios."""
    plot_df = stat_results_df.copy()
    plot_df["before_oddsratio"] = plot_df["before_oddsratio"].replace([np.inf], 1e5).replace([-np.inf], 1e-5)
    plot_df["after_oddsratio"] = plot_df["after_oddsratio"].replace([np.inf], 1e5).replace([-np.inf], 1e-5)
    colors = _assign_sig_colors(plot_df, sig_cutoff)

    fig, ax = plt.subplots(figsize=(7, 4))
    _spatial_scatter(ax, plot_df["before_oddsratio"], plot_df["after_oddsratio"], color=colors.values, size=18, edgecolor="black")
    ax.axhline(1, color="black", ls=":", lw=1)
    ax.axvline(1, color="black", ls=":", lw=1)
    ax.set_xlabel("Before Malignant Odds Ratio")
    ax.set_ylabel("After Target Odds Ratio")
    ax.set_title("Clone ~ Niche enrichment")
    ax.set_xscale("log")
    ax.set_yscale("log")

    for cluster in annotate_clusters:
        if cluster in plot_df.index:
            row = plot_df.loc[cluster]
            if np.isfinite(row["before_oddsratio"]) and np.isfinite(row["after_oddsratio"]):
                ax.text(row["before_oddsratio"], row["after_oddsratio"], cluster, fontsize=7, alpha=0.8)

    legend_elements = [
        Patch(facecolor="purple", edgecolor="black", label="Both sig."),
        Patch(facecolor="royalblue", edgecolor="black", label="Only after-aggregates sig."),
        Patch(facecolor="tomato", edgecolor="black", label="Only before-malignant sig."),
        Patch(facecolor="gray", edgecolor="black", label="Not sig."),
    ]
    ax.legend(handles=legend_elements, loc="best", bbox_to_anchor=(1.05, 1), title="Significance", frameon=False)
    fig.tight_layout()
    _apply_pdf_fonttype()
    _save_or_show(fig, output_file)
    return fig


def plot_dice_count_scatter(
    points_df: pd.DataFrame,
    output_file: str | Path | None = None,
    *,
    highlight: str | None = None,
    label_fn: Callable[[pd.Series], bool] | None = None,
) -> plt.Figure:
    """Scatter of barcode count vs Dice coefficient for light-chain prioritization."""
    fig, ax = plt.subplots(figsize=(4, 4))
    _spatial_scatter(ax, points_df["count"], points_df["dice"], color="gray", size=20)
    ax.set_xlabel("Count")
    ax.set_ylabel("Dice coefficient")

    if label_fn is None:
        def label_fn(row: pd.Series) -> bool:
            return bool(
                row["count"] > 7000
                or row["dice"] > 0.0037
                or (highlight and row["light"] == highlight)
            )

    for _, row in points_df.iterrows():
        if label_fn(row):
            color = "red" if highlight and row["light"] == highlight else "black"
            ax.text(row["count"], row["dice"], row["light"], fontsize=8, ha="center", va="bottom", color=color)
    sns.despine(ax=ax)
    _apply_pdf_fonttype()
    _save_or_show(fig, output_file)
    return fig


def _find_density(val: float, x_range: np.ndarray, density: np.ndarray) -> tuple[float, float]:
    idx = np.abs(x_range - val).argmin()
    return float(x_range[idx]), float(density[idx])


def plot_dice_kde_stems(
    points_df: pd.DataFrame,
    output_file: str | Path | None = None,
    *,
    highlight_pairs: Iterable[tuple[str, str]] = (),
    bw_method: float = 2.36,
) -> plt.Figure:
    """KDE of Dice scores with vertical stem markers for selected pairs."""
    fig, ax = plt.subplots(figsize=(4, 2))
    sns.kdeplot(points_df["dice"], ax=ax, fill=True, color="gray", alpha=0.4, linewidth=0, bw_adjust=5)
    sns.kdeplot(points_df["dice"], ax=ax, fill=False, color="#444444", linewidth=2, bw_adjust=5)

    values = points_df["dice"].values
    kde = gaussian_kde(values, bw_method=bw_method)
    x_range = np.linspace(values.min(), values.max(), 1000)
    density = kde(x_range)

    highlight_set = set(highlight_pairs)
    for _, row in points_df.iterrows():
        x_val, y_val = _find_density(row["dice"], x_range, density)
        color = "#444444"
        if (row["igh"], row["light"]) in highlight_set:
            color = "red"
        ax.plot([x_val, x_val], [0, y_val], color=color, lw=1, zorder=5)
        if y_val > 0.1:
            ax.text(x_val, y_val, row["light"], fontsize=8, ha="center", va="bottom", color=color)

    ax.set_ylabel("Density")
    ax.set_xlabel("Overlap proportion")
    sns.despine(ax=ax)
    fig.tight_layout()
    _apply_pdf_fonttype()
    _save_or_show(fig, output_file)
    return fig


def plot_dice_rank_scatter(
    points_df: pd.DataFrame,
    output_file: str | Path | None = None,
    *,
    top_n_labels: int = 10,
) -> plt.Figure:
    """Scatter of Dice rank vs Dice value for IGH/light prioritization."""
    df = points_df.copy()
    df["dice_rank"] = df["dice"].rank(method="min", ascending=False)
    top = df.sort_values("dice", ascending=False).head(top_n_labels)

    fig, ax = plt.subplots(figsize=(5, 4))
    _spatial_scatter(ax, df["dice_rank"], df["dice"], color="royalblue", size=30, edgecolor="black")
    for _, row in top.iterrows():
        ax.text(row["dice_rank"], row["dice"], f"{row['light']}\n{row['dice']:.3f}", fontsize=8, ha="left", va="bottom")
    ax.set_xlabel("Dice rank")
    ax.set_ylabel("Dice coefficient")
    sns.despine(ax=ax)
    fig.tight_layout()
    _apply_pdf_fonttype()
    _save_or_show(fig, output_file)
    return fig


def plot_aa_cluster_dendrogram(
    bcr_df_full: pd.DataFrame,
    aa_cluster: str,
    output_file: str | Path | None = None,
    *,
    aa_col: str = "nSeqImputedCDR3_aa_corrected",
    barcode_col: str = "sample_barcode_008um",
    count_scale: float = 5.0,
) -> plt.Figure:
    """Hierarchical dendrogram with dot-sized leaves for one aa_cluster."""
    from Bio import pairwise2

    sequences = bcr_df_full.loc[bcr_df_full.aa_cluster == aa_cluster, aa_col]
    sequences = pd.Series([x for x in sequences if pd.notna(x) and "*" not in str(x)])
    seq_counts = (
        bcr_df_full[
            (bcr_df_full.aa_cluster == aa_cluster) & (bcr_df_full[aa_col].isin(sequences))
        ]
        .groupby(aa_col)[barcode_col]
        .nunique()
        * count_scale
    )
    unique_seqs = seq_counts.index.tolist()
    if not unique_seqs:
        raise ValueError(f"No sequences found for aa_cluster={aa_cluster}")

    def seq_distance(s1: str, s2: str) -> float:
        alns = pairwise2.align.globalxx(s1, s2)
        max_ident = max(aln[2] for aln in alns)
        aln_len = max(aln[4] for aln in alns)
        return 1 - (max_ident / aln_len)

    dist_matrix = np.zeros((len(unique_seqs), len(unique_seqs)))
    for i in range(len(unique_seqs)):
        for j in range(i + 1, len(unique_seqs)):
            dist = seq_distance(unique_seqs[i], unique_seqs[j])
            dist_matrix[i, j] = dist
            dist_matrix[j, i] = dist

    condensed_dist = squareform(dist_matrix)
    z_link = linkage(condensed_dist, method="average")
    tree_root, _ = to_tree(z_link, rd=True)

    def get_leaf_distances(node, current_dist, leaf_distances):
        if node.is_leaf():
            leaf_distances[unique_seqs[node.id]] = current_dist
        else:
            get_leaf_distances(node.get_left(), current_dist + node.dist, leaf_distances)
            get_leaf_distances(node.get_right(), current_dist + node.dist, leaf_distances)

    leaf_distances = {}
    get_leaf_distances(tree_root, 0, leaf_distances)

    fig, ax = plt.subplots(figsize=(7, 4))
    ddata = dendrogram(
        z_link,
        labels=unique_seqs,
        orientation="right",
        ax=ax,
        color_threshold=None,
        above_threshold_color="black",
        leaf_font_size=0,
        no_labels=True,
    )
    leaves = ddata["leaves"]
    yticks = ax.get_yticks()
    if len(yticks) < len(leaves):
        yticks = np.arange(len(leaves))
    elif len(yticks) > len(leaves):
        yticks = yticks[: len(leaves)]

    norm = plt.Normalize(min(leaf_distances.values()), max(leaf_distances.values()))
    cmap = plt.cm.RdYlBu_r
    for yi, leaf_idx in enumerate(leaves):
        seq = unique_seqs[leaf_idx]
        count = seq_counts[seq]
        dist = leaf_distances[seq]
        y = yticks[yi] * 10 + 5
        _spatial_scatter(ax, [0], [y], color=[cmap(norm(dist))], size=np.sqrt(count) * 15, edgecolor="black", zorder=5)
        ax.text(-0.05, y, seq, fontsize=9, va="center", ha="right")

    ax.set_yticks([])
    ax.set_xticks([])
    ax.set_xlabel("Hierarchical Distance")
    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    plt.colorbar(sm, ax=ax, label="Distance to root", shrink=0.5)
    sns.despine(ax=ax, left=True, bottom=True)
    fig.tight_layout()
    _apply_pdf_fonttype()
    _save_or_show(fig, output_file)
    return fig
