#!/usr/bin/env python3
"""Clone-family antibody analysis pipeline (Fig 4).

Stages:
  assemble   – per-clone CDR3 consensus assembly
  cluster-nt – nucleotide-level clone-family clustering
  cluster-aa – amino-acid clone-family clustering
  annotate   – attach patient / expansion / niche metadata
  dice       – IGH vs IGK/IGL spatial Dice matrices
  niche-test – Fisher enrichment before malignant vs after aggregates
  plot       – render Fig 4 antibody panels

For individual figures, import ``plot_antibody`` directly.
"""

from __future__ import annotations

from importlib import import_module

import argparse
import os
from pathlib import Path

import pandas as pd

_mod_1_antibody = import_module("1_antibody")
add_um_barcode_columns = _mod_1_antibody.add_um_barcode_columns
annotate_clone_metadata = _mod_1_antibody.annotate_clone_metadata
build_bcr_align_merged = _mod_1_antibody.build_bcr_align_merged
compute_dice_matrix = _mod_1_antibody.compute_dice_matrix
ensure_dir = _mod_1_antibody.ensure_dir
get_top_aa_clusters = _mod_1_antibody.get_top_aa_clusters
merge_bcr_with_families = _mod_1_antibody.merge_bcr_with_families
prepare_dice_points = _mod_1_antibody.prepare_dice_points
run_aa_clustering = _mod_1_antibody.run_aa_clustering
run_cdr3_consensus = _mod_1_antibody.run_cdr3_consensus
run_niche_fisher_tests = _mod_1_antibody.run_niche_fisher_tests
run_nt_clustering = _mod_1_antibody.run_nt_clustering
build_niche_count_table = _mod_1_antibody.build_niche_count_table
_mod_1_antibody_plot = import_module("1_antibody_plot")
plot_aa_cluster_dendrogram = _mod_1_antibody_plot.plot_aa_cluster_dendrogram
plot_aa_cluster_v_gene_stacked_bar = _mod_1_antibody_plot.plot_aa_cluster_v_gene_stacked_bar
plot_clone_length_hist = _mod_1_antibody_plot.plot_clone_length_hist
plot_dice_count_scatter = _mod_1_antibody_plot.plot_dice_count_scatter
plot_dice_kde_stems = _mod_1_antibody_plot.plot_dice_kde_stems
plot_dice_rank_scatter = _mod_1_antibody_plot.plot_dice_rank_scatter
plot_niche_enrichment_scatter = _mod_1_antibody_plot.plot_niche_enrichment_scatter
plot_responder_expand_stacked = _mod_1_antibody_plot.plot_responder_expand_stacked
plot_shared_patient_by_chain = _mod_1_antibody_plot.plot_shared_patient_by_chain
plot_shared_patient_hist = _mod_1_antibody_plot.plot_shared_patient_hist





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



BARCODE_SAMPLE = "libHD113B11"
RESPONDER_PATIENTS = ["P01", "P02", "P03", "P04", "P05"]
BARCODE_MAPPING_FILE = _resolve(
    f"VisiumHD/hd_spacseq/haorui/new_spaceranger_out/{BARCODE_SAMPLE}/outs/barcode_mappings.parquet",
    root=EXTERNAL_DATA_ROOT,
)
SAMPLE_MAP = {
    "libHD057C9": "P01_before_response",
    "libHD113B11": "P01_after_response",
    "libHD124C4-1": "P02_before_response",
    "libHD124C4-2": "P03_before_response",
    "libHD114B12": "P02_after_response",
    "libHD116B10": "P03_after_response",
    "libHD120B12": "P04_before_response",
    "libHD115B9": "P04_after_response",
    "libHD121C2": "P05_before_response",
    "libHD125C5": "P05_after_response",
    "libHD123C9-1": "P06_before_non-response",
    "libHD123C9-2": "P07_before_non-response",
    "libHD129C6": "P06_after_non-response",
    "libHD117B11": "P07_after_non-response",
    "libHD122C3-1": "P08_before_non-response",
    "libHD122C3-2": "P09_before_non-response",
    "libHD118B12": "P08_after_non-response",
    "libHD130C7": "P09_after_non-response",
    "libHD119B11": "P10_before_non-response",
    "libHD126C8": "P10_after_non-response",
}


def _default_sample_map() -> dict[str, str]:
    return dict(SAMPLE_MAP)


def cmd_assemble(args: argparse.Namespace) -> None:
    bcr_df = pd.read_csv(args.bcr_file, sep="\t", index_col=0)
    if args.bcr_align_file.exists():
        bcr_align_df = pd.read_csv(args.bcr_align_file, sep="\t", index_col=0)
    else:
        bcr_align_df = build_bcr_align_merged(
            bcr_df,
            args.spatial_dir,
            mixcr_fr4_table=args.mixcr_fr4_table,
        )
        ensure_dir(args.bcr_align_file.parent)
        bcr_align_df.to_csv(args.bcr_align_file, sep="\t")

    full_seq_df = run_cdr3_consensus(
        bcr_align_df,
        bcr_df,
        args.consensus_file,
        min_max_freq=args.min_max_freq,
        max_gap_freq=args.max_gap_freq,
        confident_alignment_weight=args.confident_alignment_weight,
        n_workers=args.n_workers,
    )
    if args.plot_hist:
        plot_clone_length_hist(
            [len(s) for s in full_seq_df["seq"] if isinstance(s, str)],
            args.figure_dir / "clone_length_hist.pdf",
        )
    print(f"Wrote {len(full_seq_df)} consensus sequences -> {args.consensus_file}")


def cmd_cluster_nt(args: argparse.Namespace) -> None:
    full_seq_df = pd.read_csv(args.consensus_file, sep="\t", index_col=0)
    run_nt_clustering(
        full_seq_df,
        args.nt_cluster_file,
        multiprocess_threshold=args.multiprocess_threshold,
        alignment_n_workers=args.alignment_n_workers,
        clone_family_threshold=args.nt_cluster_threshold,
    )
    print(f"Wrote nucleotide clusters -> {args.nt_cluster_file}")


def cmd_cluster_aa(args: argparse.Namespace) -> None:
    full_seq_df = pd.read_csv(args.input_file, sep="\t", index_col=0)
    run_aa_clustering(
        full_seq_df,
        args.aa_cluster_file,
        aa_threshold=args.aa_cluster_threshold,
        length_range=(args.aa_min_length, args.aa_max_length),
    )
    print(f"Wrote amino-acid clusters -> {args.aa_cluster_file}")


def cmd_annotate(args: argparse.Namespace) -> None:
    full_seq_df = pd.read_csv(args.aa_cluster_file, sep="\t", index_col=0)
    bcr_df = pd.read_csv(args.bcr_file, sep="\t", index_col=0)
    expand_df = pd.read_csv(args.expand_file, sep="\t", index_col=0)
    niche_df = pd.read_csv(args.niche_file, sep="\t", index_col=0)
    sample_map = _default_sample_map()
    annotated = annotate_clone_metadata(full_seq_df, bcr_df, expand_df, niche_df, sample_map)
    ensure_dir(args.annotated_file.parent)
    annotated.to_csv(args.annotated_file, sep="\t")
    print(f"Wrote annotated clone families -> {args.annotated_file}")


def cmd_dice(args: argparse.Namespace) -> None:
    bcr_df = pd.read_csv(args.bcr_file, sep="\t", index_col=0)
    full_seq_df = pd.read_csv(args.annotated_file, sep="\t", index_col=0)
    sample_map = _default_sample_map()
    bcr_full = merge_bcr_with_families(bcr_df, full_seq_df, sample_map)
    bcr_full = add_um_barcode_columns(bcr_full, args.barcode_mapping_file)
    bcr_full = bcr_full.dropna(subset=["aa_cluster"])

    overlap_df = compute_dice_matrix(bcr_full, barcode_col=args.barcode_col, metric="overlap")
    dice_df = compute_dice_matrix(bcr_full, barcode_col=args.barcode_col, metric="dice")
    ensure_dir(args.dice_dir)
    overlap_df.to_csv(args.dice_dir / "overlap_dict_all.tsv", sep="\t")
    dice_df.to_csv(args.dice_dir / "dice_dict_all.tsv", sep="\t")
    print(f"Wrote Dice matrices -> {args.dice_dir}")


def cmd_niche_test(args: argparse.Namespace) -> None:
    bcr_df = pd.read_csv(args.bcr_file, sep="\t", index_col=0)
    full_seq_df = pd.read_csv(args.annotated_file, sep="\t", index_col=0)
    sample_map = _default_sample_map()
    bcr_full = merge_bcr_with_families(bcr_df, full_seq_df, sample_map).dropna(subset=["aa_cluster"])

    patient_count = (
        bcr_full[bcr_full.patient.isin(args.responder_patients)]
        .groupby("aa_cluster")["patient"]
        .nunique()
    )
    shared = patient_count[patient_count > 1].index.tolist()
    niche_count_df = build_niche_count_table(bcr_full, aa_clusters=shared)
    stat_df = run_niche_fisher_tests(niche_count_df)
    ensure_dir(args.niche_stats_file.parent)
    stat_df.to_csv(args.niche_stats_file, sep="\t")
    print(f"Wrote niche Fisher results -> {args.niche_stats_file}")


def cmd_plot(args: argparse.Namespace) -> None:
    full_seq_df = pd.read_csv(args.annotated_file, sep="\t", index_col=0)
    ensure_dir(args.figure_dir)

    top_families = get_top_aa_clusters(full_seq_df, top_n_each=args.top_n_each)
    plot_aa_cluster_v_gene_stacked_bar(
        full_seq_df,
        top_families,
        args.figure_dir / "4_barplot_aa_cluster_v_gene.pdf",
    )
    plot_shared_patient_hist(
        full_seq_df,
        args.responder_patients,
        args.figure_dir / "4_barplot_clone_family_responder_count.pdf",
    )
    plot_shared_patient_by_chain(
        full_seq_df,
        args.responder_patients,
        args.figure_dir / "4_barplot_clone_family_responder_by_chain.pdf",
    )
    plot_shared_patient_by_chain(
        full_seq_df,
        args.responder_patients,
        args.figure_dir / "4_barplot_clone_family_non-responder_by_chain.pdf",
        exclude_responders=True,
    )
    plot_responder_expand_stacked(
        full_seq_df,
        args.responder_patients,
        args.figure_dir / "4_barplot_clone_family_responder_expand.pdf",
    )

    if args.niche_stats_file.exists():
        stat_df = pd.read_csv(args.niche_stats_file, sep="\t", index_col=0)
        plot_niche_enrichment_scatter(
            stat_df,
            args.figure_dir / "4_scatterplot_antigen_priorization.pdf",
        )

    dice_path = args.dice_dir / "dice_dict_all.tsv"
    if dice_path.exists():
        dice_df = pd.read_csv(dice_path, sep="\t", index_col=0)
        bcr_df = pd.read_csv(args.bcr_file, sep="\t", index_col=0)
        bcr_full = merge_bcr_with_families(
            bcr_df,
            full_seq_df,
            _default_sample_map(),
        ).dropna(subset=["aa_cluster"])
        bcr_full = add_um_barcode_columns(bcr_full, args.barcode_mapping_file)

        for igh, highlight, suffix in [
            ("IGHJ4_IGHV4-39_16_0", "IGKJ1_IGKV1-17_11_0", "IGK"),
            ("IGHJ4_IGHV4-38-2_16_0", "IGLJ1_IGLV2-14_12_0", "IGL"),
        ]:
            points = prepare_dice_points(dice_df, bcr_full, igh)
            plot_dice_count_scatter(
                points,
                args.figure_dir / f"4_scatterplot_antigen_priorization_dice_{suffix}.pdf",
                highlight=highlight,
            )
            plot_dice_kde_stems(
                points,
                args.figure_dir / f"4_kdeplot_antigen_priorization_dice_{suffix}.pdf",
                highlight_pairs=[(igh, highlight)],
            )
            plot_dice_rank_scatter(
                points,
                args.figure_dir / f"4_scatterplot_antigen_priorization_dice_rank_{suffix}.pdf",
            )

    if args.dendrogram_cluster:
        bcr_df = pd.read_csv(args.bcr_file, sep="\t", index_col=0)
        bcr_full = merge_bcr_with_families(bcr_df, full_seq_df, _default_sample_map())
        plot_aa_cluster_dendrogram(
            bcr_full,
            args.dendrogram_cluster,
            args.figure_dir / f"4_dendrogram_{args.dendrogram_cluster}.pdf",
        )

    print(f"Figures written -> {args.figure_dir}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    p_assemble = sub.add_parser("assemble", help="Assemble per-clone CDR3 consensus sequences.")
    p_assemble.add_argument("--bcr-file", type=Path, default=Path('1_hd_ffpe/13_PD1/data/pd1_merged.bcr.tsv'))
    p_assemble.add_argument("--spatial-dir", type=Path, default=Path('spatial_pipeline'))
    p_assemble.add_argument("--bcr-align-file", type=Path, default=Path('1_hd_ffpe/13_PD1/data/pd1_merged.bcr.share.tsv'))
    p_assemble.add_argument("--mixcr-fr4-table", type=Path, default=Path('spatial_pipeline/scripts/seqences_2.txt'))
    p_assemble.add_argument("--consensus-file", type=Path, default=Path('1_hd_ffpe/13_PD1/data/pd1_merged.assemble_clone_sequence.full.j.txt'))
    p_assemble.add_argument("--min-max-freq", type=float, default=0.5)
    p_assemble.add_argument("--max-gap-freq", type=float, default=0.5)
    p_assemble.add_argument("--confident-alignment-weight", type=float, default=20.0)
    p_assemble.add_argument("--n-workers", type=int, default=16)
    p_assemble.add_argument("--figure-dir", type=Path, default=Path('1_hd_ffpe/13_PD1/figures/Fig 4.'))
    p_assemble.add_argument("--plot-hist", action="store_true")
    p_assemble.set_defaults(func=cmd_assemble)

    p_nt = sub.add_parser("cluster-nt", help="Cluster nucleotide consensus sequences.")
    p_nt.add_argument("--consensus-file", type=Path, default=Path('1_hd_ffpe/13_PD1/data/pd1_merged.assemble_clone_sequence.full.j.txt'))
    p_nt.add_argument("--nt-cluster-file", type=Path, default=Path('1_hd_ffpe/13_PD1/data/pd1_merged.assemble_clone_sequence.cluster.j.txt'))
    p_nt.add_argument("--multiprocess-threshold", type=int, default=300)
    p_nt.add_argument("--alignment-n-workers", type=int, default=8)
    p_nt.add_argument("--nt-cluster-threshold", type=float, default=0.6)
    p_nt.set_defaults(func=cmd_cluster_nt)

    p_aa = sub.add_parser("cluster-aa", help="Cluster amino-acid CDR3 families.")
    p_aa.add_argument("--input-file", type=Path, default=Path('1_hd_ffpe/13_PD1/data/pd1_merged.assemble_clone_sequence.cluster.j.txt'))
    p_aa.add_argument("--aa-cluster-file", type=Path, default=Path('1_hd_ffpe/13_PD1/data/pd1_merged.assemble_clone_sequence.full.85.txt'))
    p_aa.add_argument("--aa-cluster-threshold", type=float, default=4.5)
    p_aa.add_argument("--aa-min-length", type=int, default=0)
    p_aa.add_argument("--aa-max-length", type=int, default=50)
    p_aa.set_defaults(func=cmd_cluster_aa)

    p_ann = sub.add_parser("annotate", help="Attach patient/expansion/niche metadata.")
    p_ann.add_argument("--aa-cluster-file", type=Path, default=Path('1_hd_ffpe/13_PD1/data/pd1_merged.assemble_clone_sequence.full.85.txt'))
    p_ann.add_argument("--bcr-file", type=Path, default=Path('1_hd_ffpe/13_PD1/data/pd1_merged.bcr.share.tsv'))
    p_ann.add_argument("--expand-file", type=Path, default=Path('1_hd_ffpe/13_PD1/data/pd1_merged.bcr.expansion.tsv'))
    p_ann.add_argument("--niche-file", type=Path, default=Path('1_hd_ffpe/13_PD1/data/pd1_merged.bcr.cluster_label.redo.tsv'))
    p_ann.add_argument("--annotated-file", type=Path, default=Path('1_hd_ffpe/13_PD1/data/pd1_merged.assemble_clone_sequence.full.85.txt'))
    p_ann.set_defaults(func=cmd_annotate)

    p_dice = sub.add_parser("dice", help="Compute IGH vs light-chain Dice matrices.")
    p_dice.add_argument("--bcr-file", type=Path, default=Path('1_hd_ffpe/13_PD1/data/pd1_merged.bcr.share.tsv'))
    p_dice.add_argument("--annotated-file", type=Path, default=Path('1_hd_ffpe/13_PD1/data/pd1_merged.assemble_clone_sequence.full.85.txt'))
    p_dice.add_argument("--barcode-mapping-file", type=Path, default=None)
    p_dice.add_argument("--barcode-col", default="sample_barcode_008um")
    p_dice.add_argument("--dice-dir", type=Path, default=Path('1_hd_ffpe/13_PD1/_temp'))
    p_dice.set_defaults(func=cmd_dice)

    p_niche = sub.add_parser("niche-test", help="Fisher tests for niche enrichment.")
    p_niche.add_argument("--bcr-file", type=Path, default=Path('1_hd_ffpe/13_PD1/data/pd1_merged.bcr.share.tsv'))
    p_niche.add_argument("--annotated-file", type=Path, default=Path('1_hd_ffpe/13_PD1/data/pd1_merged.assemble_clone_sequence.full.85.txt'))
    p_niche.add_argument("--niche-stats-file", type=Path, default=Path('1_hd_ffpe/13_PD1/_temp/niche_fisher_stats.tsv'))
    p_niche.add_argument("--responder-patients", nargs="+", default=None)
    p_niche.set_defaults(func=cmd_niche_test)

    p_plot = sub.add_parser("plot", help="Render Fig 4 antibody panels.")
    p_plot.add_argument("--annotated-file", type=Path, default=Path('1_hd_ffpe/13_PD1/data/pd1_merged.assemble_clone_sequence.full.85.txt'))
    p_plot.add_argument("--bcr-file", type=Path, default=Path('1_hd_ffpe/13_PD1/data/pd1_merged.bcr.share.tsv'))
    p_plot.add_argument("--niche-stats-file", type=Path, default=Path('1_hd_ffpe/13_PD1/_temp/niche_fisher_stats.tsv'))
    p_plot.add_argument("--dice-dir", type=Path, default=Path('1_hd_ffpe/13_PD1/_temp'))
    p_plot.add_argument("--barcode-mapping-file", type=Path, default=None)
    p_plot.add_argument("--figure-dir", type=Path, default=Path('1_hd_ffpe/13_PD1/figures/Fig 4.'))
    p_plot.add_argument("--responder-patients", nargs="+", default=None)
    p_plot.add_argument("--top-n-each", type=int, default=5)
    p_plot.add_argument("--dendrogram-cluster", default=None)
    p_plot.set_defaults(func=cmd_plot)

    return parser


def _fill_sample_defaults(args: argparse.Namespace) -> argparse.Namespace:
    """Apply Local-config sample IDs when CLI omitted them."""
    if hasattr(args, "barcode_mapping_file") and args.barcode_mapping_file is None:
        args.barcode_mapping_file = BARCODE_MAPPING_FILE
    if hasattr(args, "responder_patients") and args.responder_patients is None:
        args.responder_patients = list(RESPONDER_PATIENTS)
    return args


def main() -> None:
    # Runtime constants (override defaults here rather than in library modules).
    PD1_DATA = _resolve('1_hd_ffpe/13_PD1/data')
    PD1_FIGURES = _resolve('1_hd_ffpe/13_PD1/figures/Fig 4.')
    PD1_TEMP = _resolve('1_hd_ffpe/13_PD1/_temp')
    SPATIAL_PIPELINE = _resolve('spatial_pipeline')
    MIXCR_FR4_TABLE = SPATIAL_PIPELINE / "scripts/seqences_2.txt"
    ASSEMBLY = {
        "min_max_freq": 0.5,
        "max_gap_freq": 0.5,
        "confident_alignment_weight": 20.0,
        "n_workers": 16,
    }
    NT_CLUSTER = {"threshold": 0.6, "multiprocess_threshold": 300, "alignment_n_workers": 8}
    AA_CLUSTER = {"threshold": 4.5, "length_range": (0, 50)}
    DICE = {"barcode_col": "sample_barcode_008um"}
    NICHE = {
        "before_malignant_keyword": "Malignant",
        "after_target_niches": ("B Cell Aggregates", "TLS Like Aggregates"),
    }

    parser = build_parser()
    # Inject main()-level constants into subparser defaults.
    for sub in parser._subparsers._actions[0].choices.values():  # type: ignore[attr-defined]
        sub.set_defaults(
            bcr_file=PD1_DATA / "pd1_merged.bcr.share.tsv",
            spatial_dir=SPATIAL_PIPELINE,
            mixcr_fr4_table=MIXCR_FR4_TABLE,
            consensus_file=PD1_DATA / "pd1_merged.assemble_clone_sequence.full.j.txt",
            annotated_file=PD1_DATA / "pd1_merged.assemble_clone_sequence.full.85.txt",
            figure_dir=PD1_FIGURES,
            dice_dir=PD1_TEMP,
        )
        if sub.prog.endswith("assemble"):
            sub.set_defaults(
                min_max_freq=ASSEMBLY["min_max_freq"],
                max_gap_freq=ASSEMBLY["max_gap_freq"],
                confident_alignment_weight=ASSEMBLY["confident_alignment_weight"],
                n_workers=ASSEMBLY["n_workers"],
                bcr_file=PD1_DATA / "pd1_merged.bcr.tsv",
            )
        if sub.prog.endswith("cluster-nt"):
            sub.set_defaults(
                nt_cluster_threshold=NT_CLUSTER["threshold"],
                multiprocess_threshold=NT_CLUSTER["multiprocess_threshold"],
                alignment_n_workers=NT_CLUSTER["alignment_n_workers"],
            )
        if sub.prog.endswith("cluster-aa"):
            sub.set_defaults(
                aa_cluster_threshold=AA_CLUSTER["threshold"],
                aa_min_length=AA_CLUSTER["length_range"][0],
                aa_max_length=AA_CLUSTER["length_range"][1],
            )
        if sub.prog.endswith("dice"):
            sub.set_defaults(barcode_col=DICE["barcode_col"])

    args = _resolve_arg_paths(_fill_sample_defaults(parser.parse_args()))
    args.func(args)


if __name__ == "__main__":
    main()
