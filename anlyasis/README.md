# ARCHIMAP Analysis Modules

Refactored from `/home/wpy/spatialbcr/1_hd_ffpe/`, organized by Figure.
Each Figure directory is **flat** — no subfolders. Groups from `script_list.txt`
(blank-line separated) are numbered `1_`, `2_`, `3_`, …

## File naming

| Suffix | Role |
|--------|------|
| `N_topic.py` | Analysis / stats / preprocessing (no plotting) |
| `N_topic_plot.py` | Figure generation |
| `N_topic_run.py` | CLI entry point; paths and hyperparameters in `main()` |

Because module names start with digits, run scripts load siblings via
`import_module("N_topic")`. Run from the Figure directory:

```bash
cd "Fig 1."
python 1_benchmark_run.py chain --plot
```

## Local config & CLI defaults

Each `*_run.py` / `*_plot.py` keeps a **Local config** block near the top:

- `PROJECT_ROOT` — resolved from `__file__` (the `spatialbcr` repo root)
- `EXTERNAL_DATA_ROOT` — external mount; override with env `EXTERNAL_DATA_ROOT`
- **Sample IDs** (`SAMPLE`, `SAMPLES`, …) live only in this block
- Argparse path defaults are **relative** (e.g. `1_hd_ffpe/...`); resolved after parse
- Sample-related CLI args use `default=None` and are filled from Local config so `--help` does not print library IDs

---

## Figure 1

| Prefix | Topic |
|--------|-------|
| `1_` | benchmark |
| `2_` | xl_spatial |
| `3_` | rctd |
| `4_` | bulk |
| `5_` | microbiome_validation |
| `6_` | lineage |

## Figure 2

| Prefix | Topic |
|--------|-------|
| `1_` | tls_hierarchy |
| `2_` | tls_deg_phenotype |

## Figure 3

| Prefix | Topic |
|--------|-------|
| `1_` | pre_post_expansion |
| `2_` | microbiome_phenotype |
| `3_` | nmf_lineage_response |

## Figure 4

| Prefix | Topic |
|--------|-------|
| `1_` | antibody |

## Figure 5

| Prefix | Topic |
|--------|-------|
| `1_` | microbiome_abundance |
| `2_` | microbiome_lr |
| `3_` | microbiome_cell |
| `4_` | microbiome_phylo |

## Figure 6

| Prefix | Topic |
|--------|-------|
| `1_` | clone_spatial |
| `2_` | wes | `E_wes_analysis*` |
| `3_` | embedding | `G_clone_embedding_all`, `F_clone_embedding_phate` |
