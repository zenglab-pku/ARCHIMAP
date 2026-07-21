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

| Prefix | Topic | Source (`script_list` block) |
|--------|-------|------------------------------|
| `1_` | benchmark | `A_benchmarking_*`, `D_benchmark_rescue` |
| `2_` | xl_spatial | `14_XL/A_*`, `B_cluster_*`, `E_bcr_family_lineage_distance` |
| `3_` | rctd | `F_06`, `F_04`, `F_smoke_test_rctd.R` |
| `4_` | bulk | `H_bulk_*` |
| `5_` | microbiome_validation | `N_microbiome_align`, `N_microbiome_IF` |
| `6_` | lineage | BCR clone-family lineage tree pipeline |

## Figure 2

| Prefix | Topic | Source |
|--------|-------|--------|
| `1_` | tls_hierarchy | `C_tumor_infiltration_*`, `D_lymph_node_*` |
| `2_` | tls_deg_phenotype | `E_deg_*`, `E_lymph_node_*`, `E_phenotype_*` |

## Figure 3

| Prefix | Topic | Source |
|--------|-------|--------|
| `1_` | pre_post_expansion | `A_pre_post_*`, `C_cluster_clone_hiearchy`, `H_tpex_pre_post` |
| `2_` | microbiome_phenotype | `I_microbiome_bcr_phenotype*` |
| `3_` | nmf_lineage_response | `G_nmf_t_cell_bins`, `H_lineage_pre_post`, `M_response_within_shared` |

## Figure 4

| Prefix | Topic | Source |
|--------|-------|--------|
| `1_` | antibody | `M_assemble_clone_sequence*`, `N_clone_family_antibody_plot` |

## Figure 5

| Prefix | Topic | Source |
|--------|-------|--------|
| `1_` | microbiome_abundance | `E_microbiome_abundance*` |
| `2_` | microbiome_lr | `K_microbiome_ligand_receptor` |
| `3_` | microbiome_cell | `K_microbiome_to_cell*`, `K_microbiome_pre_post` |
| `4_` | microbiome_phylo | `L_microbiome_phylo`, `L_output_faprotax` |

## Figure 6

| Prefix | Topic | Source |
|--------|-------|--------|
| `1_` | clone_spatial | `A_clone_plot_roi`, `A_clone_cd38_plot`, `H_cd38_tcr_phenotype` |
| `2_` | wes | `E_wes_analysis*` |
| `3_` | embedding | `G_clone_embedding_all`, `F_clone_embedding_phate` |
