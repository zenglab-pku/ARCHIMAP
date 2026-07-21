# ARCHIMAP

This is the official repository for ARCHIMAP analysis pipeline and analysis codes.



### Preprocessing





### Analysis

#### Figure 1

| `script_list.txt` block | Module directory | Source notebooks |
|-------------------------|------------------|------------------|
| Benchmarking | [`Fig 1./Benchmarking/`](Fig%201./Benchmarking/) | `A_benchmarking_*.ipynb`, `D_benchmark_rescue.ipynb` |
| XL spatial | [`Fig 1./XL_spatial/`](Fig%201./XL_spatial/) | `14_XL/A_benchmark_cdr123`, `A_microbiome`, `A_segmentation`, `B_cluster_cellcharter*`, `E_bcr_family_lineage_distance` |
| RCTD | [`Fig 1./RCTD/`](Fig%201./RCTD/) | `14_XL/F_06`, `F_04`, `F_smoke_test_rctd.R` |
| Bulk | [`Fig 1./Bulk/`](Fig%201./Bulk/) | `14_XL/H_bulk_analysis`, `H_bulk_combine_analysis` |
| Microbiome validation | [`Fig 1./Microbiome_validation/`](Fig%201./Microbiome_validation/) | `13_PD1/N_microbiome_align`, `N_microbiome_IF` |
| Lineage (existing) | [`Fig 1./Lineage/`](Fig%201./Lineage/) | `14_XL/C_bcr_family_lineage_tree*` |

```bash
cd "Fig 1./Benchmarking" && python run_benchmark.py chain --plot
cd "Fig 1./Lineage"     && python run_bcr_lineage_pipeline.py consensus
```

---

#### Figure 2

| Block | Module directory | Source notebooks |
|-------|------------------|------------------|
| TLS hierarchy | [`Fig 2./TLS_hierarchy/`](Fig%202./TLS_hierarchy/) | `C_tumor_infiltration_*`, `D_lymph_node_*` (6 notebooks) |
| DEG / phenotype | [`Fig 2./TLS_deg_phenotype/`](Fig%202./TLS_deg_phenotype/) | `E_deg_*`, `E_lymph_node_*`, `E_phenotype_*` (7 notebooks) |

```bash
cd "Fig 2./TLS_hierarchy"     && python run_tls_hierarchy.py hierarchy --sample libHD078C8
cd "Fig 2./TLS_deg_phenotype" && python run_tls_deg_phenotype.py max-tls --sample libHD078C8
```

---

#### Figure 3

| Block | Module directory | Source notebooks |
|-------|------------------|------------------|
| Pre/post expansion | [`Fig 3./Pre_post_expansion/`](Fig%203./Pre_post_expansion/) | `A_pre_post_*`, `C_cluster_clone_hiearchy`, `H_tpex_pre_post` |
| Microbiome phenotype | [`Fig 3./Microbiome_phenotype/`](Fig%203./Microbiome_phenotype/) | `I_microbiome_bcr_phenotype*` (4 notebooks) |
| NMF / lineage / response | [`Fig 3./NMF_lineage_response/`](Fig%203./NMF_lineage_response/) | `G_nmf_t_cell_bins`, `H_lineage_pre_post`, `M_response_within_shared` |

```bash
cd "Fig 3./Pre_post_expansion"   && python run_pre_post_expansion.py --step all
cd "Fig 3./NMF_lineage_response" && python run_nmf_lineage_response.py nmf --plot
```

---

#### Figure 4

| Block | Module directory | Source notebooks |
|-------|------------------|------------------|
| Antibody | [`Fig 4./Antibody/`](Fig%204./Antibody/) | `M_assemble_clone_sequence*`, `N_clone_family_antibody_plot` |

```bash
cd "Fig 4./Antibody" && python run_antibody.py assemble --plot
```

---

#### Figure 5

| Block | Module directory | Source notebooks |
|-------|------------------|------------------|
| Abundance | [`Fig 5./Microbiome_abundance/`](Fig%205./Microbiome_abundance/) | `E_microbiome_abundance*` |
| Ligand–receptor | [`Fig 5./Microbiome_LR/`](Fig%205./Microbiome_LR/) | `K_microbiome_ligand_receptor` |
| Cell / niche | [`Fig 5./Microbiome_cell/`](Fig%205./Microbiome_cell/) | `K_microbiome_to_cell*` |
| Phylogeny / FAPROTAX | [`Fig 5./Microbiome_phylo/`](Fig%205./Microbiome_phylo/) | `L_microbiome_phylo`, `L_output_faprotax` |

```bash
cd "Fig 5./Microbiome_abundance" && python run_microbiome_abundance.py ingest --plot
cd "Fig 5./Microbiome_phylo"     && python run_microbiome_phylo.py phylo
```

---

#### Figure 6

| Block | Module directory | Source notebooks |
|-------|------------------|------------------|
| Clone spatial | [`Fig 6./Clone_spatial/`](Fig%206./Clone_spatial/) | `A_clone_plot_roi`, `A_clone_cd38_plot`, `H_cd38_tcr_phenotype` |
| WES | [`Fig 6./WES/`](Fig%206./WES/) | `E_wes_analysis`, `E_wes_analysis_go` |
| Embedding | [`Fig 6./Embedding/`](Fig%206./Embedding/) | `G_clone_embedding_all`, `F_clone_embedding_phate` |

```bash
cd "Fig 6./Clone_spatial" && python run_clone_spatial.py spatial --plot
cd "Fig 6./Embedding"     && python run_embedding.py phate --plot
```