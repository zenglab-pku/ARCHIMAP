# ARCHIMAP

This is the official repository for ARCHIMAP analysis pipeline and analysis codes.



### Preprocessing






### Analysis

#### Figure 1

| `script_list.txt` block | Module directory | Description |
|-------------------------|------------------|-------------|
| Benchmarking | [`Fig 1./Benchmarking/`](Fig%201./Benchmarking/) | Benchmark CDR123 recovery, chain detection, and rescue performance |
| XL spatial | [`Fig 1./XL_spatial/`](Fig%201./XL_spatial/) | Spatial Visium HD analysis of XL samples: microbiome, segmentation, CellCharter niches, and BCR lineage distance |
| RCTD | [`Fig 1./RCTD/`](Fig%201./RCTD/) | RCTD cell-type deconvolution on Visium HD bins |
| Bulk | [`Fig 1./Bulk/`](Fig%201./Bulk/) | Bulk vs spatial TBCR repertoire comparison |
| Microbiome validation | [`Fig 1./Microbiome_validation/`](Fig%201./Microbiome_validation/) | Orthogonal validation of spatial microbiome calls (alignment / IF) |
| Lineage (existing) | [`Fig 1./Lineage/`](Fig%201./Lineage/) | BCR clonal lineage tree construction and visualization |

```bash
cd "Fig 1./Benchmarking" && python run_benchmark.py chain --plot
cd "Fig 1./Lineage"     && python run_bcr_lineage_pipeline.py consensus
```

---

#### Figure 2

| Block | Module directory | Description |
|-------|------------------|-------------|
| TLS hierarchy | [`Fig 2./TLS_hierarchy/`](Fig%202./TLS_hierarchy/) | TLS spatial hierarchy relative to tumor infiltration and lymph-node references |
| DEG / phenotype | [`Fig 2./TLS_deg_phenotype/`](Fig%202./TLS_deg_phenotype/) | Differential expression and phenotypic characterization of TLS niches |

```bash
cd "Fig 2./TLS_hierarchy"     && python run_tls_hierarchy.py hierarchy --sample libHD078C8
cd "Fig 2./TLS_deg_phenotype" && python run_tls_deg_phenotype.py max-tls --sample libHD078C8
```

---

#### Figure 3

| Block | Module directory | Description |
|-------|------------------|-------------|
| Pre/post expansion | [`Fig 3./Pre_post_expansion/`](Fig%203./Pre_post_expansion/) | Pre- vs post-treatment clonal expansion and Tpex-related analyses |
| Microbiome phenotype | [`Fig 3./Microbiome_phenotype/`](Fig%203./Microbiome_phenotype/) | Linking spatial microbiome signals to BCR clonal phenotypes |
| NMF / lineage / response | [`Fig 3./NMF_lineage_response/`](Fig%203./NMF_lineage_response/) | NMF T-cell programs, lineage dynamics, and response-associated sharing |

```bash
cd "Fig 3./Pre_post_expansion"   && python run_pre_post_expansion.py --step all
cd "Fig 3./NMF_lineage_response" && python run_nmf_lineage_response.py nmf --plot
```

---

#### Figure 4

| Block | Module directory | Description |
|-------|------------------|-------------|
| Antibody | [`Fig 4./Antibody/`](Fig%204./Antibody/) | Clone consensus sequence assembly and antibody-family visualization |

```bash
cd "Fig 4./Antibody" && python run_antibody.py assemble --plot
```

---

#### Figure 5

| Block | Module directory | Description |
|-------|------------------|-------------|
| Abundance | [`Fig 5./Microbiome_abundance/`](Fig%205./Microbiome_abundance/) | Spatial microbiome abundance quantification and plotting |
| Ligand–receptor | [`Fig 5./Microbiome_LR/`](Fig%205./Microbiome_LR/) | Microbiome–host ligand–receptor interaction analysis |
| Cell / niche | [`Fig 5./Microbiome_cell/`](Fig%205./Microbiome_cell/) | Mapping microbiome signals to cell types and spatial niches |
| Phylogeny / FAPROTAX | [`Fig 5./Microbiome_phylo/`](Fig%205./Microbiome_phylo/) | Phylogenetic placement and FAPROTAX functional annotation |

```bash
cd "Fig 5./Microbiome_abundance" && python run_microbiome_abundance.py ingest --plot
cd "Fig 5./Microbiome_phylo"     && python run_microbiome_phylo.py phylo
```

---

#### Figure 6

| Block | Module directory | Description |
|-------|------------------|-------------|
| Clone spatial | [`Fig 6./Clone_spatial/`](Fig%206./Clone_spatial/) | Spatial mapping of expanded clones and CD38/TCR phenotype overlays |
| WES | [`Fig 6./WES/`](Fig%206./WES/) | Whole-exome analysis and GO enrichment for clone-associated variants |
| Embedding | [`Fig 6./Embedding/`](Fig%206./Embedding/) | Clone embedding visualizations (e.g. PHATE) across samples |

```bash
cd "Fig 6./Clone_spatial" && python run_clone_spatial.py spatial --plot
cd "Fig 6./Embedding"     && python run_embedding.py phate --plot
```
