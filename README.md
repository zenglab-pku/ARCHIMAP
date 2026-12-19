# ARCHIMAP

ARCHIMAP code repository is a spatial transcriptomic analysis codebase for simultaneous profiling of the transcriptome, immune repertoires (TCR/BCR), and microbiota from Visium HD FFPE tissues.

This repository contains:

- `pipeline/`: preprocessing of TCR/BCR and microbiome reads, spatial barcode assignment, and clone definition
- `anlyasis/`: figure-level analysis and plotting scripts used in the manuscript
- `data/`: reference tables for MiXCR/RepSeqIO and SILVA taxonomy

Manuscript: *In situ Discovery of Immune Repertoire Reveals Antitumor Immunity and Therapeutic Antibodies*.

License: MIT (`LICENSE`).

---

## 1. System requirements

### Operating systems

The preprocessing pipeline is written for a Unix shell. Analysis in this workspace was run on the Linux workstation described below.

| Supported OS | Tested OS |
|--------------|-----------|
| Linux (x86_64) | CentOS Linux 7 (Core), kernel `3.10.0-1160.el7.x86_64` |

Host name of the tested machine: `io`. System C library: glibc 2.17. System compiler: GCC 4.8.5.

A normal desktop or workstation is sufficient for installation and the demo. Full Visium HD samples are more demanding (see hardware below).

### Tested workstation

| Resource | Value on the tested machine |
|----------|-----------------------------|
| CPU | 2 x Intel Xeon Silver 4316 @ 2.30 GHz |
| Cores / threads | 40 cores, 80 threads (2 sockets, 20 cores/socket, 2 threads/core) |
| NUMA | 2 nodes |
| RAM | 251 GB, no swap |
| GPU | No NVIDIA GPU (`nvidia-smi` unavailable; only onboard Matrox G200eW3). `torch.cuda.is_available()` is `False` in the `scanpy` environment |
| Root disk | 557 GB (`/`) |
| Home / work disk | 88 TB (`/home`) |
| Shared data disk | 201 TB NFS mount (`/data200T`) |
| Extra local disk | 15 TB (`/data02`) |

### Software dependencies and versions

Versions below are those installed on the tested workstation, including the Conda environment `scanpy` used for spatial transcriptomic analysis.

#### Core languages and package managers

| Software | Version on tested machine | Role |
|----------|---------------------------|------|
| Python (`scanpy` env) | 3.12.5 (conda-forge) | Spatial transcriptomic analysis, notebooks, and figure scripts |
| Python (`bcr` env) | 3.12.9 | TCR/BCR preprocessing helpers |
| Python (`gatk` env) | 3.13.5 | Microbiome preprocessing helpers |
| Python (`cellcharter` env) | 3.10.14 | CellCharter spatial domain analysis |
| Python (`phate` env) | 3.7.12 | PHATE clone embedding |
| R (base / default `PATH`) | 4.5.2 | Default R on this machine |
| R (`rctd` env) | 4.3.3 | RCTD / spacexr |
| Conda | 24.11.3 | Environment management (`/home/wpy/miniconda3`) |
| Mamba | 2.9.0 | Faster Conda solver; used by lineage alignment (`mamba run -n bcr clustalo`) |
| Bash | 4.2.46(2)-release | `pipeline/process_bam.sh` |
| pip (`scanpy` env) | 24.0 | Python package installer inside `scanpy` |
| Java (system) | OpenJDK 1.8.0_262 | System Java |
| Java (`bcr` env) | OpenJDK 23.0.2 | MiXCR runtime |

`list[str]` type hints in the Python scripts require Python 3.9 or later. The tested `scanpy` environment uses Python 3.12.5.

#### Preprocessing tools

| Software | Version on tested machine | Location / environment | Role |
|----------|---------------------------|------------------------|------|
| Space Ranger | 4.0.1 (also installed: 2.0.1, 3.0.0, 3.1.2, 4.1.0) | `/home/apps/spaceranger-4.0.1`; default `PATH` currently resolves to 3.0.0 | Map Visium HD FASTQ, produce BAM (`--output-bam`), tissue positions, and optional cell segmentation |
| Cutadapt | 5.0 | Conda env `bcr` | Probe capture and poly-A/T trimming |
| MiXCR | 4.7.0 (RepSeq.IO 2.5.0) | Conda env `bcr` | TCR/BCR alignment (`align`, `exportAlignments`). Academic license required |
| SAMtools | 1.21 (htslib 1.21) | Conda envs `bcr` and `gatk` | Extract spatial barcodes and UMIs from the Space Ranger BAM |
| seqtk | 1.4-r122 | Conda env `gatk` | Length filter of microbiome reads |
| STAR | 2.7.1a | Conda env `gatk` | Remove human-mapping microbiome reads |
| Kraken2 | 2.1.3 | Conda env `gatk` | Taxonomic assignment of 16S/18S reads |
| GATK | 4.3.0.0 | Conda env `gatk` | Listed by the microbiome pipeline environment |
| Clustal Omega | 1.2.4 | Conda env `bcr` | Multiple sequence alignment for BCR lineage trees |

WES command-line tools (`pbrun`, `vep`, `vcf2maf`) were not found on `PATH` of the tested machine.

#### Conda environment `scanpy`

Spatial transcriptomic analysis, Scanpy/Squidpy notebooks, and most figure-level Python scripts use the Conda environment `scanpy`.

| Item | Value |
|------|-------|
| Environment name | `scanpy` |
| Prefix | `/home/wpy/miniconda3/envs/scanpy` |
| Python | 3.12.5 |
| Jupyter kernel | `scanpy` (`/home/wpy/.local/share/jupyter/kernels/scanpy`) |
| Environment size | 12 GB |
| Conda packages listed | 807 entries from `conda list -n scanpy` |
| Installed Python distributions | 462 |

Activate it with:

```bash
conda activate scanpy
```

Runtime imports in this environment report:

| Package | Imported version |
|---------|------------------|
| scanpy | 1.9.8 |
| anndata | 0.10.8 |
| squidpy | 1.2.2 |
| pandas | 2.2.2 |
| numpy | 1.26.4 |
| scipy | 1.13.1 |
| scikit-learn | 1.4.2 |
| matplotlib | 3.10.0 |
| torch | 2.1.2.post4 (CPU build; CUDA not available) |

The same environment also contains extra distribution metadata for matplotlib 3.8.0 and torch 2.3.0. The versions used at runtime are matplotlib 3.10.0 and torch 2.1.2.post4.

#### Python packages in `scanpy` used by this repository

| Package | Version in `scanpy` | Used by |
|---------|---------------------|---------|
| pandas | 2.2.2 | Pipeline and analysis |
| numpy | 1.26.4 | Pipeline and analysis |
| biopython | 1.85 | Clone definition, consensus assembly, lineage trees |
| tqdm | 4.66.4 | Progress bars |
| pyarrow | 16.1.0 | Spatial parquet tables |
| scanpy | 1.9.8 | Spatial transcriptomic analysis |
| anndata | 0.10.8 | AnnData objects |
| scipy | 1.13.1 | Statistics and clustering |
| scikit-learn | 1.4.2 | DBSCAN, LDA, NMF, KNN |
| matplotlib | 3.10.0 | Figures |
| seaborn | 0.13.2 | Figures |
| geopandas | 0.14.4 | Segmentation polygons |
| shapely | 2.0.4 | Spatial geometry |
| statsmodels | 0.14.1 | ANOVA, OLS, Tukey tests |
| networkx | 3.3 | BCR lineage graphs |
| umap-learn | 0.5.5 | NMF program UMAP |
| gseapy | 1.1.3 | Gene-set enrichment |
| pillow | 10.4.0 | Tissue image overlays |
| adjustText | 1.2.0 | Figure labels |
| matplotlib-venn | 1.1.1 | Chain-overlap Venn diagrams |
| scikit-image | 0.22.0 | FISH / microbiome SSIM |
| plotly | 5.22.0 | Selected Figure 3 plots |
| PyYAML | 6.0.1 | RCTD configuration |
| consensusclustering | 0.2.3 | NMF consensus clustering |
| h5py | 3.11.0 | HDF5 / AnnData storage |
| numba | 0.60.0 | Scanpy acceleration |
| leidenalg | 0.10.2 | Leiden clustering |
| python-igraph | 0.11.9 | Graph backend for Leiden |
| louvain | 0.8.2 | Louvain clustering |
| harmonypy | 0.0.10 | Batch correction |
| scikit-misc | 0.4.0 | Scanpy highly variable genes (`seurat_v3`) |
| jupyter | 1.0.0 | Notebook environment |
| ipykernel | 6.29.3 | Jupyter kernel `scanpy` |

`phate` is not installed in `scanpy`. Clone PHATE embedding uses the separate Conda environment `phate` (Python 3.7.12, phate 1.0.11).

#### Additional packages in `scanpy` used to generate manuscript inputs

These packages produce clustered AnnData objects consumed by `anlyasis/`. They are installed in the tested `scanpy` environment unless noted.

| Software | Version on tested machine | Environment |
|----------|---------------------------|-------------|
| Squidpy | 1.2.2 | `scanpy` |
| scvi-tools | 1.1.5 | `scanpy` |
| muon | 0.1.6 | `scanpy` |
| mudata | 0.2.4 | `scanpy` |
| decoupler | 1.7.0 | `scanpy` |
| liana | 0.1.9 | `scanpy` |
| pertpy | 0.7.0 | `scanpy` |
| omnipath | 1.0.8 | `scanpy` |
| commot | 0.0.3 | `scanpy` |
| pydeseq2 | 0.5.0 | `scanpy` |
| scrublet | 0.2.3 | `scanpy` |
| PySAL / libpysal | pysal 23.7 / libpysal 4.11.0 | `scanpy` |
| esda | 2.5.1 | `scanpy` |
| torch | 2.1.2.post4 | `scanpy` |
| jax / jaxlib | 0.4.30 | `scanpy` |
| pytorch-lightning | 2.3.3 | `scanpy` |
| CellCharter | 0.2.0 | separate env `cellcharter` (Python 3.10.14; scanpy 1.10.1; squidpy 1.4.1; scvi-tools 0.20.3) |
| Clustal Omega (`clustalo`) | 1.2.4 | `bcr` |
| spacexr (RCTD) | 2.2.1 | R env `rctd` (R 4.3.3; Matrix 1.6.5; Seurat 4.4.0; ggplot2 3.5.2) |
| ape | not installed in `rctd` | install separately if phylogeny scripts are required |
| FAPROTAX | not present as a Python package in `scanpy` | external functional annotation table |
| NicheNet ligand-receptor resources | used as input tables | not a `scanpy` Python package |

#### Other analysis packages present in `scanpy`

| Package | Version |
|---------|---------|
| dask | 2024.5.1 |
| zarr | 2.18.2 |
| xarray | 2024.3.0 |
| opencv-python | 4.10.0 |
| tifffile | 2024.5.10 |
| imageio | 2.34.1 |
| fiona | 1.9.6 |
| rasterio | 1.3.9 |
| pyproj | 3.6.1 |
| scikit-bio | 0.6.2 |
| biom-format | 2.1.16 |
| ete3 | 3.1.3 |
| toytree | 3.0.3 |
| shap | 0.45.1 |
| statannotations | 0.5.0 |
| plotnine | 0.13.6 |
| session-info | 1.0.0 |
| notebook | 7.1.3 |
| jupyterlab | 4.1.8 |

#### Related Conda environments on the tested machine

| Environment | Purpose |
|-------------|---------|
| `scanpy` | Default Python environment for spatial transcriptomic analysis |
| `bcr` | Cutadapt 5.0, MiXCR 4.7.0, SAMtools 1.21, Clustal Omega 1.2.4 |
| `gatk` | seqtk 1.4-r122, STAR 2.7.1a, Kraken2 2.1.3, GATK 4.3.0.0 |
| `rctd` | R 4.3.3 and spacexr 2.2.1 |
| `cellcharter` | CellCharter 0.2.0 |
| `phate` | PHATE 1.0.11 |

#### WES-related tools (Figure 6 only)

These tools are listed in the manuscript Methods. They were not found on `PATH` of the tested workstation.

| Software | Version in Methods |
|----------|--------------------|
| NVIDIA Parabricks | 4.3.0 |
| VEP | 102.0 |
| vcf2maf | 1.6.20 |
| FACETS | 0.6.1 |

### Hardware

Non-standard hardware is not required for installation, the demo, or figure-level analysis. The tested workstation has 80 CPU threads and 251 GB RAM, and no NVIDIA GPU.

Recommended resources:

| Task | CPU | RAM | Disk | GPU |
|------|-----|-----|------|-----|
| Install + demo | 4+ cores | 16 GB | 20 GB free | Not required |
| One full Visium HD TCR/BCR sample | 16-32 cores | 64 GB minimum; `process_bam.sh` currently requests 200 GB Java heap for MiXCR | 100+ GB per sample | Not required |
| Microbiome pipeline | 16-32 cores | 64 GB; STAR/Kraken2 databases need additional RAM | SILVA Kraken2 database (~several GB to tens of GB) | Not required |
| Figure analysis | 8+ cores | 32 GB | Depends on AnnData / clone tables | Not required |
| WES (Figure 6) | -- | -- | -- | NVIDIA GPU if using Parabricks |

The tested machine exceeds the CPU and RAM recommendations for preprocessing and figure analysis. `pipeline/process_bam.sh` uses 8 Cutadapt threads, 32 MiXCR/STAR/Kraken2 threads, and 18 SAMtools threads. Reduce these values on a smaller machine.

### Reference data included in this repository

| File | Description |
|------|-------------|
| `data/mixcr/repseqio.v5.1.json` | RepSeqIO v5.1 human V(D)J library |
| `data/mixcr/sequences_cdr.txt` | Germline CDR1/CDR2 reference sequences |
| `data/kraken/tax_slv_ssu_138.1.txt` | SILVA SSU 138.1 taxonomy table |

External resources that must be downloaded separately:

- Space Ranger and the GRCh38 Visium HD reference
- MiXCR and its license
- SILVA Kraken2 database, for example  
`https://www.arb-silva.de/fileadmin/silva_databases/current/Kraken2/`
- Probe sequence lists used by Cutadapt (one sequence per line)

---

## 2. Installation guide

### 2.1 Clone the repository

```bash
git clone https://github.com/zenglab-pku/ARCHIMAP.git
cd ARCHIMAP
```

### 2.2 Use or recreate the Python environment `scanpy`

On the tested workstation, activate the existing environment:

```bash
conda activate scanpy
python -c "import scanpy, squidpy, pandas, numpy, Bio, sklearn; print(scanpy.__version__)"
```

To recreate a matching environment on another machine:

```bash
conda create -n scanpy python=3.12.5 -y
conda activate scanpy

pip install \
  pandas==2.2.2 numpy==1.26.4 biopython==1.85 tqdm==4.66.4 pyarrow==16.1.0 \
  scanpy==1.9.8 anndata==0.10.8 scipy==1.13.1 scikit-learn==1.4.2 \
  matplotlib==3.10.0 seaborn==0.13.2 geopandas==0.14.4 shapely==2.0.4 \
  statsmodels==0.14.1 networkx==3.3 umap-learn==0.5.5 \
  gseapy==1.1.3 pillow==10.4.0 adjustText==1.2.0 matplotlib-venn==1.1.1 \
  scikit-image==0.22.0 plotly==5.22.0 pyyaml==6.0.1 consensusclustering==0.2.3 \
  squidpy==1.2.2 scvi-tools==1.1.5 h5py==3.11.0 leidenalg==0.10.2 \
  python-igraph==0.11.9 harmonypy==0.0.10 scikit-misc==0.4.0 \
  jupyter==1.0.0 ipykernel==6.29.3
```

PHATE is installed separately:

```bash
conda create -n phate python=3.7.12 -y
conda activate phate
pip install phate==1.0.11
```

CellCharter is installed separately:

```bash
conda create -n cellcharter python=3.10.14 -y
conda activate cellcharter
pip install cellcharter==0.2.0
```

### 2.3 Install preprocessing tools

On the tested workstation these tools already live in Conda environments `bcr` and `gatk`, and Space Ranger 4.0.1 is installed under `/home/apps/spaceranger-4.0.1`. Put Space Ranger 4.0.1 on `PATH` before running Visium HD mapping, because the default `spaceranger` command currently resolves to 3.0.0.

`pipeline/process_bam.sh` currently expects two Conda environments:

- `bcr`: Cutadapt, MiXCR, SAMtools, and the Python packages used for barcode parsing
- `gatk`: seqtk, STAR, and Kraken2

Create them, or edit the `tbcr_env` and `gatk_env` variables at the top of `pipeline/process_bam.sh`.

Example matching the tested versions:

```bash
conda create -n bcr python=3.12 -y
conda activate bcr
conda install -c bioconda -c conda-forge cutadapt=5.0 samtools=1.21 pandas numpy -y
# Install MiXCR 4.7.0 and activate the license:
# mixcr activate-license
conda install -c bioconda -c conda-forge clustalo=1.2.4 -y

conda create -n gatk python=3.13 -y
conda activate gatk
conda install -c bioconda -c conda-forge seqtk star=2.7.1a kraken2=2.1.3 gatk4=4.3.0.0 samtools=1.21 -y
```

### 2.4 Install R dependencies (RCTD and optional phylogeny)

On the tested workstation, RCTD is installed in Conda environment `rctd`:

```bash
conda activate rctd
Rscript -e 'library(spacexr); packageVersion("spacexr")'
```

To recreate it:

```bash
conda create -n rctd r-base=4.3.3 -y
conda activate rctd
conda install -c conda-forge -c bioconda r-matrix r-spacexr r-ape -y
```

`ape` is required by optional phylogeny scripts and was not installed in the tested `rctd` environment.

### 2.5 Point the scripts at local paths

Several scripts still contain laboratory-specific defaults. Update them before running on a new machine.

1. In `pipeline/define_clone_redo.py` and `pipeline/define_clone_pair.py`, set `MIXCR_FR4_SEQ_TABLE` to a local FR4 reference table with columns `FR4` and `FR4_probe`.
2. In `pipeline/process_bam.sh`, set:
   - `--genomeDir` to the local GRCh38 STAR index
   - `--db` to the local SILVA Kraken2 database
   - Conda environment names if they differ from `bcr` and `gatk`
3. In each `anlyasis/Fig */*_run.py` file, edit the **Local config** block, or pass absolute paths on the command line. Relative paths that start with `VisiumHD/`, `archimap/`, or `data/hd/` are resolved against `EXTERNAL_DATA_ROOT` (default `/data200T`). Override with:

```bash
export EXTERNAL_DATA_ROOT=/path/to/your/data
```

On the tested workstation, manuscript-scale data are stored on `/data200T`.

### 2.6 Verify the installation

```bash
conda activate scanpy
python -c "import pandas, numpy, Bio, scanpy, sklearn, squidpy; print('scanpy env ok', scanpy.__version__)"

conda activate bcr
cutadapt --version
mixcr --version
samtools --version
clustalo --version

conda activate gatk
STAR --version
kraken2 --version
seqtk
gatk --version

/home/apps/spaceranger-4.0.1/spaceranger --version

conda activate rctd
Rscript -e 'library(spacexr); packageVersion("spacexr")'

conda activate phate
python -c "import phate; print('phate', phate.__version__)"
```

### Typical install time

On a normal desktop computer with a broadband connection:

- Python/R environments: **15-25 minutes**
- Preprocessing tools (Space Ranger, MiXCR, STAR, Kraken2) and reference downloads: **30-90 minutes**, depending on network speed and whether the SILVA Kraken2 database is built locally

Total typical install time: **about 1-2 hours**.

The existing `scanpy` environment on the tested workstation occupies about 12 GB.

---

## 3. Demo

The current GitHub repository does not include raw FASTQ, BAM, or clone tables. Place a small demo sample in `demo/` before running this section. A suitable demo contains one Visium HD library with:

```text
demo/
  sample_R1.fastq.gz
  sample_R2.fastq.gz
  sample/outs/possorted_genome_bam.bam
  sample/outs/barcode_mappings.parquet
  probes/tbcr_probe_list.txt
  probes/bac_probe_list.txt
  refs/seqences_2.txt
```

`barcode_mappings.parquet` is produced by Space Ranger (`outs/barcode_mappings.parquet`) and must contain `barcode`, `pxl_row_in_fullres`, `pxl_col_in_fullres`, and `in_tissue`.

A subsample of 1-5% of reads is enough to demonstrate the pipeline on a normal desktop computer.

### 3.1 Demo: TCR/BCR preprocessing

```bash
conda activate scanpy
mkdir -p demo/tbcr_out

bash pipeline/process_bam.sh \
  -b demo/sample/outs/possorted_genome_bam.bam \
  -p demo/sample_R1.fastq.gz \
  -q demo/sample_R2.fastq.gz \
  -o demo/tbcr_out/demo_sample \
  -l demo/probes/tbcr_probe_list.txt
```

This step:

1. Keeps read pairs containing a TCR/BCR FR4 probe (Cutadapt, `min_overlap=25`)
2. Trims 5' poly-T on R1 and 3' poly-A on R2
3. Aligns reads with MiXCR (`rna-seq`, human)
4. Extracts spatial barcode (`CB`) and UMI (`UR`) from the Space Ranger BAM

Expected intermediate files:

```text
demo/tbcr_out/demo_sample_R1.xcr.cleaned.fastq.gz
demo/tbcr_out/demo_sample_R2.xcr.cleaned.fastq.gz
demo/tbcr_out/demo_sample.vdjca
demo/tbcr_out/demo_sample.alignments.tsv
demo/tbcr_out/demo_sample.xcr.lst
demo/tbcr_out/demo_sample.xcr.barcode.txt
```

`demo_sample.alignments.tsv` contains MiXCR fields including `descrsR1`, `topChains`, `allVHitsWithScore`, `allJHitsWithScore`, `nSeqImputedCDR3`, and CDR1/CDR2/CDR3 coordinates.

### 3.2 Demo: clone definition

Edit `MIXCR_FR4_SEQ_TABLE` in `pipeline/define_clone_redo.py` so that it points to `demo/refs/seqences_2.txt`, then run:

```bash
conda activate scanpy
python pipeline/define_clone_redo.py \
  --global_work_dir demo/tbcr_out \
  --sample_prefix demo_sample \
  --spatial_file demo/sample/outs/barcode_mappings.parquet \
  --cpu_count 4 \
  --process_bar True
```

Expected output:

```text
demo/tbcr_out/demo_sample.xcr.spatial.tsv
demo/tbcr_out/demo_sample.redo.bcr.clone.tsv
demo/tbcr_out/demo_sample.redo.tcr.clone.tsv
```

Each clone table contains one row per retained read, with chain, J gene, CDR3, barcode, UMI, spatial coordinates, and a clone ID such as `IGHJ4_12`.

For paired pre/post samples, use `pipeline/define_clone_pair.py` after concatenating per-sample spatial tables:

```bash
python pipeline/define_clone_pair.py \
  --global_work_dir demo/tbcr_out \
  --sample_prefix sample_before,sample_after \
  --output_prefix patient01 \
  --cpu_count 4
```

Expected output:

```text
demo/tbcr_out/patient01.pair.bcr.clone.tsv
demo/tbcr_out/patient01.pair.tcr.clone.tsv
```

### 3.3 Demo: microbiome preprocessing

```bash
bash pipeline/process_bam.sh \
  -b demo/sample/outs/possorted_genome_bam.bam \
  -p demo/sample_R1.fastq.gz \
  -q demo/sample_R2.fastq.gz \
  -o demo/micro_out/demo_sample \
  -l demo/probes/bac_probe_list.txt \
  -s
```

`-n` must point to the spatial parquet when genus assignment is required. After Cutadapt, STAR, Kraken2, and barcode extraction, the expected final table is:

```text
demo/micro_out/demo_sample.micro.spatial.tsv
```

Columns: `readname`, `barcode`, `umi`, spatial coordinates, `in_tissue`, `is_mapped`, and `tax`.

### 3.4 Demo: downstream analysis command

After clone tables exist, a minimal analysis command is:

```bash
conda activate scanpy
cd "anlyasis/Fig 1."
python 1_benchmark_run.py chain --plot \
  --spatial-pipeline-dir ../../demo/tbcr_out \
  --output-csv ../../demo/chain_overlap.csv \
  --plot-output ../../demo/chain_overlap_bar.pdf
```

`--help` on any `*_run.py` script lists the available subcommands.

### Expected demo output

A successful demo produces:

1. Probe-filtered FASTQ files
2. A MiXCR alignment table
3. Spatial BCR and TCR clone tables
4. Optionally, a spatial microbiome table
5. A small summary CSV/PDF from the analysis command

Clone IDs and counts depend on the demo sample. The file names and column structure should match the lists above.

### Expected demo run time

On a normal desktop computer (8 cores, 16-32 GB RAM), using a 1-5% read subsample:

| Step | Typical time |
|------|----------------|
| TCR/BCR `process_bam.sh` | 10-30 minutes |
| `define_clone_redo.py` | 5-20 minutes |
| Microbiome `process_bam.sh` | 10-30 minutes |
| One analysis command | < 5 minutes |

A full Visium HD library typically takes **several hours** for TCR/BCR preprocessing and clone definition. The tested workstation (80 threads, 251 GB RAM) is larger than this desktop baseline.

---

## 4. Instructions for use

### 4.1 Input data

For each Visium HD library, prepare:

| Input | Source |
|-------|--------|
| Paired FASTQ (`R1`, `R2`) | Sequencer / Space Ranger input |
| `possorted_genome_bam.bam` | Space Ranger with `--output-bam` |
| `barcode_mappings.parquet` | Space Ranger `outs/` |
| Probe list | One capture sequence per line |
| Optional H&E / CytAssist image and scale factors | Space Ranger `outs/spatial/` |
| Optional 8 um / 16 um gene-expression matrices | Space Ranger `binned_outputs/` |

Run Space Ranger first:

```bash
/home/apps/spaceranger-4.0.1/spaceranger count \
  --id=sample_id \
  --transcriptome=/path/to/refdata-gex-GRCh38 \
  --fastqs=/path/to/fastqs \
  --image=/path/to/he_or_cytassist.tif \
  --output-bam=true
```

Use the Space Ranger version matching the manuscript (4.0.x) and keep `--output-bam`. On the tested workstation this binary is `/home/apps/spaceranger-4.0.1/spaceranger`.

### 4.2 Run ARCHIMAP on a new TCR/BCR library

```bash
# 1. Align TCR/BCR reads and attach spatial barcodes
bash pipeline/process_bam.sh \
  -b /path/to/sample/outs/possorted_genome_bam.bam \
  -p /path/to/sample_R1.fastq.gz \
  -q /path/to/sample_R2.fastq.gz \
  -o /path/to/tbcr_out/sample_id \
  -l /path/to/tbcr_probe_list.txt

# 2. Map barcodes to tissue coordinates and define clones
conda activate scanpy
python pipeline/define_clone_redo.py \
  --global_work_dir /path/to/tbcr_out \
  --sample_prefix sample_id \
  --spatial_file /path/to/sample/outs/barcode_mappings.parquet \
  --cpu_count 16 \
  --similarity_threshold 0.95 0.95 0.95
```

Useful flags for `process_bam.sh`:

| Flag | Meaning |
|------|---------|
| `-p` / `-q` | Read 1 / Read 2 FASTQ |
| `-b` | Space Ranger BAM |
| `-o` | Output prefix |
| `-l` | Probe list |
| `-s` | Microbiome mode |
| `-a` | Align only; skip spatial clone / genus assignment |
| `-n` | Spatial parquet used by the microbiome branch |

Clone-definition defaults:

- BCR CDR3 similarity: 0.95
- BCR partial-read rescue similarity: 0.95
- TCR partial-read similarity: 0.95
- Pairwise clustering uses Biopython `pairwise2.align.localxs` with match = 1, mismatch = -10, no indels

### 4.3 Run ARCHIMAP on a new microbiome library

```bash
bash pipeline/process_bam.sh \
  -b /path/to/sample/outs/possorted_genome_bam.bam \
  -n /path/to/sample/outs/barcode_mappings.parquet \
  -p /path/to/sample_R1.fastq.gz \
  -q /path/to/sample_R2.fastq.gz \
  -o /path/to/micro_out/sample_id \
  -l /path/to/bac_probe_list.txt \
  -s
```

Reads are probe-filtered, depleted of human STAR alignments, classified with Kraken2 (`--minimum-hit-groups 3 --minimum-base-quality 15 --paired`), and written as a spatial taxonomy table.

### 4.4 Paired samples

For pre/post treatment or other paired libraries, define clones jointly:

```bash
conda activate scanpy
python pipeline/define_clone_pair.py \
  --global_work_dir /path/to/tbcr_out \
  --sample_prefix sample_before,sample_after \
  --output_prefix patient_id
```

Each input prefix must already have `*.xcr.spatial.tsv`.

### 4.5 Downstream analysis

Analysis scripts live in `anlyasis/Fig 1.` through `anlyasis/Fig 6.`. Each topic has three files:

| File | Role |
|------|------|
| `N_topic.py` | Analysis functions |
| `N_topic_plot.py` | Plotting functions |
| `N_topic_run.py` | Command-line entry point |

Run from the figure directory, because module names start with digits:

```bash
conda activate scanpy
cd "anlyasis/Fig 1."
python 1_benchmark_run.py --help
python 1_benchmark_run.py chain --plot
```

Before running, replace Local-config paths with the locations of your clone tables, Space Ranger outputs, and AnnData files.

Use `conda activate rctd` for RCTD steps, `conda activate cellcharter` for CellCharter domain analysis, and `conda activate phate` for PHATE embedding.

### 4.6 Output files

| File | Content |
|------|---------|
| `*.alignments.tsv` | MiXCR per-read V(D)J alignments |
| `*.xcr.barcode.txt` | Read name, spatial barcode, UMI |
| `*.xcr.spatial.tsv` | Alignments joined to tissue coordinates |
| `*.redo.bcr.clone.tsv` / `*.pair.bcr.clone.tsv` | Spatial BCR clones |
| `*.redo.tcr.clone.tsv` / `*.pair.tcr.clone.tsv` | Spatial TCR clones |
| `*.micro.kraken2.output.tsv` | Per-read Kraken2 calls |
| `*.micro.spatial.tsv` | Spatially mapped microbiome reads |

---

## 5. Reproduction instructions

These commands reproduce the quantitative figure analyses after the corresponding input tables have been generated. Run each command from the indicated directory. Replace default Local-config paths with the manuscript data locations. Activate `scanpy` before the Python figure scripts unless a step names another environment.

### Figure 1. Benchmarking, HD-XL spatial maps, RCTD, bulk comparison, microbiome validation, lineage

```bash
conda activate scanpy
cd "anlyasis/Fig 1."

python 1_benchmark_run.py chain --plot
python 1_benchmark_run.py compare-with-without --plot
python 1_benchmark_run.py compare --plot
python 1_benchmark_run.py signature --plot
python 1_benchmark_run.py rescue --plot --plot-per-clone

python 2_xl_spatial_run.py export-cdr12 --xcr-file <xcr.spatial.tsv> --cdr1-output cdr1.tsv --cdr2-output cdr2.tsv
python 2_xl_spatial_run.py benchmark-cdr --sample-config-tsv samples.tsv --output-file cdr_dice.tsv --stats-output cdr_dice_stats.tsv
python 2_xl_spatial_run.py segmentation --sample-config-tsv samples.tsv --output-file segmentation.tsv
python 2_xl_spatial_run.py microbiome --micro-file sample.micro.spatial.tsv --tax-ref ../../data/kraken/tax_slv_ssu_138.1.txt --output-file genus.tsv
python 2_xl_spatial_run.py lineage-distance --cdr123-file cdr123.tsv --tree-dir trees/ --fr2-ref fr2.txt --cdr-ref ../../data/mixcr/sequences_cdr.txt --output-file lineage_distance.tsv

python 3_rctd_run.py export --config rctd_config.yaml
python 3_rctd_run.py run --input-dir rctd_input --prefix sample_id --max-cores 4
python 3_rctd_run.py annotate --config rctd_config.yaml --weights-file sample_id_rctd_weights.csv --output-file rctd_annotated.tsv

python 4_bulk_run.py consensus
python 4_bulk_run.py compare
python 4_bulk_run.py threshold-sweep

python 5_microbiome_validation_run.py align-fish
python 5_microbiome_validation_run.py validate
python 5_microbiome_validation_run.py load-contaminants

python 6_lineage_run.py consensus
python 6_lineage_run.py family
python 6_lineage_run.py cdr12
python 6_lineage_run.py join
python 6_lineage_run.py align
python 6_lineage_run.py tree
```

`3_rctd_run.py run` requires the R environment `rctd` (spacexr 2.2.1).  
`6_lineage_run.py align` calls Clustal Omega through `mamba run -n bcr clustalo`.

### Figure 2. TLS hierarchy and phenotype

```bash
conda activate scanpy
cd "anlyasis/Fig 2."

python 1_tls_hierarchy_run.py hierarchy --sample libHD078C8 --plot-clustermap --plot-quadrants
python 1_tls_hierarchy_run.py polygons --sample libHD078C8
python 1_tls_hierarchy_run.py distance --plot
python 1_tls_hierarchy_run.py destination --plot
python 1_tls_hierarchy_run.py max-tls --sample libHD078C8 --plot-clustermap --plot-pie
python 1_tls_hierarchy_run.py plot --receptor bcr

python 2_tls_deg_phenotype_run.py max-tls --sample libHD078C8
python 2_tls_deg_phenotype_run.py deg
python 2_tls_deg_phenotype_run.py ligand-receptor
python 2_tls_deg_phenotype_run.py phenotype
python 2_tls_deg_phenotype_run.py celltype
python 2_tls_deg_phenotype_run.py cxcl14
```

### Figure 3. Pre/post expansion, phenotype, NMF / lineage / response

```bash
conda activate scanpy
cd "anlyasis/Fig 3."

python 1_pre_post_expansion_run.py --step all --receptor both --no-show
python 2_trans_phenotype_run.py all
python 3_nmf_lineage_response_run.py
```

`3_nmf_lineage_response_run.py` is controlled by flags in the script (`run_nmf`, `run_lineage`, `run_response`) rather than subcommands.

### Figure 4. Antibody consensus, clone families, Dice pairing

```bash
conda activate scanpy
cd "anlyasis/Fig 4."

python 1_antibody_run.py assemble --plot-hist
python 1_antibody_run.py cluster-nt
python 1_antibody_run.py cluster-aa
python 1_antibody_run.py annotate
python 1_antibody_run.py dice
python 1_antibody_run.py niche-test
python 1_antibody_run.py plot
```

### Figure 5. Spatial microbiome

```bash
conda activate scanpy
cd "anlyasis/Fig 5."

python 1_microbiome_abundance_run.py load
python 1_microbiome_abundance_run.py cluster
python 1_microbiome_abundance_run.py plot-all

python 2_microbiome_lr_run.py prepare --mdata-h5 <mdata.h5> --micro-h5 <micro.h5> --coef-file <coef.tsv> --output-dir lr_out
python 2_microbiome_lr_run.py lr-corr --mdata-h5 <mdata.h5> --lr-network-file <lr.tsv> --lr-corr-file lr_corr.tsv
python 2_microbiome_lr_run.py compare --lr-corr-file lr_corr.tsv --output-dir lr_out --plot-table-file lr_plot.tsv
python 2_microbiome_lr_run.py wilcoxon --lr-corr-file lr_corr.tsv --wilcoxon-file lr_wilcoxon.tsv
python 2_microbiome_lr_run.py spatial-lr --mdata-h5 <mdata.h5> --lr-network-file <lr.tsv> --spatial-lr-file spatial_lr.tsv
python 2_microbiome_lr_run.py plot --plot-table-file lr_plot.tsv --figure-dir figures

python 3_microbiome_cell_run.py build-micro-h5ad --micro-tsv <micro.tsv> --merged-h5 <merged.h5> --output-h5ad micro.h5ad
python 3_microbiome_cell_run.py all

python 4_microbiome_phylo_run.py phylo-dist --micro-cluster-file <cluster.tsv> --taxonomy-file ../../data/kraken/tax_slv_ssu_138.1.txt --output-file phylo_dist.tsv
python 4_microbiome_phylo_run.py faprotax-prep --micro-h5ad micro.h5ad --taxonomy-file ../../data/kraken/tax_slv_ssu_138.1.txt --output-file faprotax_input.tsv
python 4_microbiome_phylo_run.py all --skip-faprotax-run
```

### Figure 6. Lymphoma clone maps, WES, embedding

```bash
conda activate scanpy
cd "anlyasis/Fig 6."

python 1_clone_spatial_run.py prepare-bcr --bcr-file <bcr.tsv> --spatial-parquet <barcode_mappings.parquet> --barcode-mapping <mapping.parquet> --clustered-h5 <clustered.h5> --sample <sample_id> --lymphoma-clones CLONE1 CLONE2 --output-file bcr_spatial.tsv
python 1_clone_spatial_run.py cd38-compare --plot-file bcr_spatial.tsv --clustered-h5 <clustered.h5> --sample <sample_id> --stats-output cd38_stats.tsv
python 1_clone_spatial_run.py tcr-enrichment --tcr-file <tcr.tsv> --spatial-parquet <barcode_mappings.parquet> --barcode-mapping <mapping.parquet> --clustered-h5 <clustered.h5> --sample <sample_id> --output-file tcr_enrichment.tsv

python 2_wes_run.py cnv-matrix --bed-files sample1.bed sample2.bed --gene-positions genes.tsv --output-file cnv_matrix.tsv
python 2_wes_run.py contrast --matrix-file cnv_matrix.tsv --output-file cnv_contrast.tsv --top-bins-output top_bins.tsv
python 2_wes_run.py cnv-stats --bed-files sample1.bed sample2.bed --output-file cnv_stats.tsv
python 2_wes_run.py load-go --go-file enrichr_go.tsv --output-file go_table.tsv

conda activate phate
python 3_embedding_run.py phate --bcr-h5 <bcr.h5ad> --output-file phate.csv
python 3_embedding_run.py distance --bcr-h5 <bcr.h5ad> --phate-csv phate.csv --seq-distance-csv seq_distance.csv --output-file distance.csv
python 3_embedding_run.py correlation --bcr-h5 <bcr.h5ad> --distance-file distance.csv --output-file corr.csv --go-head-output go_head.tsv --go-tail-output go_tail.tsv
```

Plotting companions (`*_plot.py`) are imported by the corresponding `*_run.py` scripts. Re-run the same command after updating input paths to regenerate PDF panels.

---

## Repository layout

```text
ARCHIMAP/
|-- LICENSE
|-- README.md
|-- pipeline/
|   |-- process_bam.sh           # TCR/BCR or microbiome read preprocessing
|   |-- define_clone_redo.py     # Single-sample clone definition
|   `-- define_clone_pair.py     # Paired-sample clone definition
|-- data/
|   |-- mixcr/
|   `-- kraken/
`-- anlyasis/
    |-- README.md
    |-- Fig 1./
    |-- Fig 2./
    |-- Fig 3./
    |-- Fig 4./
    |-- Fig 5./
    `-- Fig 6./
```

---

## Citation

If you use ARCHIMAP, please cite:

> Zhang H, Wang P, Zhao Y, et al. In situ Discovery of Immune Repertoire Reveals Antitumor Immunity and Therapeutic Antibodies.

## Contact

For questions about the pipeline, contact the Zeng Lab, Peking University  
(`zexianzeng@pku.edu.cn`).
