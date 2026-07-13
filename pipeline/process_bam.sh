#!/bin/bash

################ Note ################
# 1. This script is use for spatial tbcr and microbiome (10X Visium HD) pipeline, calling spatial barcode and extracting from raw fastq files
# 2. spaceranger output is required for analysis (--output_bam flag required)
# 3. [%%Preparation%%] for tbcr pipeline: you'll need to install mixcr (Lisence required), samtools, seqtk, cutadapt and python (With pandas, numpy, tqdm, BioPython and multiprocessing)
# 4. [%%Preparation%%] for microbiome pipeline: you'll need to install kraken2, seqtk, STAR, GATK (4.0 and above), samtools, cutadapt and python (With pandas, numpy)

################ Usage ################
# 1. tbcr pipeline:
#   bash process_bam.sh -b <bam file> -p <read1 file> -q <read2 file> -o <tbcr output prefix> -l <tbcr probe list>
# 2. microbiome pipeline:
#   bash process_bam.sh -b <bam file> -p <read1 file> -q <read2 file> -o <microbiome output prefix> -l <microbiome probe list> -s
# 3. if only extracting reads without spatial and barcode calling, use -a flag, then spaceranger output -b and -n are not required

# Last update: 2025-08-14
# 2025-08-14:
#   - Add new parameters to fit clone family and clone definition.
#   - Add log file to record MiXCR behavior.
#   - Add new features to plot figure.
# MIT License
# All rights reserved by Zenglab, Peking University, Beijing, China
# For debugging and further development, contact barry_2001@stu.pku.edu.cn

# conda environment names
tbcr_env="bcr"
gatk_env="gatk"

microbiome=0
only_align=0

while getopts "p:q:o:l:b:n:sa" opt; do
  case $opt in
    p) read1_file="$OPTARG" ;;
    q) read2_file="$OPTARG" ;;
    o) output_file="$OPTARG" ;;
    l) probe_list="$OPTARG" ;;
    b) bam_file="$OPTARG" ;;
    n) spatial_file="$OPTARG" ;;
    s) microbiome=1;;
    a) only_align=1;;
    *) echo "Usage: $0 -b <bam file> -p <read1 file> -q <read2 file> -o <output file> -l <probe list>"\
            "[-s] ([-a] [-b <bam_file>] [-n <spatial_file>])" >&2
       exit 1 ;;
  esac
done

if [ -z "$read1_file" ] || [ -z "$read2_file" ] || [ -z "$output_file" ] || \
   [ -z "$probe_list" ]; then
  echo "Error: must provide -R1, -R2, -o, -l parameters" >&2
  echo "Usage: $0 -b <bam file> -p <read1 file> -q <read2 file> -o <output file> -l <probe list>"\
            "[-s] ([-a] [-b <bam_file>] [-n <spatial_file>])" >&2
  exit 1
fi

# if [ "$only_align" -eq 0 ] && ([ -z "$bam_file" ] || [ -z "$spatial_file" ]); then
#   echo "Error: for extracting, you must provide -n, -b parameters" >&2
#   echo "Usage: $0 -b <bam file> -p <read1 file> -q <read2 file> -o <output file> -l <probe list>"\
#             "[-s] ([-a] [-b <bam_file>] [-n <spatial_file>])" >&2
#   exit 1
# fi

if [ ! -f "$read1_file" ]; then
  echo "Error: Read1 file '$read1_file' does not exist" >&2
  exit 1
fi

if [ ! -f "$read2_file" ]; then
  echo "Error: Read2 file '$read2_file' does not exist" >&2
  exit 1
fi

if [ ! -f "$probe_list" ]; then
  echo "Error: Probe list file '$probe_list' does not exist" >&2
  exit 1
fi

if [ "$only_align" -eq 0 ] && [ ! -f "$bam_file" ]; then
  echo "Error: BAM file '$bam_file' does not exist" >&2
  exit 1
fi

# if [ "$only_align" -eq 0 ] && [ ! -f "$spatial_file" ]; then
#   echo "Error: Spatial file '$spatial_file' does not exist" >&2
#   exit 1
# fi

echo "Running cutadapt..."

conda run -n $tbcr_env cutadapt \
  $(awk '{printf "-G %s;noindels;min_overlap=25 ", $0}' $probe_list) \
  --action=none \
  --discard-untrimmed \
  -j 8 \
  -o ${output_file}_R1.trimmed.fastq.gz \
  -p ${output_file}_R2.trimmed.fastq.gz \
  $read1_file \
  $read2_file

if [ $? -ne 0 ]; then
  echo "Error: cutadapt with probe exit with none 0 status" >&2
  exit 1
fi

conda run -n $tbcr_env cutadapt \
  -g N{100}T{10} \
  -A A{10}N{100} \
  -j 8 \
  -o ${output_file}_R1.cleaned.fastq.gz \
  -p ${output_file}_R2.cleaned.fastq.gz \
  ${output_file}_R1.trimmed.fastq.gz \
  ${output_file}_R2.trimmed.fastq.gz

if [ $? -ne 0 ]; then
  echo "Error: cutadapt trimming poly A/T exit with none 0 status" >&2
  exit 1
fi

if [ "$microbiome" -eq 0 ]; then
  mv ${output_file}_R1.cleaned.fastq.gz ${output_file}_R1.xcr.cleaned.fastq.gz
  mv ${output_file}_R2.cleaned.fastq.gz ${output_file}_R2.xcr.cleaned.fastq.gz
else
  mv ${output_file}_R1.cleaned.fastq.gz ${output_file}_R1.micro.cleaned.fastq.gz
  mv ${output_file}_R2.cleaned.fastq.gz ${output_file}_R2.micro.cleaned.fastq.gz
fi
rm ${output_file}_R1.trimmed.fastq.gz ${output_file}_R2.trimmed.fastq.gz

if [ "$microbiome" -eq 0 ]; then

  echo "Running mixcr align..."

  MAX_RETRIES=5

  retries=0
  while [ $retries -lt $MAX_RETRIES ]; do
    conda run -n $tbcr_env mixcr align \
      --preset rna-seq \
      --species hsa \
      --threads 32 \
      -OminSumScore=80 \
      -OsaveOriginalReads=true \
      -OallowNoCDR3PartAlignments=true \
      -Xmx200G \
      -f \
      ${output_file}_R1.xcr.cleaned.fastq.gz \
      ${output_file}_R2.xcr.cleaned.fastq.gz \
      $output_file.vdjca

    if [ $? -ne 0 ]; then
      echo "Error: mixcr align returned with none 0 status" >&2
      exit 1
    fi
    
    echo "Running mixcr exporting alignments..."

    conda run -n $tbcr_env bash -c "mixcr exportAlignments \
      -descrsR1 \
      -descrsR2 \
      -topChains \
      -targetSequences \
      -vHitsWithScore -dHitsWithScore -jHitsWithScore -cHitsWithScore \
      -vAlignments -dAlignments -jAlignments -cAlignments \
      -nFeatureImputed CDR3 \
      -nFeatureImputed CDR2 -nFeatureImputed CDR1 \
      -positionOf CDR3Begin -positionOf CDR3End \
      -positionOf CDR2Begin -positionOf CDR2End \
      -positionOf CDR1Begin -positionOf CDR1End \
      -f \
      --drop-default-fields \
      $output_file.vdjca \
      $output_file.alignments.tsv"
    
    if [ $? -eq 0 ]; then
      break
    else
      echo "Error: mixcr exportAlignments returned with none 0 status" >&2
      echo "Retrying by removing problematic sequences..."

      err_read=$(tail -n 1 $output_file.alignments.tsv | cut -f 1 | cut -d' ' -f1)
      echo "Removing read: $err_read"
      
      zcat ${output_file}_R1.xcr.cleaned.fastq.gz | \
        awk -v readname="@$err_read" 'BEGIN{OFS="\n"} /^@/ {header=$0; getline seq; getline plus; getline qual; if (index(header, readname) == 1) next; print header, seq, plus, qual}' | \
        gzip > ${output_file}_R1.xcr.cleaned.fastq.gz.tmp
      mv ${output_file}_R1.xcr.cleaned.fastq.gz.tmp ${output_file}_R1.xcr.cleaned.fastq.gz

      zcat ${output_file}_R2.xcr.cleaned.fastq.gz | \
        awk -v readname="@$err_read" 'BEGIN{OFS="\n"} /^@/ {header=$0; getline seq; getline plus; getline qual; if (index(header, readname) == 1) next; print header, seq, plus, qual}' | \
        gzip > ${output_file}_R2.xcr.cleaned.fastq.gz.tmp
      mv ${output_file}_R2.xcr.cleaned.fastq.gz.tmp ${output_file}_R2.xcr.cleaned.fastq.gz

      retries=$((retries + 1))
    fi
  done

  echo "Exporting xcr..."
  cat $output_file.alignments.tsv \
    | cut -f 1 \
    | cut -d' ' -f1 > $output_file.xcr.lst

  conda run -n $tbcr_env samtools view $bam_file \
    -N $output_file.xcr.lst -@ 18 \
    | awk '{match($0, /([^\t]+).*CB:Z:([a-z_0-9]+).*UR:Z:([A-Z]+).+/, a); printf("%s\t%s\t%s\n", a[1], a[2], a[3])}' \
    > $output_file.xcr.barcode.txt
  
  echo "Defining clones..."
  if [ "$only_align" -eq 0 ]; then
    work_dir=$(dirname $output_file)
    output_file=$(basename "$output_file")

    exit

    python /home/wpy/spatialbcr/spatial_pipeline/scripts/define_clone_redo.py \
      --global_work_dir $work_dir \
      --spatial_file $spatial_file \
      --sample_prefix $output_file \
      --process_bar True \
      --cpu_count 30 \
      --multiprocess_threshold 300

    if [ $? -eq 0 ]; then
      rm -f $work_dir/${output_file}.xcr.lst $work_dir/${output_file}.xcr.barcode.txt
      rm -f $work_dir/${output_file}_1.xcr.lst $work_dir/${output_file}_1.xcr.barcode.txt
    fi

    python /home/wpy/spatialbcr/spatial_pipeline/scripts/draw_statistics.py \
      --global_work_dir $work_dir \
      --sample_prefix $output_file \
      --spatial_file $spatial_file

  fi
  
else

  echo "STAR Mapping to human..."
  conda run -n $gatk_env seqtk seq \
    ${output_file}_R1.micro.cleaned.fastq.gz \
    -L 5 > ${output_file}_R1.micro.filtered.fq
  conda run -n $gatk_env seqtk seq \
    ${output_file}_R2.micro.cleaned.fastq.gz \
    -L 5 > ${output_file}_R2.micro.filtered.fq

  conda run -n $gatk_env STAR \
    --genomeDir /home/apps/spaceranger-3.0.0/refGenome/geneEx-h38/star \
    --readFilesIn ${output_file}_R1.micro.filtered.fq ${output_file}_R2.micro.filtered.fq \
    --runThreadN 32 \
    --outReadsUnmapped Fastx \
    --outFileNamePrefix ${output_file}.micro. \
    --outSAMtype None

  echo "Running Kraken2..."
  conda run -n $gatk_env kraken2 \
    --db /home/wpy/spatialbcr/spatial_pipeline/data/kraken_bac_fungi/kraken_silva \
    --paired ${output_file}.micro.Unmapped.out.mate1 ${output_file}.micro.Unmapped.out.mate2 \
    --threads 32 \
    --minimum-hit-groups 3 \
    --use-names \
    --minimum-base-quality 15 \
    --output ${output_file}.micro.kraken2.output.tsv \
    --report ${output_file}.micro.kraken2.report.txt
  
  rm ${output_file}.micro.Log.out \
    ${output_file}.micro.Log.progress.out \
    ${output_file}.micro.SJ.out.tab \
    ${output_file}_R1.micro.filtered.fq \
    ${output_file}_R2.micro.filtered.fq
  
  echo "Exporting micro..."
  cat ${output_file}.micro.kraken2.output.tsv | \
    cut -f2 > $output_file.micro.lst

  conda run -n $tbcr_env samtools view $bam_file \
    -N $output_file.micro.lst -@ 18 \
    | awk '{match($0, /([^\t]+).*CB:Z:([a-z_0-9]+).*UR:Z:([A-Z]+).+/, a); printf("%s\t%s\t%s\n", a[1], a[2], a[3])}' \
    > $output_file.micro.barcode.txt

  echo "Defining genus..."
  if [ "$only_align" -eq 0 ]; then
    work_dir=$(dirname $output_file)
    output_file=$(basename "$output_file")

    conda run -n $tbcr_env python -c "
import pandas as pd
import os
os.chdir('$work_dir')
def read_barcode_file(path):
    df = pd.read_csv(path, header=None, sep='\t', names=['readname', 'barcode', 'umi'])
    return df
barcode_paths = [f'$output_file.micro.barcode.txt']
if os.path.exists(f'${output_file}_1.micro.barcode.txt'):
    barcode_paths.append(f'${output_file}_1.micro.barcode.txt')
barcode_df = pd.concat([read_barcode_file(p) for p in barcode_paths], ignore_index=True)
spatial_df = pd.read_parquet('$spatial_file')
if pd.api.types.is_object_dtype(spatial_df['barcode']):
    spatial_df['barcode'] = spatial_df['barcode'].str.partition('-').str[0]
else:
    spatial_df['barcode'] = spatial_df['barcode'].astype(str).str.partition('-').str[0]
merged_df = barcode_df.merge(spatial_df, on='barcode', how='left', copy=False)
merged_df.dropna(subset=['barcode'], inplace=True)
merged_df.set_index('readname', inplace=True)
def read_kraken_file(path):
    df = pd.read_csv(path, header=None, sep='\t',
                     names=['is_mapped', 'readname', 'tax', 'score', 'align'],
                     usecols=['is_mapped', 'readname', 'tax', 'score', 'align'])
    return df[['is_mapped', 'readname', 'tax']]
kraken_paths = [f'$output_file.micro.kraken2.output.tsv']
if os.path.exists(f'${output_file}_1.micro.kraken2.output.tsv'):
    kraken_paths.append(f'${output_file}_1.micro.kraken2.output.tsv')
kraken_df = pd.concat([read_kraken_file(p) for p in kraken_paths], ignore_index=True)
kraken_df.set_index('readname', inplace=True)
output_df = merged_df.join(kraken_df, how='left')
output_df.to_csv(f'$output_file.micro.spatial.tsv', sep='\t')
"

    if [ $? -eq 0 ]; then
      rm -f $work_dir/${output_file}.micro.barcode.txt $work_dir/${output_file}.micro.lst
      rm -f $work_dir/${output_file}_1.micro.barcode.txt $work_dir/${output_file}_1.micro.lst
    fi

    python /home/wpy/spatialbcr/spatial_pipeline/scripts/draw_statistics_micro.py \
      --global_work_dir $work_dir \
      --sample_prefix $output_file \
      --spatial_file $spatial_file
  fi

fi
