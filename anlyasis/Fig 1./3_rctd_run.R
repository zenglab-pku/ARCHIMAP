args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 2) {
  stop("Usage: Rscript run_rctd.R <input_dir> <prefix> [max_cores] [doublet_mode]")
}

input_dir <- args[[1]]
prefix <- args[[2]]
max_cores <- if (length(args) >= 3) as.integer(args[[3]]) else 4L
doublet_mode <- if (length(args) >= 4) args[[4]] else "doublet"

library(spacexr)
library(Matrix)

read_lines_or_stop <- function(path) {
  if (!file.exists(path)) stop("Missing file: ", path)
  readLines(path)
}

spatial_counts <- readMM(file.path(input_dir, paste0(prefix, "_spatial_counts.mtx")))
rownames(spatial_counts) <- read_lines_or_stop(file.path(input_dir, paste0(prefix, "_spatial_genes.tsv")))
colnames(spatial_counts) <- read_lines_or_stop(file.path(input_dir, paste0(prefix, "_spatial_barcodes.tsv")))

ref_counts <- readMM(file.path(input_dir, paste0(prefix, "_ref_counts.mtx")))
rownames(ref_counts) <- read_lines_or_stop(file.path(input_dir, paste0(prefix, "_ref_genes.tsv")))
colnames(ref_counts) <- read_lines_or_stop(file.path(input_dir, paste0(prefix, "_ref_cells.tsv")))

coords <- read.csv(file.path(input_dir, paste0(prefix, "_spatial_coords.csv")), row.names = 1)
spatial_nUMI_df <- read.csv(file.path(input_dir, paste0(prefix, "_spatial_numi.csv")), row.names = 1)
spatial_nUMI <- setNames(spatial_nUMI_df[, 1], rownames(spatial_nUMI_df))

ref_labels_df <- read.csv(file.path(input_dir, paste0(prefix, "_ref_labels.csv")), row.names = 1)
ref_labels <- factor(ref_labels_df[, 1])
names(ref_labels) <- rownames(ref_labels_df)
ref_nUMI_df <- read.csv(file.path(input_dir, paste0(prefix, "_ref_numi.csv")), row.names = 1)
ref_nUMI <- setNames(ref_nUMI_df[, 1], rownames(ref_nUMI_df))

reference <- Reference(ref_counts, ref_labels, ref_nUMI)
puck <- SpatialRNA(coords, spatial_counts, spatial_nUMI)

my_rctd <- create.RCTD(puck, reference, max_cores = max_cores)
my_rctd <- run.RCTD(my_rctd, doublet_mode = doublet_mode)

weights <- as.matrix(normalize_weights(my_rctd@results$weights))
write.csv(weights, file.path(input_dir, paste0(prefix, "_rctd_weights.csv")))
saveRDS(my_rctd, file.path(input_dir, paste0(prefix, "_rctd_object.rds")))
cat("RCTD finished:", nrow(weights), "spots x", ncol(weights), "cell types\n")
