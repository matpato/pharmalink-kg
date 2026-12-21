#!/usr/bin/env Rscript
# ---------------------------------------------------------------------------
# sensitivity_figures.R
#
# Two figures from one diagnostic sweep CSV (diag-dataset output), with columns
#   model, relation, embedding_dim, num_epochs, <metric>_mean, <metric>_std, ...
#
#   Figure 1  metric vs. num_epochs, one line per model, at a fixed dimension.
#             -> the paper's epoch-sensitivity figure; the dotted line marks
#                the standardized budget.
#   Figure 2  metric vs. embedding_dim, one line per model, at a fixed epoch
#             or at each (model, dim, relation)'s own peak epoch.
#             -> the appendix dimension-sensitivity figure.
#
# The sweep is a SINGLE SEED. Error bars are across CV folds, not across seeds;
# the captions say so. Do not mix these with the seed-averaged figures.
#
# Edit the CONFIG block only.
#   Rscript sensitivity_figures.R [path/to/grid.csv]
# ---------------------------------------------------------------------------
rm(list = ls())   # clear everything, remove any stale objects

suppressPackageStartupMessages({
  library(readr); library(dplyr); library(tidyr); library(stringr); library(ggplot2)
})

# ============================== CONFIG ======================================

CSV_PATH <- path.expand(
  "/Users/.../results/diagnostic/ComplEx_RotatE_TransE_DistMult_RGCN_full_grid.csv")
OUT_DIR  <- path.expand("/Users/.../figures/sensitivity")   # outside the deposit

METRIC_COL   <- "MRR_mean"     # any *_mean column in the CSV
METRIC_LABEL <- "MRR"
SEED_NOTE    <- "single seed (seed 1); error bars are +/- 1 s.d. across CV folds"

RELATIONS_TO_PLOT <- c("is_indicated", "is_contraindicated")   # NULL = all found
FACET_NCOL        <- 2

# -- Figure 1: epoch sensitivity --
EPOCH_PLOT_DIM    <- 64
EPOCH_PLOT_MODELS <- c("RotatE", "DistMult", "TransE", "ComplEx", "RGCN")  # NULL = all
HIGHLIGHT_EPOCH   <- 1200      # standardized budget; NULL for no marker

# -- Figure 2: dimension sensitivity --
DIM_PLOT_MODELS <- c("ComplEx", "RGCN")
DIM_PLOT_EPOCH  <- "peak"      # "peak", or an integer to fix one epoch
# =============================================================================

args <- commandArgs(trailingOnly = TRUE)
if (length(args) >= 1) CSV_PATH <- path.expand(args[[1]])

dir.create(OUT_DIR, showWarnings = FALSE, recursive = TRUE)
if (!file.exists(CSV_PATH)) stop("Sweep CSV not found:\n  ", CSV_PATH)

df <- read_csv(CSV_PATH, show_col_types = FALSE, progress = FALSE)

STD_COL <- sub("_mean$", "_std", METRIC_COL)

# Metrics bounded to [0,1]; ribbon bounds are clipped for these only. AMRI can
# be negative and Z-MRR is a z-score, so clipping them would hide real values.
BOUNDED <- c("MRR_mean", "Hits@5_mean", "Hits@10_mean", "P@5_mean", "R@5_mean",
             "NDCG@5_mean", "P@10_mean", "R@10_mean", "NDCG@10_mean")
UNBOUNDED <- c("AMRI_mean", "Z-MRR_mean")
if (!(METRIC_COL %in% c(BOUNDED, UNBOUNDED))) {
  warning("METRIC_COL '", METRIC_COL, "' is in neither list -- ribbon bounds unclipped. ",
          "If it is bounded to [0,1], add it to BOUNDED.")
}

missing <- setdiff(c("model", "relation", METRIC_COL, "embedding_dim", "num_epochs"), names(df))
if (length(missing) > 0) {
  stop("CSV is missing column(s): ", paste(missing, collapse = ", "),
       "\nColumns found: ", paste(names(df), collapse = ", "))
}

cat("[sweep]", nrow(df), "rows from", basename(CSV_PATH), "\n")
cat("[sweep] models:   ", paste(sort(unique(df$model)), collapse = ", "), "\n")
cat("[sweep] relations:", paste(sort(unique(df$relation)), collapse = ", "), "\n")
cat("[sweep] dims:     ", paste(sort(unique(df$embedding_dim)), collapse = ", "), "\n")
cat("[sweep] epochs:   ", paste(sort(unique(df$num_epochs)), collapse = ", "), "\n")

if (!is.null(RELATIONS_TO_PLOT)) {
  absent <- setdiff(RELATIONS_TO_PLOT, df$relation)
  if (length(absent) > 0) {
    stop("Relation(s) not in the data: ", paste(absent, collapse = ", "),
         ". Available: ", paste(unique(df$relation), collapse = ", "))
  }
  df <- df %>% filter(relation %in% RELATIONS_TO_PLOT) %>%
    mutate(relation = factor(relation, levels = RELATIONS_TO_PLOT))
}
FACET <- length(unique(df$relation)) > 1
PANEL_W <- if (FACET) 6.5 * FACET_NCOL else 8

add_ribbon_bounds <- function(d) {
  if (!(STD_COL %in% names(d))) {
    warning("No std column '", STD_COL, "' -- plotting without error bars.")
    return(d %>% mutate(ymin = NA_real_, ymax = NA_real_))
  }
  lo <- d[[METRIC_COL]] - d[[STD_COL]]
  hi <- d[[METRIC_COL]] + d[[STD_COL]]
  if (METRIC_COL %in% BOUNDED) { lo <- pmax(0, lo); hi <- pmin(1, hi) }
  d %>% mutate(ymin = lo, ymax = hi)
}

save_fig <- function(p, stem, width, height = 5.5) {
  ggsave(file.path(OUT_DIR, paste0(stem, ".png")), p,
         width = width, height = height, dpi = 500, bg = "white")
  ggsave(file.path(OUT_DIR, paste0(stem, ".pdf")), p, width = width, height = height)
  cat("[sweep] wrote", file.path(OUT_DIR, stem), ".png / .pdf\n")
}

# ---------------------------------------------------------------------------
# Figure 1: epoch sensitivity at a fixed embedding dimension
# ---------------------------------------------------------------------------
fig1_data <- df %>% filter(embedding_dim == EPOCH_PLOT_DIM)
if (!is.null(EPOCH_PLOT_MODELS)) {
  absent <- setdiff(EPOCH_PLOT_MODELS, unique(fig1_data$model))
  if (length(absent) > 0) {
    warning("Not found at dim = ", EPOCH_PLOT_DIM, ": ", paste(absent, collapse = ", "))
  }
  fig1_data <- fig1_data %>% filter(model %in% EPOCH_PLOT_MODELS)
}
if (nrow(fig1_data) == 0) {
  stop("No rows at embedding_dim = ", EPOCH_PLOT_DIM,
       " -- check EPOCH_PLOT_DIM and EPOCH_PLOT_MODELS.")
}

dups <- fig1_data %>% count(model, embedding_dim, num_epochs, relation) %>% filter(n > 1)
if (nrow(dups) > 0) {
  print(dups)
  stop("Duplicate (model, dim, epoch, relation) rows -- refusing to plot ambiguous data.")
}

fig1_data <- add_ribbon_bounds(fig1_data)
has_std <- !all(is.na(fig1_data$ymin))

cat("\n[sweep] Figure 1:", nrow(fig1_data), "rows | models:",
    paste(sort(unique(fig1_data$model)), collapse = ", "), "\n")
cat("[sweep] peak epoch per model at dim =", EPOCH_PLOT_DIM, ":\n")
print(fig1_data %>% group_by(model, relation) %>%
        slice_max(.data[[METRIC_COL]], n = 1, with_ties = FALSE) %>% ungroup() %>%
        select(model, relation, peak_epoch = num_epochs, peak_value = all_of(METRIC_COL)) %>%
        arrange(relation, desc(peak_value)), n = Inf)

fig1 <- ggplot(fig1_data, aes(x = num_epochs, y = .data[[METRIC_COL]],
                              color = model, group = model))
if (!is.null(HIGHLIGHT_EPOCH)) {
  fig1 <- fig1 + geom_vline(xintercept = HIGHLIGHT_EPOCH, linetype = "dotted",
                            color = "grey40", linewidth = 0.5)
}
if (has_std) {
  fig1 <- fig1 + geom_errorbar(aes(ymin = ymin, ymax = ymax), width = 40, linewidth = 0.6)
}
fig1 <- fig1 +
  geom_line(linewidth = 0.9) +
  geom_point(size = 2.4) +
  scale_x_continuous(breaks = sort(unique(fig1_data$num_epochs))) +
  scale_color_brewer(palette = "Dark2", name = "Model") +
  labs(
    title    = sprintf("%s vs. training epochs (embedding dimension %d)",
                       METRIC_LABEL, EPOCH_PLOT_DIM),
    subtitle = if (FACET) NULL else paste("Relation:", unique(fig1_data$relation)),
    caption  = if (is.null(HIGHLIGHT_EPOCH)) SEED_NOTE
    else sprintf("%s. Dotted line: the %d-epoch standardized budget.",
                 SEED_NOTE, HIGHLIGHT_EPOCH),
    x = "Training epochs", y = METRIC_LABEL
  ) +
  theme_minimal(base_size = 13) +
  theme(panel.grid.minor = element_blank(),
        plot.title   = element_text(face = "bold"),
        strip.text   = element_text(face = "bold"),
        plot.caption = element_text(hjust = 0, size = 9, color = "grey30"),
        legend.position = "bottom", legend.box = "horizontal")
if (FACET) fig1 <- fig1 + facet_wrap(~ relation, ncol = FACET_NCOL)

print(fig1)
save_fig(fig1, sprintf("figure_epoch_sensitivity_dim%d", EPOCH_PLOT_DIM), PANEL_W)

# ---------------------------------------------------------------------------
# Figure 2: dimension sensitivity, at a fixed or per-model peak epoch
# ---------------------------------------------------------------------------
fig2_source <- df %>% filter(model %in% DIM_PLOT_MODELS)
absent <- setdiff(DIM_PLOT_MODELS, unique(fig2_source$model))
if (length(absent) > 0) stop("DIM_PLOT_MODELS not in the data: ", paste(absent, collapse = ", "))

if (identical(DIM_PLOT_EPOCH, "peak")) {
  # best epoch for each (model, dim, relation) independently: "how good can this
  # model get at this dimension", not "how do dimensions compare at one epoch".
  fig2_data <- fig2_source %>%
    group_by(model, embedding_dim, relation) %>%
    slice_max(.data[[METRIC_COL]], n = 1, with_ties = FALSE) %>% ungroup()
  epoch_note <- "each model's own peak epoch, chosen per (model, dimension, relation)"
} else {
  fixed <- as.numeric(DIM_PLOT_EPOCH)
  fig2_data <- fig2_source %>% filter(num_epochs == fixed)
  if (nrow(fig2_data) == 0) {
    stop("DIM_PLOT_EPOCH = ", DIM_PLOT_EPOCH, " not found for: ",
         paste(DIM_PLOT_MODELS, collapse = ", "))
  }
  epoch_note <- paste("epoch fixed at", fixed, "for every model and dimension")
}

cat("\n[sweep] Figure 2:", nrow(fig2_data), "rows |", epoch_note, "\n")
print(fig2_data %>%
        select(model, relation, embedding_dim, num_epochs, all_of(METRIC_COL)) %>%
        arrange(relation, model, embedding_dim), n = Inf)

fig2_data <- add_ribbon_bounds(fig2_data)
has_std2 <- !all(is.na(fig2_data$ymin))

fig2 <- ggplot(fig2_data, aes(x = factor(embedding_dim), y = .data[[METRIC_COL]],
                              color = model, group = model))
if (has_std2) {
  fig2 <- fig2 + geom_errorbar(aes(ymin = ymin, ymax = ymax), width = 0.15, linewidth = 0.6)
}
fig2 <- fig2 +
  geom_line(linewidth = 0.9) +
  geom_point(size = 2.4) +
  scale_color_brewer(palette = "Dark2", name = "Model") +
  labs(
    title    = paste0(METRIC_LABEL, " vs. embedding dimension"),
    subtitle = str_wrap(paste0(
      if (FACET) "" else paste0("Relation: ", unique(fig2_data$relation), ". "),
      "Epoch: ", epoch_note), width = 70),
    caption  = SEED_NOTE,
    x = "Embedding dimension", y = METRIC_LABEL
  ) +
  theme_minimal(base_size = 13) +
  theme(panel.grid.minor = element_blank(),
        plot.title   = element_text(face = "bold"),
        strip.text   = element_text(face = "bold"),
        plot.caption = element_text(hjust = 0, size = 9, color = "grey30"),
        legend.position = "bottom", legend.box = "horizontal")
if (FACET) fig2 <- fig2 + facet_wrap(~ relation, ncol = FACET_NCOL)

print(fig2)
save_fig(fig2, "figure_dimension_sensitivity", PANEL_W)

cat("\nDone. Figures in:", OUT_DIR, "\n")