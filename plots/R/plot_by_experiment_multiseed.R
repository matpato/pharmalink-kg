#!/usr/bin/env Rscript
###############################################################################
# plot_by_experiment_multiseed.R
#
# Reads every run folder named  dataset_seed<S>_k<K>_ep<E>  under BASE_DIR,
# takes the experiment_results_*.csv in each one (already averaged over the
# K CV folds for that seed), stacks them, and for one (K, epochs) setting:
#
#   1. plots one grouped bar chart per metric:
#        bar        = mean across seeds
#        error bar  = s.d. across seeds
#        dots       = the individual seeds
#   2. writes per_seed_results.csv   (every seed, every setting -> appendix)
#   3. writes summary_<metric>.csv   (mean, sd, n_seeds -> paper table)
#   4. writes paired_vs_reference.csv: for each ablation, in how many seeds
#      the reference experiment ("Full model") beats it, and the mean delta.
#
# Usage:
#   Rscript plot_by_experiment_multiseed.R            # uses K / EPOCHS below
#   Rscript plot_by_experiment_multiseed.R 3 1200     # k = 3, 1200 epochs
###############################################################################
install.packages("forcats")

suppressPackageStartupMessages({
  library(readr)
  library(dplyr)
  library(tidyr)
  library(purrr)
  library(stringr)
  library(ggplot2)
  library(forcats)
})
# ============================== CONFIG ======================================
HELPER_DIR <- path.expand("/Users/.../R_scripts")   # where pharmalink_runs.R lives
BASE_DIR   <- path.expand("/Users/.../datasetv3.0/results/pharmalinkdb")
FIG_ROOT   <- path.expand("/Users/.../figures")             # outside the deposit

source(file.path(HELPER_DIR, "pharmalink_runs.R"))

K_DEFAULT      <- 3L      # <- change this for interactive runs
EPOCHS_DEFAULT <- 1200L

args   <- commandArgs(trailingOnly = TRUE)
K      <- if (length(args) >= 1) as.integer(args[[1]]) else K_DEFAULT
EPOCHS <- if (length(args) >= 2) as.integer(args[[2]]) else EPOCHS_DEFAULT

OUT_DIR  <- file.path(FIG_ROOT, sprintf("reference_k%d_ep%d", K, EPOCHS))

# ablation 
BASE_DIR   <- path.expand("/Users/.../datasetv3.0/results/pharmalinkdb/ablation")
OUT_DIR <- file.path(FIG_ROOT, sprintf("ablation_k%d_ep%d", K, EPOCHS))


dir.create(OUT_DIR, recursive = TRUE, showWarnings = FALSE)

METRICS           <- c("MRR", "Hits@10", "NDCG@10")   # each needs <metric>_mean
RELATIONS_TO_PLOT <- c("is_indicated", "is_contraindicated")
MODELS_TO_PLOT    <- c("RotatE", "DistMult", "RGCN", "TransE", "ComplEx")

EXPERIMENT_ORDER <- c(
  "Full model", "No drug similarity", "No disease similarity",
  "No contraindication", "No veto", "Indication only"
)
REFERENCE_EXPERIMENT <- "Full model"   # used for the paired comparison
# =============================================================================

# --------------------------------------------------------------------------
# 1. Find run folders and parse seed / k / epochs from the folder name
# --------------------------------------------------------------------------

runs <- find_runs(BASE_DIR, K, EPOCHS, exclude = "/ablation/")
# ablation
runs <- find_runs(BASE_DIR, K, EPOCHS, want_label = "ablation")

report_runs(runs, BASE_DIR)
all_runs <- read_results(runs) 

# --------------------------------------------------------------------------
# 2. Select one setting and sanity-check it
# --------------------------------------------------------------------------
sel <- all_runs %>%
  filter(k == K, epochs == EPOCHS,
         relation %in% RELATIONS_TO_PLOT,
         model %in% MODELS_TO_PLOT) %>%
  mutate(
    relation   = factor(relation, levels = RELATIONS_TO_PLOT),
    model      = factor(model, levels = MODELS_TO_PLOT),
    experiment = fct_relevel(experiment, intersect(EXPERIMENT_ORDER, unique(experiment)))
  )

if (nrow(sel) == 0) stop(sprintf("No rows for k = %d, epochs = %d.", K, EPOCHS))

n_seeds_total <- n_distinct(sel$seed)
if (n_seeds_total < 2) {
  warning(sprintf("Only %d seed for k = %d, ep = %d -- error bars will be empty.",
                  n_seeds_total, K, EPOCHS))
}

dups <- sel %>% count(relation, model, experiment, seed) %>% filter(n > 1)
if (nrow(dups) > 0) {
  print(dups)
  stop("Duplicate (relation, model, experiment, seed) rows -- refusing to average ambiguous data.")
}

incomplete <- sel %>% count(relation, model, experiment, name = "n_seeds") %>%
  filter(n_seeds != n_seeds_total)
if (nrow(incomplete) > 0) {
  print(incomplete)
  warning("Some cells have fewer seeds than the others (see above) -- comparisons there are uneven.")
}

# --------------------------------------------------------------------------
# 3. Plot + summarise one metric
# --------------------------------------------------------------------------
safe_name <- function(x) str_replace_all(x, "@", "")

plot_metric <- function(metric) {
  mcol <- paste0(metric, "_mean")
  if (!mcol %in% names(sel)) {
    warning("Column ", mcol, " not found -- skipping ", metric)
    return(invisible(NULL))
  }
  
  # value per seed (each already averaged over the K folds)
  per_seed <- sel %>%
    transmute(relation, model, experiment, seed, value = .data[[mcol]])
  
  agg <- per_seed %>%
    group_by(relation, model, experiment) %>%
    summarise(n_seeds = n(),
              mean    = mean(value),
              sd      = sd(value),
              min     = min(value),
              max     = max(value),
              .groups = "drop") %>%
    mutate(ymin = pmax(0, mean - sd),
           ymax = pmin(1, mean + sd))
  
  write_csv(
    agg %>% mutate(metric = metric,
                   formatted = sprintf("%.3f ± %.3f", mean, sd)) %>%
      select(metric, relation, model, experiment, n_seeds, mean, sd, min, max, formatted),
    file.path(OUT_DIR, sprintf("summary_%s.csv", safe_name(metric)))
  )
  
  dodge <- position_dodge(width = 0.9)
  
  p <- ggplot(agg, aes(x = model, y = mean, fill = experiment)) +
    geom_col(position = dodge, width = 0.85, color = "grey20", linewidth = 0.2) +
    geom_errorbar(aes(ymin = ymin, ymax = ymax),
                  position = dodge, width = 0.25, linewidth = 0.35, color = "grey20") +
    geom_point(data = per_seed,
               aes(x = model, y = value, fill = experiment),
               position = position_jitterdodge(jitter.width = 0.12, jitter.height = 0,
                                               dodge.width = 0.9, seed = 1),
               shape = 21, size = 1.1, stroke = 0.3, color = "black",
               alpha = 0.85, show.legend = FALSE) +
    facet_wrap(~relation, ncol = 2) +
    scale_fill_brewer(palette = "Set2") +
    coord_cartesian(ylim = c(0, NA)) +
    labs(
      title    = sprintf("%s by experiment", metric),
      subtitle = sprintf("k = %d folds, %d epochs, dim 64", K, EPOCHS),
      caption  = sprintf(paste0("Bars: mean ± s.d. across %d seeds ",
                                "(each seed averaged over %d folds). Dots: individual seeds."),
                         n_seeds_total, K),
      x = "Model", y = metric, fill = "Experiment"
    ) +
    theme_minimal(base_size = 12) +
    theme(
      axis.text.x        = element_text(angle = 40, hjust = 1),
      strip.text         = element_text(face = "bold", size = 12),
      legend.position    = "bottom",
      panel.grid.minor   = element_blank(),
      panel.grid.major.x = element_blank(),
      plot.caption       = element_text(hjust = 0, size = 9, color = "grey30")
    )
  
  print(p)
  
  plot_width <- max(9, 1.1 * length(MODELS_TO_PLOT) * length(RELATIONS_TO_PLOT))
  stem <- file.path(OUT_DIR, sprintf("%s_by_experiment_k%d_ep%d_%dseeds",
                                     safe_name(metric), K, EPOCHS, n_seeds_total))
  ggsave(paste0(stem, ".png"), p, width = plot_width, height = 6, dpi = 500, bg = "white")
  ggsave(paste0(stem, ".pdf"), p, width = plot_width, height = 6)
  cat("Saved", stem, ".png / .pdf\n")
  
  invisible(per_seed %>% mutate(metric = metric))
}

per_seed_long <- map_dfr(METRICS, plot_metric)

PLOT_EXPERIMENT <- "Full model"   # the only experiment drawn in the bar charts
plot_metric2 <- function(metric) {
  mcol <- paste0(metric, "_mean")
  if (!mcol %in% names(sel)) {
    warning("Column ", mcol, " not found -- skipping ", metric)
    return(invisible(NULL))
  }
  
  # value per seed (each already averaged over the K folds), ALL experiments
  per_seed <- sel %>%
    transmute(relation, model, experiment, seed, value = .data[[mcol]])
  
  agg <- per_seed %>%
    group_by(relation, model, experiment) %>%
    summarise(n_seeds = n(),
              mean    = mean(value),
              sd      = sd(value),
              min     = min(value),
              max     = max(value),
              .groups = "drop") %>%
    mutate(ymin = pmax(0, mean - sd),
           ymax = pmin(1, mean + sd))
  
  # table keeps every experiment (useful for the ablation table)
  write_csv(
    agg %>% mutate(metric = metric,
                   formatted = sprintf("%.3f \u00B1 %.3f", mean, sd)) %>%
      select(metric, relation, model, experiment, n_seeds, mean, sd, min, max, formatted),
    file.path(OUT_DIR, sprintf("summary_%s.csv", safe_name(metric)))
  )
  
  # plot only the chosen experiment
  agg_plot  <- agg      %>% filter(experiment == PLOT_EXPERIMENT)
  seed_plot <- per_seed %>% filter(experiment == PLOT_EXPERIMENT)
  if (nrow(agg_plot) == 0) {
    warning("No rows for experiment '", PLOT_EXPERIMENT, "' -- skipping plot for ", metric)
    return(invisible(per_seed %>% mutate(metric = metric)))
  }
  
  p <- ggplot(agg_plot, aes(x = model, y = mean, fill = model)) +
    geom_col(width = 0.7, color = "grey20", linewidth = 0.2) +
    geom_errorbar(aes(ymin = ymin, ymax = ymax),
                  width = 0.2, linewidth = 0.35, color = "grey20") +
    geom_jitter(data = seed_plot, aes(x = model, y = value),
                width = 0.12, height = 0, seed = 1,
                shape = 21, size = 1.3, stroke = 0.3,
                fill = "white", color = "black", alpha = 0.9,
                inherit.aes = FALSE) +
    facet_wrap(~relation, ncol = 2) +
    scale_fill_brewer(palette = "Set2", guide = "none") +
    coord_cartesian(ylim = c(0, NA)) +
    labs(
      title    = sprintf("%s per model (%s)", metric, PLOT_EXPERIMENT),
      subtitle = sprintf("k = %d folds, %d epochs, dim 64", K, EPOCHS),
      caption  = sprintf(paste0("Bars: mean \u00B1 s.d. across %d seeds ",
                                "(each seed averaged over %d folds). Dots: individual seeds."),
                         n_seeds_total, K),
      x = "Model", y = metric
    ) +
    theme_minimal(base_size = 12) +
    theme(
      axis.text.x        = element_text(angle = 40, hjust = 1),
      strip.text         = element_text(face = "bold", size = 12),
      panel.grid.minor   = element_blank(),
      panel.grid.major.x = element_blank(),
      plot.caption       = element_text(hjust = 0, size = 9, color = "grey30")
    )
  
  print(p)
  
  plot_width <- max(7, 0.9 * length(MODELS_TO_PLOT) * length(RELATIONS_TO_PLOT))
  stem <- file.path(OUT_DIR, sprintf("%s_%s_k%d_ep%d_%dseeds",
                                     safe_name(metric),
                                     str_replace_all(tolower(PLOT_EXPERIMENT), " ", "_"),
                                     K, EPOCHS, n_seeds_total))
  ggsave(paste0(stem, ".png"), p, width = plot_width, height = 5, dpi = 500, bg = "white")
  ggsave(paste0(stem, ".pdf"), p, width = plot_width, height = 5)
  cat("Saved", stem, ".png / .pdf\n")
  
  invisible(per_seed %>% mutate(metric = metric))
}
per_seed_long <- map_dfr(METRICS, plot_metric2)

# --------------------------------------------------------------------------
# 4. Paired comparison: reference experiment vs each ablation, seed by seed
# --------------------------------------------------------------------------
if (REFERENCE_EXPERIMENT %in% per_seed_long$experiment) {
  ref <- per_seed_long %>%
    filter(experiment == REFERENCE_EXPERIMENT) %>%
    select(metric, relation, model, seed, ref_value = value)
  
  paired <- per_seed_long %>%
    filter(experiment != REFERENCE_EXPERIMENT) %>%
    inner_join(ref, by = c("metric", "relation", "model", "seed")) %>%
    mutate(delta = ref_value - value) %>%           # > 0 means reference is better
    group_by(metric, relation, model, experiment) %>%
    summarise(n_seeds          = n(),
              ref_better_seeds = sum(delta > 0),
              mean_delta       = mean(delta),
              sd_delta         = sd(delta),
              .groups = "drop") %>%
    mutate(summary = sprintf("%s better in %d/%d seeds, mean delta %+.3f",
                             REFERENCE_EXPERIMENT, ref_better_seeds, n_seeds, mean_delta)) %>%
    arrange(metric, relation, model, experiment)
  
  write_csv(paired, file.path(OUT_DIR, "paired_vs_reference.csv"))
  cat("\nPaired comparison vs", REFERENCE_EXPERIMENT, "(MRR):\n")
  print(paired %>% filter(metric == "MRR") %>%
          select(relation, model, experiment, summary), n = Inf)
} else {
  warning("Reference experiment '", REFERENCE_EXPERIMENT, "' not in data -- skipping paired comparison.")
}

cat("\nAll outputs in:", OUT_DIR, "\n")
