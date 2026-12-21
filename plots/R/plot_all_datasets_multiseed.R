#!/usr/bin/env Rscript
###############################################################################
# plot_all_datasets_multiseed.R
#
# One figure per metric comparing PharmaLinkDB with the three benchmarks
# (Hetionet, MeDIC, PharmacotherapyDB), in the style of the paper's Figure 2:
#
#   x axis  = model
#   colour  = dataset
#   panels  = relation (Indication / Contraindication / Symptomatic)
#   bar     = mean across seeds   (each seed already averaged over the k folds)
#   error   = s.d. across seeds
#   dots    = individual seeds
#
# Inputs
#   PharmaLinkDB : <PHARMALINK_DIR>/dataset_seed<S>_k<K>_ep<E>/experiment_results_*_k<K>_dim64_ep<E>.csv
#                  (only the "Full model" experiment is used)
#   Benchmarks   : any  benchmark_results_*_k<K>_dim64_ep<E>.csv  found under BENCH_ROOT.
#                  The benchmark is read from the folder path (hetionet / ...cotherapy... / medic)
#                  and the seed from "seed<N>" in the path.
#
# Outputs (in OUT_DIR)
#   <metric>_all_datasets_k<K>_ep<E>.png / .pdf
#   per_seed_all_datasets.csv        every seed, every relation (appendix)
#   summary_<metric>.csv             mean, sd, min, max, n_seeds per cell
#   summary_<metric>_wide.csv        "mean ± sd" strings, model x (panel, dataset) -> table
#
# Usage
#   Rscript plot_all_datasets_multiseed.R            # K / EPOCHS below
#   Rscript plot_all_datasets_multiseed.R 3 1200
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
source(file.path(HELPER_DIR, "pharmalink_runs.R"))

PHARMALINK_DIR <- path.expand("/Users/.../datasetv3.0/results/pharmalinkdb")
# Benchmarks
BENCH_ROOT <- path.expand("/Users/.../datasetv3.0/results/benchmarks")

K_DEFAULT      <- 5L      # <- change this for interactive runs
EPOCHS_DEFAULT <- 1200L

args   <- commandArgs(trailingOnly = TRUE)
K      <- if (length(args) >= 1) as.integer(args[[1]]) else K_DEFAULT
EPOCHS <- if (length(args) >= 2) as.integer(args[[2]]) else EPOCHS_DEFAULT

DIM    <- 64L

OUT_DIR <- file.path(BENCH_ROOT, sprintf("figures_all_datasets_k%d_ep%d", K, EPOCHS))

METRICS        <- c("MRR", "Hits@10", "NDCG@10")           # each needs <metric>_mean
MODELS_TO_PLOT <- c("RotatE", "DistMult", "RGCN", "TransE", "ComplEx")

PHARMALINK_EXPERIMENT <- "Full model"
BENCH_EXPERIMENT      <- NULL   # set if benchmark_results has an 'experiment' column with >1 value

# Same colours as Figure 2 in the paper (Dark2), fixed per dataset
DATASET_COLORS <- c(PharmaLinkDB      = "#1B9E77",
                    Hetionet          = "#D95F02",
                    MeDIC             = "#7570B3",
                    PharmacotherapyDB = "#E7298A")

# Folder-path pattern (lower case) -> dataset name. Checked against the path
# BELOW BENCH_ROOT only. "cotherapy" also catches the "phamacotherapy" spelling.
BENCH_NAME_PATTERNS <- c(Hetionet = "hetionet", PharmacotherapyDB = "cotherapy", MeDIC = "medic")

# Which relation of which dataset goes in which panel. The script prints the
# relation names it actually finds; fix the 'relation' column here if they differ.
RELATION_MAP <- tribble(
  ~dataset,            ~relation,             ~panel,
  "PharmaLinkDB",      "is_indicated",        "Indication",
  "PharmaLinkDB",      "is_contraindicated",  "Contraindication",
  "Hetionet",          "is_indicated",        "Indication",        # CtD
  "Hetionet",          "is_symptomatic",      "Symptomatic",       # CpD (palliates)
  "MeDIC",             "is_indicated",        "Indication",
  "MeDIC",             "is_contraindicated",  "Contraindication",
  "PharmacotherapyDB", "is_indicated",        "Indication",        # disease modifying
  "PharmacotherapyDB", "is_symptomatic",      "Symptomatic"
)
PANELS_TO_PLOT <- c("Indication", "Contraindication", "Symptomatic")

PANEL_NOTE <- paste0(
  "Indication: PharmacotherapyDB uses disease modifying. ",
  "Contraindication: native relation only (PharmaLinkDB, MeDIC). ",
  "Symptomatic: Hetionet CpD, PharmacotherapyDB."
)
# =============================================================================

dir.create(OUT_DIR, showWarnings = FALSE, recursive = TRUE)

# Read everything as text first so files that guess column types differently
# still bind; convert once at the end.
read_as_text <- function(f) {
  read_csv(f, col_types = cols(.default = col_character()),
           show_col_types = FALSE, progress = FALSE) %>%
    mutate(seed = as.integer(str_match(f, "seed(\\d+)")[, 2]),
           source_file = f)
}

file_pattern <- function(prefix) sprintf("^%s_.*_k%d_dim%d_ep%d\\.csv$", prefix, K, DIM, EPOCHS)


# --------------------------------------------------------------------------
# 1. PharmaLinkDB (Full model only)
# --------------------------------------------------------------------------
pl <- read_results(report_runs(
  find_runs(PHARMALINK_DIR, K, EPOCHS, exclude = "/ablation/"), PHARMALINK_DIR))
# --------------------------------------------------------------------------
# 2. Benchmarks
# --------------------------------------------------------------------------
bench <- read_results(report_runs(find_benchmark_runs(BENCH_ROOT, K, EPOCHS), BENCH_ROOT))


# --------------------------------------------------------------------------
# 3. Combine + checks
# --------------------------------------------------------------------------
all_runs <- bind_rows(pl, bench)
# all_runs <- bind_rows(pl, bench) %>%
#   select(-any_of("experiment")) %>%
#   { suppressMessages(type_convert(.)) }

need <- c("model", "relation", paste0(METRICS[1], "_mean"))
miss <- setdiff(need, names(all_runs))
if (length(miss) > 0) stop("Missing column(s): ", paste(miss, collapse = ", "),
                           "\nFound: ", paste(names(all_runs), collapse = ", "))
if (any(is.na(all_runs$seed))) {
  print(all_runs %>% filter(is.na(seed)) %>% distinct(source_file))
  stop("Could not read a seed number from the path of the files above.")
}

cat("\nSeeds found per dataset:\n")
print(all_runs %>% distinct(dataset, seed) %>% group_by(dataset) %>%
        summarise(n_seeds = n(), seeds = paste(sort(seed), collapse = ","), .groups = "drop"))

found_rel <- all_runs %>% distinct(dataset, relation) %>%
  left_join(RELATION_MAP, by = c("dataset", "relation"))
cat("\nRelations found and the panel each goes to (NA = not plotted):\n")
print(found_rel %>% arrange(dataset, relation), n = Inf)

write_csv(all_runs, file.path(OUT_DIR, "per_seed_all_datasets.csv"))

sel <- all_runs %>%
  inner_join(RELATION_MAP, by = c("dataset", "relation")) %>%
  filter(panel %in% PANELS_TO_PLOT, model %in% MODELS_TO_PLOT)

datasets_present <- intersect(names(DATASET_COLORS), unique(sel$dataset))
panels_present   <- intersect(PANELS_TO_PLOT, unique(sel$panel))

sel <- sel %>%
  mutate(dataset = factor(dataset, levels = datasets_present),
         model   = factor(model,   levels = MODELS_TO_PLOT),
         panel   = factor(panel,   levels = panels_present))

dups <- sel %>% count(dataset, panel, model, seed) %>% filter(n > 1)
if (nrow(dups) > 0) {
  print(dups)
  stop("Duplicate (dataset, panel, model, seed) rows -- refusing to average ambiguous data.")
}

# --------------------------------------------------------------------------
# 4. One figure per metric
# --------------------------------------------------------------------------
n_ds <- length(datasets_present)
slot <- 0.9 / n_ds                                   # width reserved per dataset
xpos <- function(model, dataset) {
  as.integer(model) + (as.integer(dataset) - (n_ds + 1) / 2) * slot
}
safe_name <- function(x) str_replace_all(x, "@", "")

plot_metric <- function(metric) {
  mcol <- paste0(metric, "_mean")
  if (!mcol %in% names(sel)) {
    warning("Column ", mcol, " not found -- skipping ", metric)
    return(invisible(NULL))
  }
  
  per_seed <- sel %>%
    transmute(dataset, panel, model, seed, value = as.numeric(.data[[mcol]])) %>%
    filter(!is.na(value))
  
  agg <- per_seed %>%
    group_by(dataset, panel, model) %>%
    summarise(n_seeds = n(), mean = mean(value), sd = sd(value),
              min = min(value), max = max(value), .groups = "drop") %>%
    mutate(x    = xpos(model, dataset),
           ymin = pmax(0, mean - sd),
           ymax = pmin(1, mean + sd))
  
  # tables
  tab <- agg %>% mutate(metric = metric,
                        formatted = sprintf("%.3f ± %.3f", mean, sd)) %>%
    select(metric, panel, dataset, model, n_seeds, mean, sd, min, max, formatted) %>%
    arrange(panel, model, dataset)
  write_csv(tab, file.path(OUT_DIR, sprintf("summary_%s.csv", safe_name(metric))))
  write_csv(tab %>% select(panel, model, dataset, formatted) %>%
              pivot_wider(names_from = c(panel, dataset), values_from = formatted,
                          names_sep = " | "),
            file.path(OUT_DIR, sprintf("summary_%s_wide.csv", safe_name(metric))))
  
  seed_range <- range(agg$n_seeds)
  seed_txt   <- if (seed_range[1] == seed_range[2]) as.character(seed_range[1])
  else sprintf("%d–%d", seed_range[1], seed_range[2])
  if (seed_range[1] != seed_range[2]) {
    warning(metric, ": cells have different numbers of seeds (", seed_txt, ").")
  }
  
  set.seed(1)
  per_seed <- per_seed %>%
    mutate(x = xpos(model, dataset) + runif(n(), -0.22, 0.22) * slot)
  
  p <- ggplot() +
    geom_col(data = agg, aes(x = x, y = mean, fill = dataset),
             width = slot * 0.92, color = "grey20", linewidth = 0.2) +
    geom_errorbar(data = agg, aes(x = x, ymin = ymin, ymax = ymax),
                  width = slot * 0.4, linewidth = 0.35, color = "grey20") +
    geom_point(data = per_seed, aes(x = x, y = value),
               shape = 21, size = 0.9, stroke = 0.25,
               fill = "white", color = "black", alpha = 0.9) +
    facet_wrap(~panel, nrow = 1) +
    scale_x_continuous(breaks = seq_along(MODELS_TO_PLOT), labels = MODELS_TO_PLOT,
                       expand = expansion(add = 0.1)) +
    scale_fill_manual(values = DATASET_COLORS[datasets_present], name = NULL) +
    coord_cartesian(ylim = c(0, NA)) +
    labs(
      title    = sprintf("%s by model and dataset", metric),
      subtitle = sprintf("k = %d folds, %d epochs, dim %d", K, EPOCHS, DIM),
      caption  = str_wrap(paste0(
        sprintf("Bars: mean ± s.d. across %s seeds (each seed averaged over %d folds); ",
                seed_txt, K),
        "dots: individual seeds. ", PANEL_NOTE), width = 160),
      x = NULL, y = metric
    ) +
    theme_minimal(base_size = 12) +
    theme(
      axis.text.x        = element_text(angle = 40, hjust = 1),
      strip.text         = element_text(face = "bold", size = 12),
      legend.position    = "bottom",
      panel.grid.minor   = element_blank(),
      panel.grid.major.x = element_blank(),
      plot.caption       = element_text(hjust = 0, size = 8.5, color = "grey30")
    )
  
  print(p)
  
  w    <- 1 + 3.4 * length(panels_present)
  stem <- file.path(OUT_DIR, sprintf("%s_all_datasets_k%d_ep%d", safe_name(metric), K, EPOCHS))
  ggsave(paste0(stem, ".png"), p, width = w, height = 5.5, dpi = 500, bg = "white")
  ggsave(paste0(stem, ".pdf"), p, width = w, height = 5.5)
  cat("Saved", stem, ".png / .pdf\n")
  invisible(agg)
}

walk(METRICS, plot_metric)
cat("\nAll outputs in:", OUT_DIR, "\n")
