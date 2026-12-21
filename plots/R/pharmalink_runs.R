###############################################################################
# pharmalink_runs.R -- locate and read PharmaLink-KG run folders.
#
# Source it from a plotting script:
#     source("pharmalink_runs.R")
#
# It defines functions only; nothing runs on load.
#
# Two folder layouts are supported, so the same plotting script works on the
# server and on the Zenodo deposit:
#
#   A  server, flat
#        <base>/dataset_seed<S>[_k<K>_ep<E>][_<label>]/
#        <base>/benchmark/<name>_seed<S>[_k<K>_ep<E>]/
#        A missing _k<K>_ep<E> means the reference run: k = 5, 1200 epochs.
#
#   B  deposit, nested
#        <base>/pharmalinkdb/seed_<S>/k<K>_ep<E>/
#        <base>/pharmalinkdb/ablation/seed_<S>/k<K>_ep<E>/
#        <base>/benchmarks/<name>/seed_<S>/k<K>_ep<E>/
#
# Functions
#   find_runs(base, k, epochs, want_label = "", exclude = NULL)
#   find_benchmark_runs(base, k, epochs, datasets = NULL)
#   read_results(runs)      -> one data frame, with seed / k / epochs columns
###############################################################################

suppressPackageStartupMessages({
  library(readr); library(dplyr); library(tibble); library(stringr); library(purrr)
})

# --- PharmaLinkDB runs ------------------------------------------------------
# want_label: "" for the reference runs, "ablation" for the ablation runs.
#   Only affects layout A, where both sit in one directory. In layout B the
#   path you pass already decides, so point at .../pharmalinkdb/ablation.
# exclude: optional regex; any path matching it is dropped (e.g. "/ablation/").
find_runs <- function(base, k, epochs, want_label = "", exclude = NULL) {
  base <- normalizePath(base, mustWork = TRUE)
  dirs <- setdiff(list.dirs(base, recursive = TRUE, full.names = TRUE), base)
  
  m <- str_match(basename(dirs),
                 "^dataset_seed(\\d+)(?:_k(\\d+)_ep(\\d+))?(?:_([A-Za-z0-9]+))?$")
  ok <- !is.na(m[, 1])
  flat <- tibble(
    dir    = as.character(dirs[ok]),
    seed   = as.integer(m[ok, 2]),
    k      = as.integer(ifelse(is.na(m[ok, 3]), "5",    m[ok, 3])),
    epochs = as.integer(ifelse(is.na(m[ok, 4]), "1200", m[ok, 4])),
    label  = as.character(ifelse(is.na(m[ok, 5]), "", m[ok, 5]))
  ) %>% filter(label == want_label)
  
  m2 <- str_match(dirs, "seed_(\\d+)/k(\\d+)_ep(\\d+)$")
  ok2 <- !is.na(m2[, 1])
  nested <- tibble(
    dir    = as.character(dirs[ok2]),
    seed   = as.integer(m2[ok2, 2]),
    k      = as.integer(m2[ok2, 3]),
    epochs = as.integer(m2[ok2, 4]),
    label  = NA_character_
  ) %>% mutate(label = "")
  
  runs <- bind_rows(flat, nested) %>%
    filter(k == !!k, epochs == !!epochs) %>%
    distinct(dir, .keep_all = TRUE)
  if (!is.null(exclude)) runs <- runs %>% filter(!str_detect(dir, exclude))
  runs <- runs %>% arrange(seed)
  
  if (nrow(runs) == 0) {
    stop(sprintf(paste0(
      "No PharmaLinkDB runs for k = %d, epochs = %d, label '%s' under\n  %s\n",
      "Looked for  dataset_seed<S>_k<K>_ep<E>[_%s]  and  seed_<S>/k<K>_ep<E>.\n",
      "Folders seen: %s"),
      k, epochs, want_label, base, want_label,
      paste(utils::head(unique(basename(dirs)), 25), collapse = ", ")))
  }
  runs %>% mutate(dataset = "PharmaLinkDB")
}

# --- Benchmark runs ---------------------------------------------------------
# datasets: named vector  display name -> lower-case pattern matched in the path.
BENCHMARK_PATTERNS <- c(Hetionet = "hetionet", MeDIC = "medic",
                        PharmacotherapyDB = "cotherapy")   # also "phamacotherapy"

find_benchmark_runs <- function(base, k, epochs, datasets = BENCHMARK_PATTERNS) {
  base <- normalizePath(base, mustWork = TRUE)
  dirs <- setdiff(list.dirs(base, recursive = TRUE, full.names = TRUE), base)
  
  m <- str_match(basename(dirs),
                 "^([A-Za-z]+)_seed(\\d+)(?:_k(\\d+)_ep(\\d+))?$")
  ok <- !is.na(m[, 1])
  flat <- tibble(
    dir    = as.character(dirs[ok]),
    seed   = as.integer(m[ok, 3]),
    k      = as.integer(ifelse(is.na(m[ok, 4]), "5",    m[ok, 4])),
    epochs = as.integer(ifelse(is.na(m[ok, 5]), "1200", m[ok, 5]))
  )
  
  m2 <- str_match(dirs, "seed_(\\d+)/k(\\d+)_ep(\\d+)$")
  ok2 <- !is.na(m2[, 1])
  nested <- tibble(
    dir    = as.character(dirs[ok2]),
    seed   = as.integer(m2[ok2, 2]),
    k      = as.integer(m2[ok2, 3]),
    epochs = as.integer(m2[ok2, 4])
  )
  
  runs <- bind_rows(flat, nested) %>%
    filter(k == !!k, epochs == !!epochs) %>%
    distinct(dir, .keep_all = TRUE)
  
  # dataset name from the path below base; drop anything that matches none
  rel <- tolower(substring(runs$dir, nchar(base) + 2))
  hit <- vapply(rel, function(p) {
    h <- names(datasets)[str_detect(p, datasets)]
    if (length(h) == 1) h else NA_character_
  }, character(1))
  amb <- runs$dir[is.na(hit)]
  runs <- runs %>% mutate(dataset = unname(hit), label = "") %>%
    filter(!is.na(dataset)) %>% arrange(dataset, seed)
  
  if (length(amb) > 0) {
    message("find_benchmark_runs: ", length(amb),
            " folder(s) matched no benchmark and were skipped, e.g. ",
            paste(utils::head(basename(amb), 3), collapse = ", "))
  }
  if (nrow(runs) == 0) {
    stop(sprintf("No benchmark runs for k = %d, epochs = %d under\n  %s", k, epochs, base))
  }
  runs
}

# --- Read the per-run summary CSV ------------------------------------------
# One experiment_results_*.csv or benchmark_results_*.csv per run folder.
read_results <- function(runs) {
  pmap_dfr(runs, function(dir, seed, k, epochs, label = "", dataset = NA, ...) {
    f <- list.files(dir, pattern = "^(experiment|benchmark)_results_.*\\.csv$",
                    full.names = TRUE)
    if (length(f) != 1) {
      stop(sprintf("Expected exactly 1 *_results_*.csv in\n  %s\nfound %d", dir, length(f)))
    }
    read_csv(f, show_col_types = FALSE, progress = FALSE) %>%
      mutate(seed = seed, k = k, epochs = epochs,
             dataset = dataset, run_label = label, source_file = basename(f))
  })
}

# --- Print what was found (call from the plotting script) -------------------
report_runs <- function(runs, base) {
  cat("Run folders found:\n")
  print(runs %>%
          transmute(dataset, seed, k, epochs,
                    path = sub(paste0("^", normalizePath(base), "/?"), "", dir)),
        n = Inf)
  cat("\n")
  invisible(runs)
}