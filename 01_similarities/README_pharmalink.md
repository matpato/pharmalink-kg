# pharmalink-kg — Session Notes

## 1. Bugs found and fixed

### CSV reading
- `_read_drug_disease_csv` used `isdigit()` on IDs like `DB00997` after stripping
  `_`/`:` — this fails (letters remain), so the function misclassified the first
  data row as a header and dropped it.
- Fix: check for the *presence* of a digit anywhere in the cell, not whether the
  whole cell is numeric. IDs always contain digits; header labels never do.

### ID normalisation
- ChEBI IDs appear as `CHEBI_10023` in source files but the ChEBI REST API
  expects `CHEBI:10023`. Without normalising, every SMILES fetch failed
  silently and produced 0.0 similarity for every pair.
- Fix: a single `_normalise_id()` applied consistently at read time, covering
  `CHEBI_` → `CHEBI:` and `DOID_` → `DOID:` (DrugBank `DB...` IDs are unchanged).

### Inconsistent dict keys in `_fetch_smiles`
- ChEBI branch stored results under `"drug_id"`, the DrugBank branch under
  `"chebi"` — different keys in the same list. Building a DataFrame from this
  produced NaNs for one branch, breaking the similarity lookup downstream.
- Fix: use the same key (`"drug_id"`) in both branches.

### Benchmark reshape block — the most damaging bug
- The original benchmark code did:
  ```python
  indicated_csv = pd.read_csv(indicated_csv, ...).to_csv(indicated_csv, index=False)
  ```
  `to_csv()` returns `None`, so `indicated_csv` became `None`. Worse, an even
  earlier version of this pattern **overwrote the real dataset's CSV files**
  with reshaped Hetionet placeholder data (e.g. `similar.csv` ended up
  containing Hetionet's `0.0,0.0` placeholder pairs instead of real Tanimoto
  scores; `indicated.csv` was at one point fully corrupted to repeated
  `"is_indicated"` strings).
- Fix: never write back to an input path. Benchmark mode now only **reassigns
  path strings** to point at separate `hetionet_*.csv` files — no reading,
  reshaping, or writing.
- Structural fix: physically separate `input/dataset/` and `input/benchmark/`
  folders, and `output/dataset/` and `output/benchmark/` folders, so the two
  modes can never share or collide on a filename even if a future bug recurs.

### Duplicate similarity pairs
- Hetionet's `compound_resembles` / `disease_resembles` relations are stored
  with both `(A,B)` and `(B,A)` explicitly in the raw export (their own
  design choice, not a bug in our pipeline).
- Fix: `read_pairs_deduped()` canonicalises each pair to `(min(a,b), max(a,b))`
  before loading, so symmetric relations are never double-counted. Indicated/
  contraindicated relations are directed and are *not* deduplicated this way.

### Missing `experiment` column
- `fold_metrics["experiment"]` was never set for ComplEx folds, and
  `"experiment": experiment_name` was missing from the ALS/BPR row dict.
  This caused `groupby(["experiment", "model", "relation"])` to raise
  `KeyError: 'experiment'`, which was silently swallowed by a `try/except`,
  producing "No results — all runs were skipped."
- Fix: set `experiment_name` explicitly wherever a fold result row is built.

### Double column-flattening
- A line `cv_flat.columns = ["_".join(col).strip("_") for col in cv_flat.columns]`
  ran a second time on already-flat string columns, splitting each column name
  into individual characters (e.g. `experiment` → `e_x_p_e_r_i_m_e_n_t`).
- Fix: flatten MultiIndex columns exactly once, inside `cross_validate`, not
  again in `run()`.

### Result-file accumulation across runs
- `experiment_results.csv` was being read back and appended to on every run,
  causing duplicate rows to accumulate across separate script invocations.
- Fix: collect all experiments' results in memory for the current run only
  (`all_cv_flat = []`), and write the file once after the loop — always a
  fresh, complete snapshot of the current run.

### Sparse duplicate rows for ALS/BPR
- The `for k_val in K_VALUES:` loop appended a **new row** per k value instead
  of adding columns to one row, producing two sparse rows per model per fold
  (one with P@5/R@5/NDCG@5 filled, one with P@10/R@10/NDCG@10 filled).
- Fix: build one `row` dict, populate both k values' columns into it inside
  the loop, then append once.

### `--model` vs `--models`
- The shell script and the Python argparse drifted out of sync (`--model`
  singular vs `--models` plural with `nargs="+"`), causing "Unknown argument"
  errors.
- Fix: standardised on `--models` everywhere (shell case block, Python
  argparse, and the `run()` call site).

### Matplotlib headless backend
- Docker containers have no display; matplotlib's default backend can fail
  silently on `savefig()`.
- Fix: `matplotlib.use("Agg")` set before importing `pyplot`.

## 2. Folder structure (final, required)

```
standalone/input/
  dataset/
    indicated.csv
    contraindicated.csv
    similar.csv
    disease_similar.csv
  benchmark/
    hetionet_indicated.csv
    hetionet_contraindicated.csv
    hetionet_compound_sim.csv
    hetionet_disease_sim.csv

standalone/output/
  dataset/      <- own-dataset results
  benchmark/    <- Hetionet benchmark results
  plots/        <- step 3 outputs
```

## 3. Pipeline steps

- **Step 1** — structural/disease similarity computation (Tanimoto, Morgan,
  ancestor-based disease similarity).
- **Step 2** — KGE recommender: load CSVs → build graph → k-fold CV +
  relation-ablation experiments → train final model → write recommendations.
- **Step 3** — plotting / summary table generation from the recommendations
  CSV (added this session).

## 4. Step 2 flags

| Flag | Purpose |
|---|---|
| `--benchmark` | use Hetionet CSVs from `input/benchmark/`, skip ALS/BPR, only "Full model"/"No veto" experiments |
| `--models X Y Z` | space-separated KGE models to train/compare (`ComplEx RotatE TransE DistMult`) |
| `--skip-experiments` | run only the "Full model" experiment, skip the full relation-ablation sweep |
| `--cv-k N` | number of cross-validation folds |
| `--epochs N` | training epochs per model |
| `--quick` | single model, no CV, fast sanity check |
| `--loo` | leave-one-out evaluation (GPU recommended) |

## 5. Step 3 (plotting/summary) flags

| Flag | Purpose |
|---|---|
| `--plot-mode` | `drug` \| `disease` \| `combined` \| `disease-batch` \| `summary` |
| `--plot-model` | which model's recommendations CSV to read (default `ComplEx`) |
| `--drug ID [ID ...]` | drug ID(s) for `drug`/`combined` mode |
| `--disease ID [ID ...]` | disease ID(s) for `disease`/`combined` mode |
| `--min-drugs N` | (disease-batch) minimum drugs linked to a disease to plot it |
| `--max-plots N` | (disease-batch) cap on number of plots generated |
| `--n-diseases N` | (summary) number of top diseases in the table |
| `--n-drugs-per-disease N` | (summary) number of top drugs per disease in the table |

Example usage:
```bash
bash standalone/run_pharmalink-kg.sh --step 3 --plot-mode summary \
    --n-diseases 10 --n-drugs-per-disease 5

bash standalone/run_pharmalink-kg.sh --step 3 --plot-mode combined \
    --drug CHEBI:10023 --disease DOID:3382

bash standalone/run_pharmalink-kg.sh --step 3 --plot-mode disease-batch \
    --min-drugs 3 --max-plots 20
```

## 6. Key scientific findings on the real dataset

- KGE models (ComplEx) substantially underperform simple matrix-factorisation
  baselines (ALS, BPR) on indication prediction for this dataset size
  (ComplEx MRR≈0.014 vs ALS MRR≈0.183). Worth reporting directly — either the
  extra relational structure isn't adding value here, or the KGE model needs
  further tuning.
- On Hetionet, ComplEx is only marginally above the random baseline
  (MRR≈0.014–0.018 vs random≈0.0014), reflecting genuine graph sparsity rather
  than a pipeline bug — confirmed only after fixing the corrupted-data bugs
  above, which had previously produced artificially inflated (MRR≈1.0) results.
- The contraindication veto correctly propagates through structural/class
  similarity edges even for drugs with no direct contraindication evidence —
  e.g. a drug similar to several GnRH-analog-class compounds inherits a veto
  for a disease none of its closest neighbours individually documents,
  demonstrating genuine multi-hop relational inference rather than simple
  memorisation.

## 7. grep / sed quick reference

**grep** — locate text/lines before editing.
```bash
grep -n "pattern" file.py
grep -rn "pattern" some_dir/
```

**sed** — edit text in place once you know exactly what to change.
```bash
sed -i 's/old_text/new_text/' file.py
sed -n '100,120p' file.py     # peek without editing
```

Always `grep` first to confirm the match is unique, then `sed -i` — there is
no undo.