#!/usr/bin/env python3
# --- Run on the server (inside Docker, from ~/pharmalink-kg) ---
#   bash tools/run.sh results_table.py --output-root standalone/output --out release_notes/results_v3.csv
# (tools/run.sh runs the script in the pharmalink-kg image as your user; see tools/README.md)
# --- end ---
"""Reference results for the descriptor: mean +/- std of MRR and Hits@10 per model and relation,
over all seeds x folds of the PharmaLinkDB seed runs (standard library only).

Reads  standalone/output/dataset_seed*/cv_results_incremental_k5_dim64_ep1200.csv
Writes results_v3.csv (one row per model x relation) and prints LaTeX rows for the descriptor table.

  python3 tools/results_table.py --output-root standalone/output [--experiment "Full model"]
"""
import argparse
import csv
import glob
import os
import statistics as st
from collections import defaultdict

ORDER = ["RotatE", "RGCN", "DistMult", "TransE", "ComplEx", "BPR", "ALS"]
RELS = ["is_indicated", "is_contraindicated"]


def num(x):
    """float, or None for an empty or missing cell (ALS/BPR rows leave some columns empty)."""
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def fmt(vals):
    if not vals:
        return None
    m = st.mean(vals)
    s = st.stdev(vals) if len(vals) > 1 else 0.0
    return m, s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output-root", default="standalone/output")
    ap.add_argument("--pattern", default="dataset_seed*/cv_results_incremental_k5_dim64_ep1200.csv")
    ap.add_argument("--experiment", default="Full model")
    ap.add_argument("--out", default="results_v3.csv")
    a = ap.parse_args()

    files = sorted(glob.glob(os.path.join(a.output_root, a.pattern)))
    runs = defaultdict(list)                  # (model, rel) -> [(seed, fold, mrr, h10, n_test)]
    skipped = 0
    for f in files:
        seed = os.path.basename(os.path.dirname(f)).replace("dataset_seed", "")
        for r in csv.DictReader(open(f, encoding="utf-8")):
            if r["experiment"] != a.experiment:
                continue
            mrr, h10 = num(r.get("MRR")), num(r.get("Hits@10"))
            if mrr is None:
                skipped += 1
                continue
            runs[(r["model"], r["relation"])].append(
                (seed, r["fold"], mrr, h10, num(r.get("n_test"))))

    print(f"{len(files)} files; experiment '{a.experiment}'; rows without MRR skipped: {skipped}")
    rows = []
    for model in ORDER + sorted({m for m, _ in runs} - set(ORDER)):
        for rel in RELS:
            v = runs.get((model, rel))
            if not v:
                continue
            seeds = sorted({x[0] for x in v})
            mrr = fmt([x[2] for x in v]); h10 = fmt([x[3] for x in v if x[3] is not None]) or (float("nan"), float("nan"))
            # spread of the seed means (seed variation without fold variation)
            seed_mrr = [st.mean([x[2] for x in v if x[0] == s]) for s in seeds]
            sm = fmt(seed_mrr)
            dup = len(v) - len({(x[0], x[1]) for x in v})
            rows.append({"model": model, "relation": rel, "runs": len(v), "seeds": len(seeds),
                         "MRR_mean": round(mrr[0], 4), "MRR_std": round(mrr[1], 4),
                         "Hits10_mean": round(h10[0], 4), "Hits10_std": round(h10[1], 4),
                         "MRR_seedmeans_std": round(sm[1], 4), "MRR_min": round(min(x[2] for x in v), 4),
                         "MRR_max": round(max(x[2] for x in v), 4),
                         "n_test_mean": (round(st.mean(n), 1) if (n := [x[4] for x in v if x[4] is not None]) else ""),
                         "duplicate_runs": dup})

    with open(a.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader(); w.writerows(rows)

    print(f"{'model':9} {'relation':19} {'runs':>4}  MRR mean±std   Hits@10 mean±std  seed-mean std  min–max")
    for r in rows:
        print(f"{r['model']:9} {r['relation']:19} {r['runs']:>4}  {r['MRR_mean']:.3f}±{r['MRR_std']:.3f}"
              f"     {r['Hits10_mean']:.3f}±{r['Hits10_std']:.3f}       {r['MRR_seedmeans_std']:.3f}"
              f"        {r['MRR_min']:.3f}–{r['MRR_max']:.3f}"
              + ("   DUPLICATES!" if r["duplicate_runs"] else ""))

    print("\n% LaTeX rows for the descriptor table (MRR, Hits@10 per relation)")
    by = {(r["model"], r["relation"]): r for r in rows}
    for model in ORDER:
        cells = []
        for rel in RELS:
            r = by.get((model, rel))
            if r is None:
                cells += ["--", "--"]
            else:
                cells += [f"\\pmv{{{r['MRR_mean']:.3f}}}{{{r['MRR_std']:.3f}}}",
                          f"\\pmv{{{r['Hits10_mean']:.3f}}}{{{r['Hits10_std']:.3f}}}"]
        if any(c != "--" for c in cells):
            name = "R-GCN" if model == "RGCN" else model
            print(f"{name:8} & " + " & ".join(cells) + " \\\\")
    print(f"\nWritten {a.out}")


if __name__ == "__main__":
    main()