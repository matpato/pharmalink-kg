#!/usr/bin/env python3
"""Inventory standalone/output and assemble release_v3/results/ for the Zenodo deposit.

The paper (section 5) promises: full per-fold results across all metrics, the
complete diagnostic sweep, and per-drug recommendation output for all five models.

Default is a report. Nothing is copied until --write.

  python3 assemble_results.py
  python3 assemble_results.py --write
  python3 assemble_results.py --write --recs all      # every recommendation file
"""
import argparse, re, shutil, sys
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--output", default="standalone/output")
ap.add_argument("--release", default="release_v3")
ap.add_argument("--write", action="store_true")
ap.add_argument("--recs", choices=["reference", "all", "none"], default="reference",
                help="which kge_recommendations_* files to include (default: reference runs only)")
a = ap.parse_args()

OUT, REL = Path(a.output), Path(a.release)
if not OUT.is_dir():
    sys.exit(f"STOP: {OUT} not found (run from the repository root)")

def mb(paths): return sum(p.stat().st_size for p in paths) / 1e6

# metric files always included; recommendations handled separately
METRIC = ("cv_results_incremental", "experiment_results", "benchmark_results", "veto_eval")

def classify(d: Path):
    """-> (dataset, destination subpath, kind) or None if not a run folder."""
    name = d.name
    m = re.match(r"^dataset_seed(\d+)(?:_k(\d+)_ep(\d+))?(?:_(\w+))?$", name)
    if m and not name.endswith(("_folds", "_sudotest")) and ".partial" not in name:
        seed, k, ep, label = m.group(1), m.group(2) or "5", m.group(3) or "1200", m.group(4)
        if label == "ablation":
            return "pharmalinkdb", f"pharmalinkdb/ablation/seed_{seed}/k{k}_ep{ep}", "ablation"
        if label:
            return None                      # other labelled runs (det, cpu, ...) left out
        kind = "reference" if (k, ep) == ("5", "1200") else "sweep"
        return "pharmalinkdb", f"pharmalinkdb/seed_{seed}/k{k}_ep{ep}", kind
    m = re.match(r"^(hetionet|medic|pharmacotherapydb)_seed(\d+)(?:_k(\d+)_ep(\d+))?$", name)
    if m:
        ds, seed, k, ep = m.group(1), m.group(2), m.group(3) or "5", m.group(4) or "1200"
        kind = "reference" if (k, ep) == ("5", "1200") else "sweep"
        return ds, f"benchmarks/{ds}/seed_{seed}/k{k}_ep{ep}", kind
    return None

plan, skipped = [], []
for d in sorted(p for p in OUT.iterdir() if p.is_dir()):
    if d.name == "benchmark":
        for b in sorted(p for p in d.iterdir() if p.is_dir()):
            c = classify(b)
            (plan.append((b, *c)) if c else skipped.append(b))
        continue
    c = classify(d)
    (plan.append((d, *c)) if c else skipped.append(d))

# diagnostic sweep (Figure 7, Table 9)
sweep = sorted((OUT / "diagnostic" / "dataset").glob("*.csv")) if (OUT / "diagnostic" / "dataset").is_dir() else []

print(f"{'destination':52} {'kind':10} {'metric':>7} {'recs':>5} {'MB':>8}")
tot_m = tot_r = 0.0
for src, ds, dest, kind in plan:
    met = [p for p in src.glob("*.csv") if p.name.startswith(METRIC)]
    rec = sorted(src.glob("kge_recommendations_*.csv"))
    tot_m += mb(met); tot_r += mb(rec)
    print(f"{dest:52} {kind:10} {len(met):7} {len(rec):5} {mb(met)+mb(rec):8.1f}")

print(f"\n{len(plan)} run folders | metric files {tot_m:.1f} MB | recommendations {tot_r:.1f} MB")
print(f"diagnostic sweep: {len(sweep)} file(s), {mb(sweep):.1f} MB"
      + (f" ({', '.join(p.name for p in sweep[:3])}...)" if sweep else " -- NOT FOUND"))
if skipped:
    print("\nnot included (by-products, labelled or partial runs):")
    for s in skipped: print("  ", s.relative_to(OUT))

keep_rec = {"reference": lambda k: k == "reference", "all": lambda k: True,
            "none": lambda k: False}[a.recs]
sel_mb = sum(mb([p for p in s.glob("*.csv") if p.name.startswith(METRIC)])
             + (mb(sorted(s.glob("kge_recommendations_*.csv"))) if keep_rec(k) else 0)
             for s, _, _, k in plan) + mb(sweep)
print(f"\nwith --recs {a.recs}: {sel_mb:.1f} MB would be copied")

if not a.write:
    print("\nreport only. Add --write to copy into " + str(REL / "results")); sys.exit(0)

root = REL / "results"
root.mkdir(parents=True, exist_ok=True)
n = 0
for src, ds, dest, kind in plan:
    dst = root / dest
    dst.mkdir(parents=True, exist_ok=True)
    files = [p for p in src.glob("*.csv") if p.name.startswith(METRIC)]
    if keep_rec(kind):
        files += sorted(src.glob("kge_recommendations_*.csv"))
    for p in files:
        shutil.copy2(p, dst / p.name); n += 1
if sweep:
    (root / "diagnostic").mkdir(exist_ok=True)
    for p in sweep:
        shutil.copy2(p, root / "diagnostic" / p.name); n += 1

(root / "README.md").write_text(f"""# Results archive

Run output for the results reported in the paper (section 5). The dataset itself is
in the parent folder; these files are model output, not data.

## Layout

- `pharmalinkdb/seed_<s>/k<k>_ep<e>/`           cross-validation runs
- `pharmalinkdb/ablation/seed_<s>/k<k>_ep<e>/`  ablation configurations (Table 4)
- `benchmarks/<name>/seed_<s>/k<k>_ep<e>/`      Hetionet, MeDIC, PharmacotherapyDB
- `diagnostic/`                                 epoch/dimension sweep (Figure 7, Table 9)

## Files in each run folder

- `cv_results_incremental_*.csv`  per-fold metrics, every model and relation
- `experiment_results_*.csv` / `benchmark_results_*.csv`  mean +/- std over folds
- `veto_eval_*.csv`               held-out veto evaluation (datasets with a native
                                  contraindication relation only)
- `kge_recommendations_<model>_*.csv`  per-drug ranked candidates from the final model
  (included for the k=5, 1,200-epoch reference runs; --recs {a.recs})

`k<k>_ep<e>` gives the fold count and epoch budget. The standardized budget is
k=5, 1,200 epochs, embedding dimension 64. The evaluation folds for the k=5 and
k=3 runs are deposited in `../splits/`.

Seeds: the fold assignment seed and the training seeds derive from it
(fold seed = seed * 100 + fold index). The diagnostic sweep is single-seed (seed 1).
""")
print(f"\nCopied {n} files into {root}")
print("Now regenerate the manifest and SHA256SUMS, then rerun verify_release.py.")