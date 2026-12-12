#!/usr/bin/env python3
# --- Run on the server (inside Docker, from ~/pharmalink-kg) ---
#   bash tools/run.sh check_folds.py standalone/folds_work/out/splits standalone/input/dataset
# (tools/run.sh runs the script in the pharmalink-kg image as your user; see tools/README.md)
# --- end ---
"""Check exported CV folds against the dataset (9 Dec 2026). Reads only.

For every seed/k/fold: triples per relation in train and test; overlap of train and test;
test entities absent from train; whether train + test is the same graph in every fold; whether
the test files partition the clinical triples; how many triples and entities the min-degree
filter removed. Answers the descriptor TODO "relations present in the test files".

Usage: python3 check_folds.py <splits dir> <dataset dir with indicated.csv ...>
       e.g. standalone/folds_work/out/splits standalone/input/dataset
"""
import csv
import sys
from collections import Counter, defaultdict
from pathlib import Path


def read(path):
    with open(path, encoding="utf-8") as f:
        r = [tuple(x) for x in csv.reader(f) if x]
    return r[1:] if r and r[0] == ("head", "relation", "tail") else r


def rows(path):
    r = [x for x in csv.reader(open(path, encoding="utf-8")) if x]
    if r and not any(c.isdigit() for c in r[0][0] + r[0][1]):
        r = r[1:]
    return r


splits, data = Path(sys.argv[1]), Path(sys.argv[2])
files = {"indicated": "indicated.csv", "contraindicated": "contraindicated.csv",
         "drug_similar": "drug_similar.csv", "disease_similar": "disease_similar.csv"}
src = {k: {tuple(r[:2]) for r in rows(data / f)} for k, f in files.items() if (data / f).exists()}
ents_all = {x for p in src.values() for t in p for x in t}
print("dataset:", {k: len(v) for k, v in src.items()}, f"entities {len(ents_all)}")

summary = []
for kdir in sorted(splits.glob("seed_*/k*")):
    folds = sorted({int(p.stem.split("_")[1]) for p in kdir.glob("fold_*_test.csv")})
    graphs, tests = [], []
    print(f"\n== {kdir.relative_to(splits)}: folds {folds}")
    for i in folds:
        tr, te = read(kdir / f"fold_{i}_train.csv"), read(kdir / f"fold_{i}_test.csv")
        str_, ste = set(tr), set(te)
        tr_ents = {x for h, _, t in tr for x in (h, t)}
        unseen = {x for h, _, t in te for x in (h, t)} - tr_ents
        print(f"  fold {i}: train {dict(sorted(Counter(r for _, r, _ in tr).items()))}"
              f"\n          test  {dict(sorted(Counter(r for _, r, _ in te).items()))}"
              f"\n          dup rows train {len(tr) - len(str_)} test {len(te) - len(ste)}; "
              f"train∩test {len(str_ & ste)}; test entities not in train {len(unseen)}")
        graphs.append(str_ | ste)
        tests.append(ste)
        summary.append((kdir.parent.name, i, Counter(r for _, r, _ in te)))
    g = graphs[0]
    print(f"  train∪test identical in every fold: {all(x == g for x in graphs)}; "
          f"triples {len(g)}, entities {len({x for h, _, t in g for x in (h, t)})} "
          f"(removed by min-degree: {len(ents_all) - len({x for h, _, t in g for x in (h, t)})} entities)")
    union = set().union(*tests)
    pairwise = sum(len(a & b) for j, a in enumerate(tests) for b in tests[j + 1:])
    coverage = g - union
    print(f"  test folds disjoint: {pairwise == 0}; triples in some test fold {len(union)}; "
          f"never tested (coverage set + anything kept in train) {len(coverage)} "
          f"{dict(sorted(Counter(r for _, r, _ in coverage).items()))}")

rels = sorted({r for _, _, c in summary for r in c})
print("\nTest triples per relation (compare n_test in cv_results; expected 693 ind / 408 CI per fold):")
print("seed      fold " + " ".join(f"{r[:18]:>18}" for r in rels))
for s, i, c in summary:
    print(f"{s:9} {i:4} " + " ".join(f"{c.get(r, 0):>18}" for r in rels))