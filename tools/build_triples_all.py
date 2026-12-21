#!/usr/bin/env python3
"""Build release_v3/triples_all.csv (head,relation,tail) from the four source files,
and check it against the exported CV folds.

The source files are not triples: the clinical ones are bare pairs, the similarity
ones carry scores. This adds the relation column, drops the extra columns, and
reports how the result compares with the folds (which hold the graph as the loader
built it, similarity edges in both directions).

  python3 build_triples_all.py --release release_v3 --report-only
  python3 build_triples_all.py --release release_v3 --both-directions
"""
import argparse, csv, sys
from collections import Counter
from pathlib import Path

# source file -> relation name. Relation names must match the fold files.
SOURCES = [
    ("triples_indicated.csv",          "is_indicated",            False),
    ("triples_contraindicated.csv",    "is_contraindicated",      False),
    ("triples_drug_similarity.csv",    "is_structurally_similar", True),
    ("triples_disease_similarity.csv", "is_disease_similar",      True),
]

ap = argparse.ArgumentParser()
ap.add_argument("--release", default="release_v3")
ap.add_argument("--out", default=None, help="default: <release>/triples_all.csv")
ap.add_argument("--both-directions", action="store_true",
                help="write each similarity pair twice (a,b and b,a), as the loader does")
ap.add_argument("--report-only", action="store_true", help="check, write nothing")
a = ap.parse_args()

rel_dir = Path(a.release)
out_path = Path(a.out) if a.out else rel_dir / "triples_all.csv"

rows, report = [], []
for fname, relation, is_sim in SOURCES:
    p = rel_dir / fname
    if not p.exists():
        sys.exit(f"STOP: {p} not found")
    with open(p, newline="", encoding="utf-8") as f:
        r = csv.reader(f)
        header = next(r)
        if len(header) < 2:
            sys.exit(f"STOP: {p} has fewer than 2 columns: {header}")
        pairs = [(row[0].strip(), row[1].strip()) for row in r if len(row) >= 2 and row[0].strip()]
    dupes = len(pairs) - len(set(pairs))
    selfl = sum(1 for h, t in pairs if h == t)
    rev = sum(1 for h, t in pairs if (t, h) in set(pairs) and h != t)
    report.append((fname, relation, header[:2], len(pairs), dupes, selfl, rev))
    for h, t in pairs:
        rows.append((h, relation, t))
        if is_sim and a.both_directions and h != t:
            rows.append((t, relation, h))

print(f"{'file':34} {'relation':24} {'cols':28} {'rows':>6} {'dup':>5} {'self':>5} {'rev':>5}")
for fname, relation, cols, n, d, s, rv in report:
    print(f"{fname:34} {relation:24} {','.join(cols):28} {n:6} {d:5} {s:5} {rv:5}")
print(f"\ntriples_all would hold {len(rows)} rows "
      f"({'both directions' if a.both_directions else 'one direction'} for similarity)")

# --- compare with the folds: train + test of one fold = the whole graph ----------
for k in ("k5", "k3"):
    fold_dir = rel_dir / "splits" / "seed_1" / k
    if not fold_dir.is_dir():
        print(f"\n[{k}] no folds at {fold_dir} -- skipped")
        continue
    graph = Counter()
    for part in ("train", "test"):
        p = fold_dir / f"fold_0_{part}.csv"
        if not p.exists():
            print(f"\n[{k}] {p} missing -- skipped"); break
        with open(p, newline="", encoding="utf-8") as f:
            r = csv.reader(f); next(r)
            for row in r:
                if len(row) >= 3:
                    graph[row[1]] += 1
    else:
        mine = Counter(rel for _, rel, _ in rows)
        print(f"\n[{k}] seed_1 fold_0 train+test vs triples_all:")
        print(f"  {'relation':26} {'folds':>8} {'triples_all':>12}  note")
        for rel in sorted(set(graph) | set(mine)):
            g, m = graph.get(rel, 0), mine.get(rel, 0)
            if g == 0:   note = "NOT IN FOLDS - check the relation name"
            elif m == 0: note = "NOT IN triples_all - missing source file?"
            elif g == m: note = "match"
            elif g == 2 * m: note = "folds have both directions (use --both-directions)"
            else: note = f"differ by {g - m} (min-degree filter removes entities)"
            print(f"  {rel:26} {g:8} {m:12}  {note}")

if a.report_only:
    print("\n--report-only: nothing written."); sys.exit(0)

seen, uniq = set(), []
for t in rows:
    if t not in seen:
        seen.add(t); uniq.append(t)
if len(uniq) != len(rows):
    print(f"\nremoved {len(rows) - len(uniq)} duplicate triples")

with open(out_path, "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(["head", "relation", "tail"])
    w.writerows(uniq)
print(f"\nWrote {out_path} ({len(uniq)} triples)")
print("Now regenerate manifest.json / SHA256SUMS, and add a row to the descriptor file table.")