#!/usr/bin/env python3
# --- Run on the server (inside Docker, from ~/pharmalink-kg) ---
#   bash tools/run.sh check_specific.py release_notes/v2_only_sample.csv /home/mpato/MedJsonify/database/output
# (tools/run.sh runs the script in the pharmalink-kg image as your user; see tools/README.md)
# --- end ---
"""For the v2-only sample: does v3 hold the same drug with a more specific disease (name containing the v2 one)?
Usage: python3 check_specific.py SAMPLE_CSV EXPORT_DIR"""
import csv, sys
sample, ex = sys.argv[1], sys.argv[2]
names = {r["code"]: r["name"] for r in csv.DictReader(open(f"{ex}/diseases.csv", encoding="utf-8"))}
v3 = {}
for rel in ("indicated", "contraindicated"):
    rows = [r for r in csv.reader(open(f"{ex}/{rel}.csv", encoding="utf-8")) if r]
    rows = [r for r in rows if any(c.isdigit() for c in r[0])]      # drop a header row
    for d, x in (r[:2] for r in rows):
        v3.setdefault((rel, d), set()).add(x)
for i, r in enumerate(csv.DictReader(open(sample, encoding="utf-8")), 1):
    word = r["disease_name"].lower()
    hits = sorted(f"{x} {names.get(x, '')}" for x in v3.get((r["relation"], r["drug"]), ())
                  if word in names.get(x, "").lower() and x != r["disease"])
    print(f"{i:2} {r['relation'][:6]} {r['drug_name'][:20]:20} {r['disease_name'][:28]:28} -> {'; '.join(hits) or '-'}")