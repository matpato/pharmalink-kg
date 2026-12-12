#!/usr/bin/env python3
# --- Run on the server (inside Docker, from ~/pharmalink-kg) ---
#   bash tools/run.sh descriptor_stats.py similarity --dataset standalone/input/dataset
#   bash tools/run.sh descriptor_stats.py distmult --output standalone/output --threshold 0.2
#   bash tools/run.sh descriptor_stats.py v2sample --pairs release_notes/pairs_only_v2.csv \
#       --export /home/mpato/MedJsonify/database/output \
#       --records /home/mpato/MedJsonify/jsonify/output/xml_files --n 20 --out release_notes/v2_only_sample.csv
# (tools/run.sh runs the script in the pharmalink-kg image as your user; see tools/README.md)
# --- end ---
"""Numbers for the open descriptor TODOs (PharmaLinkDB v3, 10 Dec 2026). Reads only, except --out files.

  similarity  pairs at Tanimoto 1.0, degree distribution and highest-degree drugs and diseases,
              HPO root/ancestor exclusions recorded in disease_similar.meta.json, sample of HP-HP pairs
  distmult    DistMult (and all models) contraindication MRR per seed and fold; runs below a threshold
  v2sample    random sample of v2 pairs that are absent in v3 although drug and disease are both in v3,
              with the v3 label text of that drug around the disease name, for a manual check

Usage (inside the pharmalink-kg image, from ~/pharmalink-kg):
  python3 tools/descriptor_stats.py similarity --dataset standalone/input/dataset
  python3 tools/descriptor_stats.py distmult --output standalone/output --threshold 0.2
  python3 tools/descriptor_stats.py v2sample --pairs release_notes/pairs_only_v2.csv \
      --export /home/mpato/MedJsonify/database/output --records /home/mpato/MedJsonify/jsonify/output/xml_files \
      --n 20 --out release_notes/v2_only_sample.csv
"""
import argparse
import collections
import csv
import glob
import json
import random
import re
import statistics
from pathlib import Path


def table(path):
    """(header or None, rows); a header has no digit in its first two cells."""
    r = [x for x in csv.reader(open(path, encoding="utf-8")) if x]
    if r and not any(c.isdigit() for c in r[0][0] + r[0][1]):
        return r[0], r[1:]
    return None, r


def col(header, names, default):
    if header:
        low = [h.lower() for h in header]
        for n in names:
            if n in low:
                return low.index(n)
    return default


# ------------------------------------------------------------------ similarity
def similarity(a):
    d = Path(a.dataset)
    names = {}
    for f, k in (("drugs.csv", "code"), ("diseases.csv", "code")):
        if (d / f).exists():
            with open(d / f, encoding="utf-8") as fh:
                for r in csv.DictReader(fh):
                    names[r[k]] = r.get("name", "")
    for f, score_names, kind in (("drug_similar.csv", ("tanimoto",), "drug"),
                                 ("disease_similar.csv", ("score", "jaccard"), "disease")):
        h, rows = table(d / f)
        si = col(h, score_names, 4)
        pairs = {}
        for r in rows:
            p = frozenset(r[:2])
            if len(p) == 2:
                pairs[p] = float(r[si])
        deg = collections.Counter(x for p in pairs for x in p)
        degs = sorted(deg.values())
        print(f"\n== {kind} similarity ({f}): header {h}")
        print(f"  {len(rows)} rows, {len(pairs)} pairs, {len(deg)} {kind}s with an edge")
        print(f"  degree: median {statistics.median(degs)}, mean {statistics.mean(degs):.2f}, max {degs[-1]}; "
              f"degree 1: {sum(x == 1 for x in degs)}, >= 5: {sum(x >= 5 for x in degs)}, >= 10: {sum(x >= 10 for x in degs)}")
        print(f"  top 10 by degree:")
        for x, k in deg.most_common(10):
            print(f"    {k:3}  {x:16} {names.get(x, '')}")
        ones = sorted(pairs.items(), key=lambda kv: sorted(kv[0]))
        ones = [(sorted(p), s) for p, s in ones if s >= 0.9999995]
        print(f"  pairs with score 1.0: {len(ones)}")
        if kind == "drug":
            for (x, y), s in ones:
                print(f"    {x:10} {names.get(x, '')[:30]:30}  {y:10} {names.get(y, '')[:30]}")
        if kind == "disease":
            pre = lambda x: re.match(r"[A-Za-z]+", x).group()
            by = collections.Counter("-".join(sorted({pre(x) for x in p})) for p in pairs)
            print(f"  pairs by ontology: {dict(by)}")
            meta = d / "disease_similar.meta.json"
            if meta.exists():
                m = json.load(open(meta))
                ex = m.get("excluded_ancestors_HP") or []
                print(f"  meta: excluded_ancestors_HP has {len(ex)} ids; HP:0000001 in it: {'HP:0000001' in ex}; "
                      f"HP:0000118 (phenotypic abnormality) in it: {'HP:0000118' in ex}")
                organ = [x for x in ("HP:0000707", "HP:0001626", "HP:0000818", "HP:0025031", "HP:0000119",
                                     "HP:0001939", "HP:0000152", "HP:0040064") if x in ex]
                print(f"  organ-system classes (children of HP:0000118) excluded too: {organ or 'none'}")
                print(f"  other meta keys: {sorted(k for k in m if not k.startswith('excluded_ancestors'))}")
            hp = [(sorted(p), s) for p, s in pairs.items() if all(x.startswith("HP:") for x in p)]
            random.Random(1).shuffle(hp)
            print("  10 random HP-HP pairs (check that they are sensible):")
            for (x, y), s in hp[:10]:
                print(f"    {s:.3f}  {x} {names.get(x, '')[:35]:35}  {y} {names.get(y, '')[:35]}")


# ------------------------------------------------------------------ distmult
def distmult(a):
    files = sorted(glob.glob(f"{a.output}/dataset_seed*/cv_results_incremental_k5_dim64_ep1200.csv"))
    if not files:
        raise SystemExit(f"no cv_results files under {a.output}/dataset_seed*/")
    with open(files[0]) as fh:
        header = next(csv.reader(fh))
    print("columns:", header)
    low = [h.lower() for h in header]
    mcol = next((header[i] for i, h in enumerate(low) if h in ("model", "model_name")), None)
    rcol = next((header[i] for i, h in enumerate(low) if h == "relation"), None)
    fcol = next((header[i] for i, h in enumerate(low) if h == "fold"), None)
    mrr = next((header[i] for i, h in enumerate(low) if h in ("mrr", "filtered_mrr", "mrr_filtered")), None) or \
        next((header[i] for i, h in enumerate(low) if "mrr" in h and "std" not in h), None)
    h10 = next((header[i] for i, h in enumerate(low) if "hits" in h and "10" in h), None)
    print(f"using model={mcol} relation={rcol} fold={fcol} mrr={mrr} hits@10={h10}")
    runs = collections.defaultdict(list)
    for f in files:
        seed = re.search(r"seed(\d+)", f).group(1)
        for r in csv.DictReader(open(f)):
            if not r.get(mrr):
                continue
            runs[(r[mcol], r[rcol])].append((int(seed), int(float(r[fcol])), float(r[mrr]),
                                             float(r[h10]) if h10 and r.get(h10) else None))
    for (m, rel), v in sorted(runs.items()):
        vals = [x[2] for x in v]
        low_runs = [x for x in v if x[2] < a.threshold]
        print(f"\n{m:9} {rel:20} n={len(v):2}  MRR mean {statistics.mean(vals):.3f} sd {statistics.stdev(vals):.3f} "
              f"min {min(vals):.3f} median {statistics.median(vals):.3f} max {max(vals):.3f}  below {a.threshold}: {len(low_runs)}")
        if low_runs and m.lower().startswith("distmult"):
            for s, fo, x, h in sorted(low_runs):
                print(f"    seed {s} fold {fo}: MRR {x:.3f}" + (f", Hits@10 {h:.3f}" if h is not None else ""))
            rest = [x[2] for x in v if x[2] >= a.threshold]
            if rest:
                print(f"    without them: n={len(rest)} MRR mean {statistics.mean(rest):.3f} sd "
                      f"{statistics.stdev(rest) if len(rest) > 1 else 0:.3f}")


# ------------------------------------------------------------------ v2sample
def key(x):
    s = str(x).strip()
    m = re.match(r"^([A-Za-z.]+)[:_](\w+)$", s)
    return f"{m.group(1).upper()}:{m.group(2)}" if m else s.upper()


def v2sample(a):
    ex = Path(a.export)
    with open(ex / "diseases.csv", encoding="utf-8") as fh:
        dis = {r["code"]: r for r in csv.DictReader(fh)}
    with open(ex / "drugs.csv", encoding="utf-8") as fh:
        drugs = {r["code"]: r for r in csv.DictReader(fh)}
    k2drug = {key(c): c for c in drugs}
    k2dis = {key(c): c for c in dis}
    labels = collections.defaultdict(set)
    ents = {}                                  # relation -> (drug keys, disease keys) of that relation in v3
    for rel, f in (("indicated", "indicated_provenance.csv"), ("contraindicated", "contraindicated_provenance.csv")):
        dk, xk = set(), set()
        with open(ex / f, encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                labels[r["drug_code"]].add(r["set_id"])
                dk.add(key(r["drug_code"])); xk.add(key(r["disease_code"]))
        ents[rel] = (dk, xk)
    recs = {}
    for f in Path(a.records).rglob("*.json"):
        try:
            r = json.loads(f.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError):
            continue
        for x in (r if isinstance(r, list) else [r]):
            if isinstance(x, dict) and x.get("setId"):
                recs[x["setId"]] = x
    with open(a.pairs, encoding="utf-8") as fh:
        cand = [r for r in csv.DictReader(fh) if key(r["drug"]) in k2drug and key(r["disease"]) in k2dis]
    print(f"v2-only pairs with drug and disease anywhere in v3: {len(cand)}")
    # as in changes_v2_v3.py: drug and disease both occur in the SAME relation in v3
    cand = [r for r in cand if key(r["drug"]) in ents[r["relation"]][0] and key(r["disease"]) in ents[r["relation"]][1]]
    print(f"v2-only pairs with drug and disease in the same v3 relation (descriptor: 325 + 69): {len(cand)} "
          f"({collections.Counter(r['relation'] for r in cand)})")
    if not cand:
        raise SystemExit("no candidate pairs: check the file names and identifier forms")
    rng = random.Random(a.seed)
    per = {rel: [r for r in cand if r["relation"] == rel] for rel in ("indicated", "contraindicated")}
    n_ci = min(len(per["contraindicated"]), max(1, round(a.n * len(per["contraindicated"]) / max(len(cand), 1))))
    pick = rng.sample(per["indicated"], min(a.n - n_ci, len(per["indicated"]))) + rng.sample(per["contraindicated"], n_ci)
    field = {"indicated": "indications", "contraindicated": "contraindications"}
    out = []
    for r in pick:
        dcode, xcode = k2drug[key(r["drug"])], k2dis[key(r["disease"])]
        terms = {t.lower() for t in (dis[xcode].get("name", ""), dis[xcode].get("matched_text", "")) if t}
        hits, n = [], 0
        for sid in sorted(labels[dcode]):
            text = recs.get(sid, {}).get(field[r["relation"]]) or ""
            text = text if isinstance(text, str) else " ".join(map(str, text))
            n += bool(text)
            for t in terms:
                i = text.lower().find(t)
                if i >= 0:
                    hits.append(f"[{sid[:8]}] …{text[max(0, i - 200):i + 200]}…")
                    break
        out.append({"relation": r["relation"], "drug": dcode, "drug_name": drugs[dcode].get("name", ""),
                    "disease": xcode, "disease_name": dis[xcode].get("name", ""),
                    "v3_labels_of_drug": len(labels[dcode]), "labels_with_section_text": n,
                    "labels_mentioning_disease": len(hits), "snippets": "\n\n".join(hits[:3]),
                    "dailymed": " ".join(f"https://dailymed.nlm.nih.gov/dailymed/lookup.cfm?setid={s}"
                                         for s in sorted(labels[dcode])[:3]),
                    "cause": "", "notes": ""})
    with open(a.out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    print(f"{len(out)} pairs written to {a.out}; disease named in a v3 label of the drug: "
          f"{sum(o['labels_mentioning_disease'] > 0 for o in out)}")
    print("cause codes to fill: P = population/negation text removed; L = not in the v3 label versions (label changed or "
          "drug's labels outside the window); V = veto (now contraindicated); N = v3 NER/normalisation misses it; "
          "E = v2 error (pair wrong in v2); O = other")


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    s = sp.add_parser("similarity"); s.add_argument("--dataset", required=True)
    d = sp.add_parser("distmult"); d.add_argument("--output", required=True); d.add_argument("--threshold", type=float, default=0.2)
    v = sp.add_parser("v2sample")
    for x in ("--pairs", "--export", "--records", "--out"):
        v.add_argument(x, required=True)
    v.add_argument("--n", type=int, default=20); v.add_argument("--seed", type=int, default=20261210)
    a = ap.parse_args()
    {"similarity": similarity, "distmult": distmult, "v2sample": v2sample}[a.cmd](a)


if __name__ == "__main__":
    main()