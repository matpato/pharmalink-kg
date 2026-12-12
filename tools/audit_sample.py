#!/usr/bin/env python3
# --- Run on the server (inside Docker, from ~/pharmalink-kg) ---
#   bash tools/run.sh audit_sample.py sample --export /home/mpato/MedJsonify/database/output \
#       --records /home/mpato/MedJsonify/jsonify/output/xml_files --per-relation 100 --double 50 \
#       --seed 20261210 --out release_notes/audit
#   bash tools/run.sh audit_sample.py score --dir release_notes/audit
# (tools/run.sh runs the script in the pharmalink-kg image as your user; see tools/README.md)
# --- end ---
"""Manual audit of clinical triples against the label text (PharmaLinkDB v3, Dec 2026).

  sample: stratified random sample of the released pairs, one source label per pair, with the
          label's section text, written as two blinded annotation files.
  score:  precision of extraction and normalisation per relation (stratum-weighted, with 95% CI),
          share of triples that lose a clinical qualifier, and Cohen's kappa on the double set.

Strata: relation x disease vocabulary (DOID / HP / Orphanet) x support (1 label / >= 2 labels).
Allocation within a relation: proportional, with at least --min-per-stratum items per stratum.

sample (read-only on the release):
  python3 audit_sample.py sample --export <MedJsonify>/database/output \
      --records <folder of MedJsonify label JSON records, or unified_records.json.zip> \
      --per-relation 150 --double 100 --seed 20261209 --out audit/
  -> audit/audit_A1.csv (all items), audit/audit_A2.csv (double-annotated subset, no A1 columns),
     audit/audit_key.csv (strata and weights; do not give to annotators)

score:
  python3 audit_sample.py score --dir audit/

Codes (one per cell; blank = not annotated):
  extraction     Y = the cited section states this drug-condition relation with this polarity
                 N = it does not (negated, population description, drug target, other section, wrong drug)
                 U = cannot decide from the text
  normalisation  E = identifier denotes the stated condition (exact or synonym)
                 B = broader term   R = narrower term   W = wrong concept
  qualifier      Y = the label restricts the relation (subgroup, severity, line of therapy, adjunct or
                     combination only, formulation, age) and the triple drops it;  N = no restriction lost
"""
import argparse
import csv
import io
import json
import math
import random
import re
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

REL = {"ind": ("indicated", "indications"), "ci": ("contraindicated", "contraindications")}
ANN = ["extraction", "normalisation", "qualifier", "notes"]


def rows(path):
    r = [x for x in csv.reader(open(path, encoding="utf-8")) if x]
    if r and not any(c.isdigit() for c in r[0][0] + r[0][1]):
        r = r[1:]
    return r


def vocab(x):
    return re.match(r"[A-Za-z]+", x).group()


def load_records(path):
    """setId -> record, and document id -> record."""
    by_set, by_doc = {}, {}
    if path is None:
        return by_set, by_doc

    def add(obj):
        for r in obj if isinstance(obj, list) else [obj]:
            if isinstance(r, dict):
                if r.get("setId"):
                    by_set[r["setId"]] = r
                if r.get("id"):
                    by_doc[r["id"]] = r

    if str(path).endswith(".zip"):
        with zipfile.ZipFile(path) as z:
            for n in z.namelist():
                if n.endswith(".json"):
                    add(json.load(io.TextIOWrapper(z.open(n), encoding="utf-8")))
    else:
        for f in Path(path).rglob("*.json"):
            try:
                add(json.loads(f.read_text(encoding="utf-8")))
            except (json.JSONDecodeError, UnicodeDecodeError):
                pass
    return by_set, by_doc


def allocate(sizes, n, minimum):
    alloc = {h: min(s, minimum) for h, s in sizes.items()}
    left = n - sum(alloc.values())
    room = {h: sizes[h] - alloc[h] for h in sizes}
    tot = sum(room.values())
    if left > 0 and tot:
        extra = {h: left * room[h] / tot for h in sizes}
        for h in sizes:
            alloc[h] += min(room[h], int(extra[h]))
        rest = n - sum(alloc.values())
        for h in sorted(sizes, key=lambda h: extra[h] - int(extra[h]), reverse=True):
            if rest <= 0:
                break
            if alloc[h] < sizes[h]:
                alloc[h] += 1
                rest -= 1
    return alloc


def sample(a):
    rng = random.Random(a.seed)
    ex = a.export
    with open(ex / "drugs.csv", encoding="utf-8") as f:
        names_d = {r["code"]: r.get("name", "") for r in csv.DictReader(f)}
    with open(ex / "diseases.csv", encoding="utf-8") as f:
        names_e = {r["code"]: r.get("name", "") for r in csv.DictReader(f)}
    by_set, by_doc = load_records(a.records)
    print(f"label records loaded: {len(by_set)} by setId")
    items = []
    for rel, (fname, field) in REL.items():
        prov = defaultdict(list)
        with open(ex / f"{fname}_provenance.csv", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                prov[(r["drug_code"], r["disease_code"])].append(r)
        pairs = sorted({tuple(r[:2]) for r in rows(ex / f"{fname}.csv")})
        strata = defaultdict(list)
        for p in pairs:
            strata[(vocab(p[1]), "1 label" if len(prov[p]) == 1 else ">=2 labels")].append(p)
        alloc = allocate({h: len(v) for h, v in strata.items()}, a.per_relation, a.min_per_stratum)
        print(f"\n{fname}: {len(pairs)} pairs")
        for h in sorted(strata):
            print(f"  {h[0]:9} {h[1]:11} {len(strata[h]):5} pairs -> {alloc[h]:3} sampled")
            for p in rng.sample(strata[h], alloc[h]):
                src = rng.choice(sorted(prov[p], key=lambda r: (r["set_id"], r.get("document_id", ""))))
                rec = by_doc.get(src.get("document_id")) or by_set.get(src["set_id"]) or {}
                text = rec.get(field) or ""
                text = text if isinstance(text, str) else " ".join(map(str, text))
                nm = names_e.get(p[1], "")
                found = bool(nm) and nm.lower() in text.lower()
                items.append(dict(relation=fname, drug=p[0], drug_name=names_d.get(p[0], ""), disease=p[1],
                                  disease_name=nm, set_id=src["set_id"], document_id=src.get("document_id", ""),
                                  version=src.get("version", ""), effective_time=src.get("effective_time", ""),
                                  dailymed=f"https://dailymed.nlm.nih.gov/dailymed/lookup.cfm?setid={src['set_id']}",
                                  record_matches=("document" if src.get("document_id") in by_doc else
                                                  "setId only" if src["set_id"] in by_set else "none"),
                                  disease_name_in_text="yes" if found else "no",
                                  section_text=text[:a.max_text],
                                  _stratum=f"{fname}|{h[0]}|{h[1]}", _N=len(strata[h]), _n=alloc[h],
                                  _labels=len(prov[p])))
    rng.shuffle(items)
    for i, it in enumerate(items, 1):
        it["item"] = f"A{i:03d}"
    dbl = set(rng.sample([it["item"] for it in items], min(a.double, len(items))))
    a.out.mkdir(parents=True, exist_ok=True)
    base = ["item", "relation", "drug", "drug_name", "disease", "disease_name", "dailymed", "set_id",
            "document_id", "version", "effective_time", "record_matches", "disease_name_in_text", "section_text"]
    for who, subset in (("A1", items), ("A2", [it for it in items if it["item"] in dbl])):
        with open(a.out / f"audit_{who}.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(base + ANN)
            for it in subset:
                w.writerow([it[c] for c in base] + [""] * len(ANN))
    with open(a.out / "audit_key.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["item", "stratum", "N_stratum", "n_stratum", "weight", "labels_for_pair", "double"])
        for it in items:
            w.writerow([it["item"], it["_stratum"], it["_N"], it["_n"], f"{it['_N'] / it['_n']:.4f}",
                        it["_labels"], int(it["item"] in dbl)])
    m = Counter(it["record_matches"] for it in items)
    print(f"\n{len(items)} items, {len(dbl)} double-annotated; record match {dict(m)}; disease name found "
          f"verbatim in the text for {sum(it['disease_name_in_text'] == 'yes' for it in items)}")
    print("written:", *(a.out / f for f in ("audit_A1.csv", "audit_A2.csv", "audit_key.csv")))


def wilson(k, n, z=1.96):
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    return c - d, c + d


def kappa(x, y):
    n = len(x)
    if n == 0:
        return float("nan")
    po = sum(a == b for a, b in zip(x, y)) / n
    cx, cy = Counter(x), Counter(y)
    pe = sum(cx[c] * cy[c] for c in set(cx) | set(cy)) / (n * n)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def score(a):
    rd = lambda f: {r["item"]: r for r in csv.DictReader(open(a.dir / f, encoding="utf-8"))}
    a1, a2, key = rd("audit_A1.csv"), rd("audit_A2.csv"), rd("audit_key.csv")
    up = lambda r, c: (r.get(c) or "").strip().upper()[:1]
    tests = {
        "extraction correct (Y)": lambda r: up(r, "extraction") == "Y",
        "normalisation exact (E)": lambda r: up(r, "normalisation") == "E",
        "normalisation exact or broader (E/B)": lambda r: up(r, "normalisation") in "EB" and up(r, "normalisation"),
        "triple correct, strict (Y and E)": lambda r: up(r, "extraction") == "Y" and up(r, "normalisation") == "E",
        "triple correct, lenient (Y and E/B)": lambda r: up(r, "extraction") == "Y" and up(r, "normalisation") in ("E", "B"),
        "qualifier lost (Y), among correct extractions": None,
    }
    for rel in ("indicated", "contraindicated"):
        done = [r for r in a1.values() if r["relation"] == rel and up(r, "extraction")]
        print(f"\n== is {rel}: {len(done)} annotated items (annotator 1)")
        for name, t in tests.items():
            sub = done
            if t is None:
                sub = [r for r in done if up(r, "extraction") == "Y"]
                t = lambda r: up(r, "qualifier") == "Y"
            k = sum(bool(t(r)) for r in sub)
            lo, hi = wilson(k, len(sub))
            # stratum-weighted estimate (weights = stratum size / sampled)
            byh = defaultdict(list)
            for r in sub:
                byh[key[r["item"]]["stratum"]].append(bool(t(r)))
            Ns = {h: int(next(key[r["item"]]["N_stratum"] for r in sub if key[r["item"]]["stratum"] == h))
                  for h in byh}
            N = sum(Ns.values())
            pw = sum(Ns[h] / N * (sum(v) / len(v)) for h, v in byh.items()) if N else float("nan")
            var = sum((Ns[h] / N) ** 2 * (sum(v) / len(v)) * (1 - sum(v) / len(v)) / max(len(v) - 1, 1)
                      * (1 - len(v) / Ns[h]) for h, v in byh.items()) if N else float("nan")
            print(f"  {name:48} {k:4}/{len(sub):<4} = {k / max(len(sub), 1):.3f} "
                  f"[Wilson {lo:.3f}-{hi:.3f}] | weighted {pw:.3f} +/- {1.96 * math.sqrt(var):.3f}")
    both = [i for i in a2 if up(a2[i], "extraction") and up(a1.get(i, {}), "extraction")]
    print(f"\n== agreement on {len(both)} double-annotated items")
    for c in ("extraction", "normalisation", "qualifier"):
        x = [up(a1[i], c) for i in both if up(a1[i], c) and up(a2[i], c)]
        y = [up(a2[i], c) for i in both if up(a1[i], c) and up(a2[i], c)]
        agree = sum(p == q for p, q in zip(x, y))
        print(f"  {c:14} n={len(x):3}  observed agreement {agree / max(len(x), 1):.3f}  Cohen's kappa {kappa(x, y):.3f}")
    dis = [i for i in both if any(up(a1[i], c) != up(a2[i], c) for c in ("extraction", "normalisation"))]
    print(f"  items to adjudicate (extraction or normalisation differ): {', '.join(dis) or 'none'}")


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    s = sp.add_parser("sample")
    s.add_argument("--export", type=Path, required=True)
    s.add_argument("--records", type=Path)
    s.add_argument("--per-relation", type=int, default=150)
    s.add_argument("--min-per-stratum", type=int, default=8)
    s.add_argument("--double", type=int, default=100)
    s.add_argument("--seed", type=int, default=20261209)
    s.add_argument("--max-text", type=int, default=30000)
    s.add_argument("--out", type=Path, default=Path("audit"))
    c = sp.add_parser("score")
    c.add_argument("--dir", type=Path, default=Path("audit"))
    a = ap.parse_args()
    sample(a) if a.cmd == "sample" else score(a)


if __name__ == "__main__":
    main()