#!/usr/bin/env python3
# --- Run on the server (inside Docker, from ~/pharmalink-kg) ---
#   cd ~/pharmalink-kg && mkdir -p release_notes/audit && chmod a+w release_notes/audit
#   bash tools/run.sh audit_sample.py sample --export /home/mpato/MedJsonify/database/output \
#       --records /home/mpato/MedJsonify/jsonify/output/xml_files --per-relation 100 --double 50 \
#       --seed 20261210 --out release_notes/audit
#   (annotators return audit_A1_annotated.csv and audit_A2_annotated.csv, put in release_notes/audit)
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
  -> audit/audit_A1.csv (all items) and audit/audit_A2.csv (double-annotated subset): blank sheets, the input
     for the annotators; audit/audit_key.csv (strata and weights; do not give to annotators)

Then:
    1. Annotator 1 fills audit_A1.csv (all items), following AUDIT_GUIDE.md, and saves it as
       audit_A1_annotated.csv.
    2. Annotator 2 fills audit_A2.csv without seeing annotator 1's answers, and saves it as
       audit_A2_annotated.csv.
    3. Put both files in the audit folder, next to audit_key.csv, and run score.
    The blank sheets stay as they were sampled; sample refuses to overwrite a sheet that holds annotations.

adjudicate (blinded, by a third person who did not annotate):
  python3 audit_sample.py adjudicate --dir audit/
  -> audit/audit_adjudication.csv: the items where the annotators differ, in random order, with both answers
     as answer1/answer2 (randomly swapped per item); agreed fields are filled in, disputed final_* are blank.
     audit/audit_adjudication_sources.csv says who gave which answer: the adjudicator must not open it.
  The adjudicator fills final_extraction / final_normalisation / final_qualifier (and adjudication_notes)
  and saves the sheet as audit_adjudication_annotated.csv (audit_adjudication.csv stays blank).
  python3 audit_sample.py apply --dir audit/
  -> audit/audit_A1_adjudicated.csv (annotator 1's sheet with the decisions) and
     audit/audit_adjudication_summary.txt (how many disputes went to each annotator, for the paper)
  Then: score --a1 audit_A1_adjudicated.csv --report audit_scores_adjudicated.txt for the precision;
  agreement is taken from the score run on the independent sheets.

score (reads audit_A1_annotated.csv, audit_A2_annotated.csv, audit_key.csv):
  python3 audit_sample.py score --dir audit/
  the output is printed and written to audit/audit_scores.txt (--report FILE to change the name)
  other names: --a1 FILE --a2 FILE (relative to --dir). A comma- or semicolon-separated file saved by Excel
  (with or without BOM) is read as it is.

# 1. agreement, from the independent sheets (keep this report)
bash tools/run.sh audit_sample.py score --dir release_notes/audit --report audit_scores_independent.txt

# 2. blinded sheet for you
bash tools/run.sh audit_sample.py adjudicate --dir release_notes/audit

# 3. apply your decisions
bash tools/run.sh audit_sample.py apply --dir release_notes/audit

# 4. precision from the adjudicated sheet
bash tools/run.sh audit_sample.py score --dir release_notes/audit --a1 audit_A1_adjudicated.csv --report audit_scores_adjudicated.txt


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
    for f in ("audit_A1.csv", "audit_A2.csv"):           # never overwrite annotation work
        if (a.out / f).exists() and any(any((r.get(c) or "").strip() for c in ANN[:3])
                                        for r in read_sheet(a.out / f).values()):
            raise SystemExit(f"{a.out / f} already holds annotations: move it away (or use another --out) first")
    base = ["item", "relation", "drug", "drug_name", "disease", "disease_name", "dailymed", "set_id",
            "document_id", "version", "effective_time", "record_matches", "disease_name_in_text", "section_text"]
    for who, subset in (("A1", items), ("A2", [it for it in items if it["item"] in dbl])):
        with open(a.out / f"audit_{who}.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(base + ANN)
            for it in subset:
                w.writerow([it[c] for c in base] + [""] * len(ANN))
    with open(a.out / "audit_key.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["item", "stratum", "N_stratum", "n_stratum", "weight", "labels_for_pair", "double"])
        for it in items:
            w.writerow([it["item"], it["_stratum"], it["_N"], it["_n"], f"{it['_N'] / it['_n']:.4f}",
                        it["_labels"], int(it["item"] in dbl)])
    m = Counter(it["record_matches"] for it in items)
    print(f"\n{len(items)} items, {len(dbl)} double-annotated; record match {dict(m)}; disease name found "
          f"verbatim in the text for {sum(it['disease_name_in_text'] == 'yes' for it in items)}")
    print("written:", *(a.out / f for f in ("audit_A1.csv", "audit_A2.csv", "audit_key.csv")))


def read_sheet(path):
    """item -> row. Accepts the files as written by sample or as saved by Excel (BOM, ';' separator)."""
    text = Path(path).read_text(encoding="utf-8-sig")
    first = text.split("\n", 1)[0]
    delim = ";" if first.count(";") > first.count(",") else ","
    out = {}
    for r in csv.DictReader(io.StringIO(text, newline=""), delimiter=delim):
        r = {(k or "").strip(): (v or "") for k, v in r.items()}
        if r.get("item", "").strip():
            out[r["item"].strip()] = r
    return out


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


CATS = {"extraction": "YNU", "normalisation": "EBRW", "qualifier": "YN"}


def gwet_ac1(x, y, cats):
    """Gwet's AC1: agreement corrected for chance, stable when one answer dominates (where kappa is not)."""
    n = len(x)
    if n == 0:
        return float("nan")
    po = sum(a == b for a, b in zip(x, y)) / n
    pi = {c: (x.count(c) + y.count(c)) / (2 * n) for c in cats}
    pe = sum(v * (1 - v) for v in pi.values()) / (len(cats) - 1)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def score(a):
    for f in (a.a1, a.a2, "audit_key.csv"):
        if not (a.dir / f).exists():
            raise SystemExit(f"missing {a.dir / f}")
    a1, a2, key = read_sheet(a.dir / a.a1), read_sheet(a.dir / a.a2), read_sheet(a.dir / "audit_key.csv")
    for who, sheet in (("annotator 1", a1), ("annotator 2", a2)):
        bad = [f"{i} {c}={code(r, c)}" for i, r in sheet.items() for c in FIELDS if code(r, c) and code(r, c) not in CATS[c]]
        if bad:
            print(f"  WARNING {who}: codes not allowed in their column: {', '.join(bad)}")
    if a.double_only:
        a1 = {i: r for i, r in a1.items() if i in a2}
        print(f"precision on the {len(a1)} double-annotated items only (a random subset of the sample)")
    print(f"annotator 1: {a.dir / a.a1} ({len(a1)} items); annotator 2: {a.dir / a.a2} ({len(a2)} items)")
    unknown = sorted((set(a1) | set(a2)) - set(key))
    if unknown:
        raise SystemExit(f"items not in audit_key.csv (sheet from another sample?): {', '.join(unknown[:10])}")
    missing = sorted(i for i in a2 if i not in a1)
    if missing:
        print(f"  warning: {len(missing)} items of annotator 2 not in annotator 1's file: {', '.join(missing[:10])}")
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
        print(f"  {c:14} n={len(x):3}  observed agreement {agree / max(len(x), 1):.3f}  Cohen's kappa {kappa(x, y):.3f}"
              f"  Gwet's AC1 {gwet_ac1(x, y, CATS[c]):.3f}")
        cats = CATS[c] + "".join(sorted(set(x + y) - set(CATS[c])))
        print("      annotator 1 (rows) x annotator 2 (columns): " + "  ".join(f"{q:>3}" for q in cats))
        for p_ in cats:
            if p_ in x:
                print(f"      {p_:>44}: " + "  ".join(f"{sum(1 for u, v in zip(x, y) if u == p_ and v == q):3}"
                                                      for q in cats))
    # the same measures on the shared items, by each annotator (shows whether one is stricter)
    print(f"\n== the {len(both)} shared items, as answered by each annotator (unweighted)")
    for name, t in (("extraction correct (Y)", lambda r: up(r, "extraction") == "Y"),
                    ("normalisation exact (E)", lambda r: up(r, "normalisation") == "E"),
                    ("normalisation exact or broader (E/B)", lambda r: up(r, "normalisation") in ("E", "B"))):
        k1, k2 = sum(t(a1[i]) for i in both), sum(t(a2[i]) for i in both)
        print(f"  {name:40} annotator 1 {k1}/{len(both)}   annotator 2 {k2}/{len(both)}")
    dis = [i for i in both if any(up(a1[i], c) != up(a2[i], c) for c in ("extraction", "normalisation"))]
    print(f"  items to adjudicate (extraction or normalisation differ): {', '.join(dis) or 'none'}")


FIELDS = ("extraction", "normalisation", "qualifier")
TEXT = ["relation", "drug", "drug_name", "disease", "disease_name", "dailymed", "set_id", "section_text"]


def code(r, c):
    return (r.get(c) or "").strip().upper()[:1]


def differing(r1, r2):
    """Fields on which the two annotators differ. Extraction and normalisation as in score (a blank counts);
    qualifier only when both answered it (it is left blank when extraction is N)."""
    d = [c for c in ("extraction", "normalisation") if code(r1, c) != code(r2, c)]
    if code(r1, "qualifier") and code(r2, "qualifier") and code(r1, "qualifier") != code(r2, "qualifier"):
        d.append("qualifier")
    return d


def adjudicate(a):
    """Blinded sheet for a third person: disputed items, both answers in random order per item."""
    out, hidden = a.dir / "audit_adjudication.csv", a.dir / "audit_adjudication_sources.csv"
    if out.exists() and any(any((r.get(f"final_{c}") or "").strip() for c in FIELDS) for r in read_sheet(out).values()):
        raise SystemExit(f"{out} already holds decisions: move it away first")
    a1, a2 = read_sheet(a.dir / a.a1), read_sheet(a.dir / a.a2)
    rng = random.Random(a.seed)
    todo = [(i, differing(a1[i], a2[i])) for i in sorted(a2) if i in a1 and code(a2[i], "extraction")]
    todo = [(i, d) for i, d in todo if d]
    rng.shuffle(todo)
    cols = (["item", "differs"] + TEXT + [f"answer{k}_{c}" for k in (1, 2) for c in (*FIELDS, "notes")]
            + [f"final_{c}" for c in FIELDS] + ["adjudication_notes"])
    with open(out, "w", newline="", encoding="utf-8") as f, open(hidden, "w", newline="", encoding="utf-8") as g:
        w, h = csv.writer(f, lineterminator="\n"), csv.writer(g, lineterminator="\n")
        w.writerow(cols)
        h.writerow(["item", "answer1_is", "answer2_is"])
        for i, d in todo:
            pair = [("annotator 1", a1[i]), ("annotator 2", a2[i])]
            rng.shuffle(pair)
            row = {"item": i, "differs": " ".join(d), **{c: a1[i].get(c, "") for c in TEXT}}
            for k, (_, r) in enumerate(pair, 1):
                for c in (*FIELDS, "notes"):
                    row[f"answer{k}_{c}"] = code(r, c) if c != "notes" else r.get("notes", "")
            for c in FIELDS:                              # agreed fields are filled in; disputed ones left blank
                row[f"final_{c}"] = "" if c in d else code(a1[i], c)
            row["adjudication_notes"] = ""
            w.writerow([row[c] for c in cols])
            h.writerow([i, pair[0][0], pair[1][0]])
    n = Counter(c for _, d in todo for c in d)
    print(f"{len(todo)} items to adjudicate ({n['extraction']} extraction, {n['normalisation']} normalisation, "
          f"{n['qualifier']} qualifier)")
    print(f"written: {out}  (give this to the adjudicator)")
    print(f"         {hidden}  (who gave which answer: the adjudicator must NOT open it)")


def apply_decisions(a):
    """Write the adjudicator's decisions into a copy of annotator 1's sheet and count whose answer was kept."""
    if not (a.dir / a.adjudication).exists():
        raise SystemExit(f"missing {a.dir / a.adjudication} (the adjudicator's filled copy of audit_adjudication.csv)")
    adj = read_sheet(a.dir / a.adjudication)
    src = read_sheet(a.dir / "audit_adjudication_sources.csv")
    if set(adj) != set(src):
        raise SystemExit(f"{a.adjudication} and audit_adjudication_sources.csv list different items "
                         "(rows deleted or added, or a sheet from another adjudicate run?)")
    a1 = read_sheet(a.dir / a.a1)
    a2 = read_sheet(a.dir / a.a2)
    bad = [f"{i} final_{c}={code(r, f'final_{c}')}" for i, r in adj.items() for c in FIELDS
           if code(r, f"final_{c}") and code(r, f"final_{c}") not in CATS[c]]
    if bad:
        raise SystemExit("codes not allowed (extraction Y/N/U, normalisation E/B/R/W, qualifier Y/N): "
                         + ", ".join(bad))
    missing = [i for i, r in adj.items() for c in r["differs"].split() if not code(r, f"final_{c}")]
    if missing:
        raise SystemExit(f"no decision yet for: {', '.join(sorted(set(missing)))}")
    tally = {c: Counter() for c in FIELDS}
    for i, r in adj.items():
        for c in r["differs"].split():
            fin = code(r, f"final_{c}")
            tally[c]["annotator 1" if fin == code(a1[i], c) else "annotator 2" if fin == code(a2[i], c)
                     else "neither"] += 1
    # rewrite annotator 1's file with the final codes (same columns, same order)
    text = (a.dir / a.a1).read_text(encoding="utf-8-sig")
    first = text.split("\n", 1)[0]
    delim = ";" if first.count(";") > first.count(",") else ","
    rd = list(csv.DictReader(io.StringIO(text, newline=""), delimiter=delim))
    changed = 0
    for row in rd:
        i = (row.get("item") or "").strip()
        if i in adj:
            for c in FIELDS:
                fin = code(adj[i], f"final_{c}")
                if fin and fin != code(row, c):
                    row[c] = fin
                    changed += 1
            note = (adj[i].get("adjudication_notes") or "").strip()
            if note:
                row["notes"] = ((row.get("notes") or "").strip() + " | adj: " + note).strip(" |")
    out = a.dir / a.out_name
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rd[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows(rd)
    lines = [f"adjudication of {len(adj)} items ({a.dir / a.adjudication}); codes changed in annotator 1's sheet: {changed}"]
    for c in FIELDS:
        t = tally[c]
        if sum(t.values()):
            lines.append(f"  {c:14} {sum(t.values()):3} disputed: kept annotator 1 {t['annotator 1']}, "
                         f"annotator 2 {t['annotator 2']}, neither {t['neither']}")
    lines.append(f"written: {out}")
    (a.dir / "audit_adjudication_summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"         {a.dir / 'audit_adjudication_summary.txt'}")
    print(f"next: score --dir {a.dir} --a1 {a.out_name} --report audit_scores_adjudicated.txt")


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
    for name in ("adjudicate", "apply"):
        j = sp.add_parser(name)
        j.add_argument("--dir", type=Path, default=Path("audit"))
        j.add_argument("--a1", default="audit_A1_annotated.csv")
        j.add_argument("--a2", default="audit_A2_annotated.csv")
        if name == "adjudicate":
            j.add_argument("--seed", type=int, default=20261217)
        else:
            j.add_argument("--out-name", default="audit_A1_adjudicated.csv")
            j.add_argument("--adjudication", default="audit_adjudication_annotated.csv",
                           help="the adjudicator's filled sheet, in --dir")
    c = sp.add_parser("score")
    c.add_argument("--dir", type=Path, default=Path("audit"))
    c.add_argument("--a1", default="audit_A1_annotated.csv", help="annotator 1's file, in --dir")
    c.add_argument("--double-only", action="store_true",
                   help="precision on the double-annotated items only (use with the adjudicated sheet)")
    c.add_argument("--a2", default="audit_A2_annotated.csv", help="annotator 2's file, in --dir")
    c.add_argument("--report", default="audit_scores.txt",
                   help="the output is also written to this file, in --dir (default audit_scores.txt)")
    a = ap.parse_args()
    if a.cmd == "sample":
        sample(a)
        return
    if a.cmd == "adjudicate":
        adjudicate(a)
        return
    if a.cmd == "apply":
        apply_decisions(a)
        return
    import contextlib, datetime, sys

    class Tee:                                            # print to the screen and to the report file
        def __init__(self, *s): self.s = s
        def write(self, x): [f.write(x) for f in self.s]
        def flush(self): [f.flush() for f in self.s]

    out = a.dir / a.report
    buf = io.StringIO()
    with contextlib.redirect_stdout(Tee(sys.stdout, buf)):
        print(f"audit scores, {datetime.datetime.now():%Y-%m-%d %H:%M}, folder {a.dir}")
        score(a)
    out.write_text(buf.getvalue(), encoding="utf-8")
    print(f"\nwritten: {out}")


if __name__ == "__main__":
    main()