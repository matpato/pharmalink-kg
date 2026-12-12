#!/usr/bin/env python3
# --- Run on the server (inside Docker, from ~/pharmalink-kg) ---
#   bash tools/run.sh medic_overlap_v3.py --ours standalone/input/dataset \
#       --medic standalone/input/benchmark/medic --out release_notes/medic_overlap_v3 \
#       --mondo-owl standalone/ontologies/mondo_v2026-06-02.owl
# (tools/run.sh runs the script in the pharmalink-kg image as your user; see tools/README.md)
# --- end ---
"""PharmaLinkDB v3 vs MeDIC: triple-level overlap (descriptor, Technical Validation). Reads CSV files only.

Same measures as the version 2 study (medic_overlap.py, 13 Oct 2026):
  - exact-ID overlap per relation;
  - comparable subset: our pairs whose drug AND disease occur in MeDIC (any relation) -> share also in MeDIC
    under the same relation (v2: 77.2% / 61.1%), and the same the other way round;
  - cross-relation conflicts: indicated here and contraindicated in MeDIC, and the reverse (v2: 14 + 13 = 27);
  - our DrugBank drugs absent from MeDIC, with their pairs (v2: 107 drugs, 552 / 248 pairs).
Optional --mondo-owl: MeDIC MONDO diseases are also mapped to DO through MONDO's DOID cross-references
(only when a MONDO class has exactly one), and every measure is repeated ("mapped"); exact IDs stay the main figure.

Usage (inside the pharmalink-kg image, from ~/pharmalink-kg):
  python3 tools/medic_overlap_v3.py --ours standalone/input/dataset \
      --medic standalone/input/benchmark/medic --out release_notes/medic_overlap_v3 \
      [--mondo-owl standalone/ontologies/<mondo>.owl]
"""
import argparse
import collections
import csv
import re
import xml.etree.ElementTree as ET
from pathlib import Path


def key(x):
    s = str(x).strip()
    s = re.sub(r"^drugbank[:_]", "", s, flags=re.I)
    m = re.match(r"^([A-Za-z.]+)[:_](\w+)$", s)
    return f"{m.group(1).upper()}:{m.group(2)}" if m else s.upper()


def pairs(path):
    rows = [r for r in csv.reader(open(path, encoding="utf-8-sig")) if r and any(c.strip() for c in r)]
    if rows and not any(ch.isdigit() for ch in rows[0][0] + rows[0][-1]):
        rows = rows[1:]                                    # header
    out = set()
    for r in rows:
        d, x = (r[0], r[2]) if len(r) == 3 else (r[0], r[1])
        if key(x) == "DOID:4":
            continue
        out.add((key(d), key(x)))
    return out


def mondo_to_doid(path):
    """MONDO class -> DOID, when the class has exactly one DOID cross-reference."""
    OWL = "{http://www.w3.org/2002/07/owl#}"
    RDF = "{http://www.w3.org/1999/02/22-rdf-syntax-ns#}"
    XREF = "{http://www.geneontology.org/formats/oboInOwl#}hasDbXref"
    m = {}
    for _, el in ET.iterparse(path, events=("end",)):
        if el.tag == OWL + "Class":
            iri = el.get(RDF + "about") or ""
            mm = re.search(r"MONDO_(\d+)$", iri)
            if mm:
                d = {key(x.text) for x in el.findall(XREF) if x.text and x.text.upper().startswith("DOID:")}
                if len(d) == 1:
                    m[f"MONDO:{mm.group(1)}"] = d.pop()
            el.clear()
    return m


def measure(ours, medic, label, out):
    lines = [f"== {label}"]
    o_drugs = {d for r in ours.values() for d, _ in r}
    o_dis = {x for r in ours.values() for _, x in r}
    m_drugs = {d for r in medic.values() for d, _ in r}
    m_dis = {x for r in medic.values() for _, x in r}
    lines.append(f"entities: drugs ours {len(o_drugs)}, MeDIC {len(m_drugs)}, shared {len(o_drugs & m_drugs)}; "
                 f"diseases ours {len(o_dis)}, MeDIC {len(m_dis)}, shared {len(o_dis & m_dis)}")
    summary = {}
    for rel in ("indicated", "contraindicated"):
        o, m = ours[rel], medic[rel]
        both = o & m
        comp_o = {(d, x) for d, x in o if d in m_drugs and x in m_dis}
        comp_m = {(d, x) for d, x in m if d in o_drugs and x in o_dis}
        a = len(comp_o & m) / max(len(comp_o), 1)
        b = len(comp_m & o) / max(len(comp_m), 1)
        summary[rel] = a
        lines += [f"{rel}: ours {len(o)}, MeDIC {len(m)}; exact shared {len(both)} "
                  f"({100 * len(both) / max(len(o), 1):.1f}% of ours)",
                  f"  comparable subset (drug and disease in both): ours {len(comp_o)} pairs, "
                  f"{100 * a:.1f}% also in MeDIC | MeDIC {len(comp_m)} pairs, {100 * b:.1f}% also in ours"]
        for name, s in (("shared", both), ("only_ours_comparable", comp_o - m), ("only_medic_comparable", comp_m - o)):
            with open(out / f"{label}_{rel}_{name}.csv", "w", newline="") as f:
                w = csv.writer(f, lineterminator="\n"); w.writerow(["drug", "disease"]); w.writerows(sorted(s))
    c1 = ours["indicated"] & medic["contraindicated"]
    c2 = ours["contraindicated"] & medic["indicated"]
    lines.append(f"conflicts: indicated here and contraindicated in MeDIC {len(c1)}; "
                 f"contraindicated here and indicated in MeDIC {len(c2)}; total {len(c1) + len(c2)}")
    with open(out / f"{label}_conflicts.csv", "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(["ours", "medic", "drug", "disease"])
        w.writerows([("indicated", "contraindicated", d, x) for d, x in sorted(c1)] +
                    [("contraindicated", "indicated", d, x) for d, x in sorted(c2)])
    db = {d for d in o_drugs if d.startswith("DB")}
    absent = sorted(db - m_drugs)
    ni = sum(1 for d, _ in ours["indicated"] if d in set(absent))
    nc = sum(1 for d, _ in ours["contraindicated"] if d in set(absent))
    lines.append(f"our DrugBank drugs absent from MeDIC: {len(absent)} of {len(db)}, carrying {ni} indications "
                 f"({100 * ni / max(len(ours['indicated']), 1):.1f}%) and {nc} contraindications "
                 f"({100 * nc / max(len(ours['contraindicated']), 1):.1f}%)")
    with open(out / f"{label}_drugbank_drugs_absent_from_medic.csv", "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(["drug"]); w.writerows([[d] for d in absent])
    pre = lambda s: collections.Counter(re.match(r"[A-Z.]+", x).group() if re.match(r"[A-Z.]+", x) else "?" for x in s)
    lines.append(f"MeDIC disease vocabularies: {dict(pre(m_dis))}; ours: {dict(pre(o_dis))}")
    return lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ours", required=True)
    ap.add_argument("--medic", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--mondo-owl")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    ours = {r: pairs(Path(a.ours) / f"{r}.csv") for r in ("indicated", "contraindicated")}
    medic = {r: pairs(Path(a.medic) / f"medic_{r}.csv") for r in ("indicated", "contraindicated")}
    lines = measure(ours, medic, "exact", out)
    if a.mondo_owl:
        mp = mondo_to_doid(a.mondo_owl)
        mapped = {r: {(d, mp.get(x, x)) for d, x in p} for r, p in medic.items()}
        n = sum(1 for p in medic.values() for _, x in p if x in mp)
        lines += ["", f"MONDO classes with exactly one DOID xref: {len(mp)}; MeDIC pairs remapped: {n}"]
        lines += measure(ours, mapped, "mondo_mapped", out)
    (out / "overlap_summary.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()


"""
sudo docker run --rm --entrypoint python3 -v /home/mpato:/home/mpato -w $PWD pharmalink-kg:latest \
>   tools/medic_overlap_v3.py --ours standalone/input/dataset \
>   --medic standalone/input/benchmark/medic --out release_notes/medic_overlap_v3 \
>   --mondo-owl standalone/ontologies/mondo_v2026-06-02.owl

Output:

entities: drugs ours 997, MeDIC 1838, shared 735; diseases ours 1146, MeDIC 1989, shared 512
indicated: ours 3955, MeDIC 6777; exact shared 1042 (26.3% of ours)
  comparable subset (drug and disease in both): ours 1545 pairs, 67.4% also in MeDIC | MeDIC 1654 pairs, 63.0% also in ours
contraindicated: ours 3161, MeDIC 2797; exact shared 362 (11.5% of ours)
  comparable subset (drug and disease in both): ours 812 pairs, 44.6% also in MeDIC | MeDIC 578 pairs, 62.6% also in ours
conflicts: indicated here and contraindicated in MeDIC 10; contraindicated here and indicated in MeDIC 38; total 48
our DrugBank drugs absent from MeDIC: 258 of 993, carrying 630 indications (15.9%) and 705 contraindications (22.3%)
MeDIC disease vocabularies: {'MONDO': 749, 'ORPHANET': 147, 'DOID': 834, 'HP': 259}; ours: {'DOID': 793, 'HP': 320, 'ORPHANET': 33}

MONDO classes with exactly one DOID xref: 11743; MeDIC pairs remapped: 2733
== mondo_mapped
entities: drugs ours 997, MeDIC 1838, shared 735; diseases ours 1146, MeDIC 1989, shared 752
indicated: ours 3955, MeDIC 6777; exact shared 1628 (41.2% of ours)
  comparable subset (drug and disease in both): ours 2660 pairs, 61.2% also in MeDIC | MeDIC 2574 pairs, 63.2% also in ours
contraindicated: ours 3161, MeDIC 2797; exact shared 575 (18.2% of ours)
  comparable subset (drug and disease in both): ours 1955 pairs, 29.4% also in MeDIC | MeDIC 1008 pairs, 57.0% also in ours
conflicts: indicated here and contraindicated in MeDIC 11; contraindicated here and indicated in MeDIC 72; total 83
our DrugBank drugs absent from MeDIC: 258 of 993, carrying 630 indications (15.9%) and 705 contraindications (22.3%)
MeDIC disease vocabularies: {'MONDO': 341, 'ORPHANET': 147, 'DOID': 1242, 'HP': 259}; ours: {'DOID': 793, 'HP': 320, 'ORPHANET': 33}


38 pairs are contraindicated here but indicated in MeDIC:
When a label states both relations, MeDIC keeps the indication (it has 70 pairs in both relations), while we keep only the contraindication. So these pairs show the veto at work, not disagreement between the two extractions, and this is the "correct but restricted"
"""