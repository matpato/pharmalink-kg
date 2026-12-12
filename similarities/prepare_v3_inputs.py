#!/usr/bin/env python3
"""Step 1 of the version 3 build: canonical identifiers and rule-based filtering.

Reads the clinical relation files produced by MedJsonify (indicated,
contraindicated), and writes new files to --out-dir (never in place):

  indicated.csv, contraindicated.csv   drug_id, disease_id, drug_label, disease_label
  excluded_terms.tsv                   every excluded disease term, rule, n triples
  qc_report.txt                        counts, removals, hubs, unnamed drugs, self-checks
  ontologies.json                      files, SHA-256 and versions of DO/ORDO used

What it does
  1. Converts every identifier to a colon CURIE (pharmalink_ids.to_curie).
  2. Removes triples whose disease is generic (an ontology root or a direct
     child of a root) or, for Orphanet, not a clinical entity (e.g. a gene).
     Terms not found in the given ontology release are reported; they are
     kept unless --drop-not-found is given.
  3. Optionally fills in missing drug names for PubChem drugs (--fetch-pubchem-names).
  4. Writes UTF-8 files with Unix line endings and a header row.

Usage
  python3 prepare_v3_inputs.py \
      --indicated input/indicated_labeled.csv \
      --contraindicated input/contraindicated_labeled.csv \
      --do-file ontologies/doid-<release>.obo \
      --ordo-file ontologies/ORDO_en_<version>.owl \
      --out-dir input_v3/ [--fetch-pubchem-names] [--drop-not-found]
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pharmalink_ids import DiseaseRules, parse_drug, prefix, to_curie  # noqa: E402

# Terms found wrongly linked in version 2; used only as a self-check that the
# rules remove them (they are not an exclusion list).
V2_KNOWN_BAD = {
    "DOID:225", "Orphanet:557493",
    *(f"Orphanet:{n}" for n in (117771, 118053, 118138, 119199, 119576, 121311, 121386,
                                121984, 122574, 123034, 123038, 123529, 124033, 124131,
                                132285, 168345, 173230, 201089)),
}


def read_relation(path: Path) -> list[list[str]]:
    text = path.read_bytes().decode("utf-8-sig").replace("\r\n", "\n").replace("\r", "\n")
    rows = [r for r in csv.reader(text.splitlines()) if r and any(c.strip() for c in r)]
    first = [c.strip() for c in rows[0][:2]]
    if not any(re.search(r"\d", c) for c in first):  # header row
        rows = rows[1:]
    out = []
    for r in rows:
        r = [c.strip() for c in r]
        drug, dis = r[0], r[1]
        dl = r[2] if len(r) > 2 else ""
        sl = r[3] if len(r) > 3 else ""
        out.append([drug, dis, dl, sl])
    return out


def fetch_pubchem_titles(cids: list[str]) -> dict[str, str]:
    import requests
    names = {}
    for i in range(0, len(cids), 100):
        chunk = cids[i:i + 100]
        url = ("https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/cid/"
               f"{','.join(chunk)}/property/Title/JSON")
        try:
            r = requests.get(url, timeout=30)
            if r.ok:
                for p in r.json().get("PropertyTable", {}).get("Properties", []):
                    if p.get("Title"):
                        names[str(p["CID"])] = p["Title"].lower()
        except Exception as e:  # report, do not stop
            print(f"PubChem request failed for {len(chunk)} CIDs: {e}")
        time.sleep(0.3)
    return names


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--indicated", required=True, type=Path)
    ap.add_argument("--contraindicated", required=True, type=Path)
    ap.add_argument("--do-file", required=True)
    ap.add_argument("--ordo-file", required=True)
    ap.add_argument("--ordo-root", default=None,
                    help="ORDO 'clinical entity' class, if it cannot be found by name")
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--drop-not-found", action="store_true")
    ap.add_argument("--fetch-pubchem-names", action="store_true")
    a = ap.parse_args()

    if a.out_dir.resolve() in (a.indicated.parent.resolve(), a.contraindicated.parent.resolve()):
        sys.exit("--out-dir must differ from the input folder")
    a.out_dir.mkdir(parents=True, exist_ok=True)

    rules = DiseaseRules(do_file=a.do_file, ordo_file=a.ordo_file, ordo_root=a.ordo_root)
    rels = {"indicated": read_relation(a.indicated),
            "contraindicated": read_relation(a.contraindicated)}

    report: list[str] = []
    removed_terms: dict[str, list] = {}   # curie -> [rule, label, n_ind, n_ci]
    kept: dict[str, list[list[str]]] = {}
    drug_label: dict[str, str] = {}
    dis_label: dict[str, str] = {}

    for rel, rows in rels.items():
        out, seen = [], set()
        for drug, dis, dl, sl in rows:
            d, s = to_curie(drug), to_curie(dis)
            st = rules.status(s)
            drop = st in ("generic", "not_disease") or (st == "not_found" and a.drop_not_found)
            if st not in ("ok", "no_ontology"):
                e = removed_terms.setdefault(s, [st, sl or rules.name(s), 0, 0, drop])
                e[2 if rel == "indicated" else 3] += 1
            if drop or (d, s) in seen:
                continue
            seen.add((d, s))
            if dl and dl != drug:
                drug_label.setdefault(d, dl)
            dis_label.setdefault(s, sl or rules.name(s))
            out.append([d, s])
        kept[rel] = out

    # names
    all_drugs = sorted({r[0] for rows in kept.values() for r in rows})
    if a.fetch_pubchem_names:
        cids = [parse_drug(d)[1] for d in all_drugs
                if parse_drug(d)[0] == "pubchem" and d not in drug_label]
        for cid, name in fetch_pubchem_titles(cids).items():
            drug_label[f"pubchem.compound:{cid}"] = name
    unnamed = [d for d in all_drugs if d not in drug_label]

    # write relation files
    for rel, rows in kept.items():
        with (a.out_dir / f"{rel}.csv").open("w", encoding="utf-8", newline="") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(["drug_id", "disease_id", "drug_label", "disease_label"])
            for d, s in rows:
                w.writerow([d, s, drug_label.get(d, ""), dis_label.get(s, "")])

    with (a.out_dir / "excluded_terms.tsv").open("w", encoding="utf-8", newline="") as f:
        f.write("term\trule\tlabel\tn_indicated\tn_contraindicated\tremoved\n")
        for t, (st, lab, ni, nc, drop) in sorted(removed_terms.items(), key=lambda x: (x[1][0], x[0])):
            f.write(f"{t}\t{st}\t{lab}\t{ni}\t{nc}\t{'yes' if drop else 'no'}\n")
    (a.out_dir / "ontologies.json").write_text(json.dumps(rules.meta, indent=2), encoding="utf-8")

    # report
    ind, con = kept["indicated"], kept["contraindicated"]
    drugs = {r[0] for r in ind + con}
    dis = {r[1] for r in ind + con}
    report.append(f"ORDO 'clinical entity' class: {rules.ordo_root_key}")
    for k, m in rules.meta.items():
        report.append(f"{k}: {m['file']}  version={m['data_version']}  sha256={m['sha256'][:16]}...")
    report.append("")
    for rel in rels:
        report.append(f"{rel:<16} input rows {len(rels[rel]):>6}   kept {len(kept[rel]):>6}")
    report.append(f"drugs {len(drugs)}: " + ", ".join(f"{p} {n}" for p, n in sorted(Counter(prefix(x) for x in drugs).items())))
    report.append(f"diseases {len(dis)}: " + ", ".join(f"{p} {n}" for p, n in sorted(Counter(prefix(x) for x in dis).items())))
    both = {(r[0], r[1]) for r in ind} & {(r[0], r[1]) for r in con}
    report.append(f"pairs both indicated and contraindicated: {len(both)}")
    report.append("")
    report.append("Removed or flagged disease terms (rule, term, label, n_ind, n_ci, removed):")
    by_rule = defaultdict(list)
    for t, v in removed_terms.items():
        by_rule[v[0]].append((t, *v[1:]))
    for st in ("generic", "not_disease", "not_found"):
        items = sorted(by_rule.get(st, []), key=lambda x: -(x[2] + x[3]))
        report.append(f"  {st}: {len(items)} terms, {sum(i[2] + i[3] for i in items)} triples")
        for t, lab, ni, nc, drop in items:
            report.append(f"    {t:<20} {lab[:45]:<45} {ni:>4} {nc:>4} {'removed' if drop else 'kept'}")
    report.append("")
    report.append("Top 20 diseases by number of triples:")
    deg = Counter(r[1] for r in ind + con)
    for t, n in deg.most_common(20):
        report.append(f"  {n:>5}  {t:<20} {dis_label.get(t, '')}")
    report.append("")
    report.append(f"Drugs without a name: {len(unnamed)}" + (f" (e.g. {', '.join(unnamed[:5])})" if unnamed else ""))
    left = sorted(V2_KNOWN_BAD & dis)
    report.append("")
    report.append("Self-check, terms wrongly linked in version 2 that must be gone: "
                  + ("OK, none left" if not left else "STILL PRESENT: " + ", ".join(left)))
    missing_scaffold = sorted({"Orphanet:377788", "Orphanet:557493", "DOID:225"}
                              - {c for c, _ in rules.generic_curies()})
    if missing_scaffold:
        report.append("WARNING: not covered by the 'root and direct children' rule: "
                      + ", ".join(missing_scaffold) + " (check the ORDO/DO hierarchy)")

    text = "\n".join(report) + "\n"
    (a.out_dir / "qc_report.txt").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
