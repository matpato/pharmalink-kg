#!/usr/bin/env python3
"""Check a PharmaLinkDB release folder and print the facts that the changelog and the descriptor state.

Every '* ...' line of the CHANGES section should be backed by a check here, so that nobody has to rerun one-off
commands to know whether a statement is true. Each check prints PASS/FAIL and the numbers behind it; the report is
also written to <release>/verify_report.txt. Exit code 1 if any check fails. Reads files only (standard library).

Checks:
  file names    each content in one file only, under its release name (descriptor, Table "Files of version 3");
                FAIL if the working name is present too (duplicate) or instead (not renamed)
  veto          no pair in both clinical relations; vetoed_pairs.csv: none in is indicated, all in is contraindicated
  provenance    every clinical pair has >= 1 source label; distinct provenance pairs = clinical pairs; columns
  tables        drugs.csv / diseases.csv: columns, same codes as the clinical files, no empty name
  drug sim      Tanimoto >= threshold, both directions, IDs in the clinical files, meta: version, structure rule
  disease sim   score >= threshold, both directions, same ontology only, IDs in the clinical files, roots excluded
  identifiers   one form per prefix (DB00182, CHEBI:2679, DOID:9352, HP:0000752, Orphanet_537)
  line endings  no CR in any CSV
  splits        splits/seed_*/k*/fold_*_{train,test}.csv present, header head,relation,tail
  checksums     every file in SHA256SUMS matches

Usage (inside the image, from ~/pharmalink-kg):
  python3 tools/verify_release.py release_v3 [--threshold 0.7]
"""
import argparse
import csv
import hashlib
import json
import re
import sys
from pathlib import Path

FORMS = {"DB": r"DB\d{5}", "CHEBI": r"CHEBI:\d+", "DOID": r"DOID:\d+", "HP": r"HP:\d{7}", "Orphanet": r"Orphanet_\d+"}
ROOTS = {"DOID": "DOID:4", "HP": "HP:0000001"}
NAMES = {  # release name first, MedJsonify/PharmaLink working name second
    "ind": ["triples_indicated.csv", "indicated.csv"],
    "ci": ["triples_contraindicated.csv", "contraindicated.csv"],
    "prov_ind": ["provenance_indicated.csv", "indicated_provenance.csv"],
    "prov_ci": ["provenance_contraindicated.csv", "contraindicated_provenance.csv"],
    "drug_sim": ["triples_drug_similarity.csv", "drug_similar.csv"],
    "dis_sim": ["triples_disease_similarity.csv", "disease_similar.csv"],
    "drug_meta": ["drug_similar.meta.json"], "dis_meta": ["disease_similar.meta.json"],
    "drugs": ["drugs.csv"], "diseases": ["diseases.csv"], "vetoed": ["vetoed_pairs.csv"],
}
out, failed = [], []


def say(line=""):
    out.append(line); print(line)


def check(name, ok, detail):
    say(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")
    if not ok:
        failed.append(name)


def find(d, key):
    for n in NAMES[key]:
        if (d / n).exists():
            return d / n
    return None


def check_names(d):
    """Each content once, under its release name. Without this, find() silently reads the release name and the
    working-name copy is ignored here but still listed (and checksummed) by make_manifest.py."""
    dup, unrenamed = [], []
    for k, names in NAMES.items():
        hits = [n for n in names if (d / n).exists()]
        if len(hits) > 1:
            dup.append(" + ".join(hits))
        elif hits and hits[0] != names[0]:
            unrenamed.append(f"{hits[0]} -> {names[0]}")
    check("file names: one file per content", not dup, f"duplicates {len(dup)} {dup or ''}".rstrip())
    check("file names: release names", not unrenamed, f"to rename {len(unrenamed)} {unrenamed or ''}".rstrip())


def table(p):
    r = [x for x in csv.reader(open(p, encoding="utf-8")) if x]
    if r and not any(ch.isdigit() for ch in r[0][0] + (r[0][1] if len(r[0]) > 1 else "")):
        return r[0], r[1:]
    return None, r


def prefix(x):
    m = re.match(r"[A-Za-z]+", x)
    return m.group() if m else "?"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("release"); ap.add_argument("--threshold", type=float, default=0.7)
    a = ap.parse_args(); d = Path(a.release); t = a.threshold
    say(f"release folder: {d.resolve()}")
    f = {k: find(d, k) for k in NAMES}
    say("files: " + ", ".join(f"{k}={v.name if v else 'MISSING'}" for k, v in f.items())); say()
    check_names(d)

    _, ind = table(f["ind"]); _, ci = table(f["ci"])
    ind = {(r[0], r[1]) for r in ind}; ci = {(r[0], r[1]) for r in ci}
    drugs = {x for x, _ in ind | ci}; dis = {x for _, x in ind | ci}
    say(f"clinical: {len(ind)} indicated, {len(ci)} contraindicated pairs; {len(drugs)} drugs, {len(dis)} diseases")

    # veto
    check("veto: pairs in both relations", not (ind & ci), f"{len(ind & ci)}")
    if f["vetoed"]:
        h, v = table(f["vetoed"]); v = {(r[0], r[2]) for r in v}
        check("veto: vetoed_pairs.csv", not (v & ind) and v <= ci,
              f"{len(v)} pairs; in is indicated {len(v & ind)}; in is contraindicated {len(v & ci)}")
    else:
        check("veto: vetoed_pairs.csv", False, "file missing")

    # provenance
    for key, pairs, rel in (("prov_ind", ind, "indicated"), ("prov_ci", ci, "contraindicated")):
        if not f[key]:
            check(f"provenance {rel}", False, "file missing"); continue
        h, rows = table(f[key]); p = {(r[0], r[1]) for r in rows}
        need = ["drug_code", "disease_code", "set_id", "document_id", "version", "effective_time", "source_update"]
        check(f"provenance {rel}", p == pairs and h == need,
              f"{len(rows)} rows; pairs without a label {len(pairs - p)}; extra pairs {len(p - pairs)}; "
              f"columns {'as expected' if h == need else h}")

    # tables
    for key, codes, cols in (("drugs", drugs, ["code", "name", "label_name", "approval_year", "approved_before_1982", "routes"]),
                             ("diseases", dis, ["code", "name", "matched_text"])):
        if not f[key]:
            check(key, False, "file missing"); continue
        h, rows = table(f[key]); c = {r[0] for r in rows}
        empty = sum(1 for r in rows if len(r) < 2 or not r[1].strip())
        check(f"{key}.csv", h == cols and c == codes and empty == 0,
              f"{len(rows)} rows; columns {'as expected' if h == cols else h}; codes missing {len(codes - c)}, "
              f"extra {len(c - codes)}; empty names {empty}")

    # similarities
    for key, meta_key, ents, label in (("drug_sim", "drug_meta", drugs, "drug similarity"),
                                       ("dis_sim", "dis_meta", dis, "disease similarity")):
        if not f[key]:
            check(label, False, "file missing"); continue
        h, rows = table(f[key]); pairs = {(r[0], r[1]) for r in rows}
        sc = [float(r[4]) for r in rows if len(r) > 4]
        e = {x for p in pairs for x in p}
        cross = sum(prefix(x) != prefix(y) for x, y in pairs)
        ok = (not sc or min(sc) >= t) and all((y, x) in pairs for x, y in pairs) and e <= ents \
            and not any(x == y for x, y in pairs) and (key == "drug_sim" or cross == 0)
        check(label, ok, f"{len(rows)} rows = {len(pairs) // 2} pairs; min score {min(sc) if sc else 'n/a'} "
              f"(threshold {t}); without reverse {sum((y, x) not in pairs for x, y in pairs)}; "
              f"IDs not in clinical {len(e - ents)}; self {sum(x == y for x, y in pairs)}; cross-prefix {cross}")
        if f[meta_key]:
            m = json.load(open(f[meta_key]))
            if key == "drug_sim":
                rule = m.get("structure_rule", {})
                check("drug similarity meta", rule.get("min_heavy_atoms") == 6 and rule.get("requires_carbon") is True,
                      f"version {m.get('version')}; structure rule {rule}; excluded "
                      f"{ {k: len(v) for k, v in (m.get('drugs_excluded_structure') or {}).items()} }")
            else:
                ex = {k: v for k, v in m.items() if k.startswith("excluded_ancestors")}
                recorded = {o: f"excluded_ancestors_{o}" in ex for o in ROOTS}
                miss = [r for o, r in ROOTS.items() if recorded[o] and r not in ex[f"excluded_ancestors_{o}"]]
                check("disease similarity meta: roots excluded", not miss and any(recorded.values()),
                      f"lists {sorted(ex)}; missing roots {miss or 'none'}; "
                      f"not recorded in the meta (cannot be checked here): "
                      f"{[o for o, v in recorded.items() if not v] or 'none'}")
        else:
            check(f"{label} meta", False, "file missing")

    # identifiers
    allids = drugs | dis
    bad = sorted(x for x in allids if prefix(x) not in FORMS or not re.fullmatch(FORMS[prefix(x)], x))
    check("identifiers: one form per prefix", not bad,
          f"{ {p: sum(prefix(x) == p for x in allids) for p in FORMS} }; other forms {len(bad)} {bad[:5]}")

    # line endings
    crlf = [p.name for p in sorted(d.rglob("*.csv")) if b"\r" in p.read_bytes()]
    check("line endings LF", not crlf, f"{len(list(d.rglob('*.csv')))} CSV files; with CR {len(crlf)} {crlf[:5]}")

    # splits
    folds = sorted((d / "splits").glob("seed_*/k*/fold_*_*.csv")) if (d / "splits").exists() else []
    bad_h = [str(p.relative_to(d)) for p in folds if open(p, encoding="utf-8").readline().strip() != "head,relation,tail"]
    seeds = sorted({p.parts[-3] for p in folds}); ks = sorted({p.parts[-2] for p in folds})
    check("splits", bool(folds) and not bad_h, f"{len(folds)} files; seeds {seeds}; {ks}; wrong header {len(bad_h)}")

    # checksums
    s = d / "SHA256SUMS"
    if s.exists():
        wrong, n = [], 0
        for line in open(s):
            if not line.strip():
                continue
            h, name = line.split(maxsplit=1); name = name.strip().lstrip("*"); n += 1
            p = d / name
            if not p.exists() or hashlib.sha256(p.read_bytes()).hexdigest() != h:
                wrong.append(name)
        check("SHA256SUMS", not wrong, f"{n} files; wrong or missing {len(wrong)} {wrong[:5]}")
    else:
        check("SHA256SUMS", False, "file missing")

    say(); say(f"{'ALL CHECKS PASSED' if not failed else 'FAILED: ' + ', '.join(failed)}")
    (d / "verify_report.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()