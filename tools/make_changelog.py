#!/usr/bin/env python3
# --- Run on the server (inside Docker, from ~/pharmalink-kg) ---
#   O=standalone/ontologies
#   bash tools/run.sh make_changelog.py --date YYYY-MM-DD --old-label 2 --new-label 3 \
#       --old-indicated v2/triples_indicated.csv --old-contraindicated v2/triples_contraindicated.csv \
#       --old-drug-sim v2/triples_drug_similar.csv --old-disease-sim v2/triples_disease_similar.csv \
#       --new-dir standalone/input/dataset \
#       --do $O/doid_v2026-06-30.owl --ordo $O/ORDO_en_4.9.owl --hp $O/hp_v2026-06-23.owl \
#       --changes release_notes/changes_v3.txt --notes release_notes/notes_v3.txt \
#       --pairs-dir release_v3/changes/v2_to_v3 --changelog release_v3/CHANGELOG.txt
# (tools/run.sh runs the script in the pharmalink-kg image as your user; see tools/README.md)
# --- end ---
#!/usr/bin/env python3
"""Add a dated entry to the PharmaLinkDB changelog (CORD-19 style), newest first.

Replaces changes_v2_v3.py for every version transition. Root term DOID:4 is dropped from both versions, as the
KGE loader and the published counts do (v2 -> v3, v3 -> v4, ...). Computes the differences
between the previous and the new release and writes, in --pairs-dir:
  pairs_only_old.csv, pairs_only_new.csv, pairs_both.csv   relation,drug,disease (form-independent IDs,
                                                            obsolete old IDs mapped to their replacement)
  id_map.csv                                               old disease IDs obsolete in the new ontology releases
and puts the entry at the top of --changelog (CHANGELOG.txt). An entry with the same date is replaced, so
the script can be rerun. The CHANGES section comes from --changes (one change per line, '* ' optional).

Entry format:
  YYYY-MM-DD

  ---CHANGES---
  * ...

  ---SUMMARY---
  ...counts with (new: n, removed: n)...

  ---NOTES---          (optional, from --notes)

  ---------------------------

Usage (inside the pharmalink-kg image, which has pronto), e.g. for version 3:
  python3 tools/make_changelog.py --date 2026-12-15 --old-label 2 --new-label 3 \
      --old-indicated v2/triples_indicated.csv --old-contraindicated v2/triples_contraindicated.csv \
      --new-dir standalone/input/dataset \
      --old-drug-sim v2/triples_drug_similarity.csv --old-disease-sim v2/triples_disease_similarity.csv \
      --do standalone/ontologies/doid_v2026-06-30.owl --ordo standalone/ontologies/ORDO_en_4.9.owl \
      --hp standalone/ontologies/hp_v2026-06-23.owl \
      --changes release_notes/changes_v3.txt --notes release_notes/notes_v3.txt \
      --pairs-dir release_v3/changes/v2_to_v3 --changelog release_v3/CHANGELOG.txt
"""
import argparse
import csv
import re
from datetime import date
from pathlib import Path

SEP = "---------------------------"


def key(x: str) -> str:
    s = str(x).strip()
    s = re.sub(r"^drugbank[:_]", "", s, flags=re.I)
    s = re.sub(r"^ORPHA[:_]", "Orphanet:", s)
    s = re.sub(r"^https?://purl\.obolibrary\.org/obo/([A-Za-z]+)_(\d+)$", r"\1:\2", s)
    s = re.sub(r"^https?://www\.orpha\.net/ORDO/Orphanet_(\d+)$", r"Orphanet:\1", s)
    m = re.match(r"^([A-Za-z.]+)[:_](\w+)$", s)
    return f"{m.group(1).upper()}:{m.group(2)}" if m else s.upper()


def rows(path):
    r = [x for x in csv.reader(open(path, encoding="utf-8-sig")) if x and any(c.strip() for c in x)]
    if r and not any(re.search(r"\d", c) for c in r[0][:1] + r[0][-1:]):
        r = r[1:]
    return [[c.strip() for c in x] for x in r]


ROOTS = {"DOID:4"}          # dropped as the KGE loader does (version 2 files still contain DOID:4 rows)


def read_pairs(path):
    out = set()
    for r in rows(path):
        d, x = (r[0], r[2]) if len(r) == 3 else (r[0], r[1])
        if key(x) in ROOTS:
            continue
        out.add((d, x))
    return out


def read_sim(path):
    """Undirected pairs (first two columns), form-independent."""
    if not path or not Path(path).exists():
        return None
    return {tuple(sorted((key(r[0]), key(r[1])))) for r in rows(path) if len(r) >= 2}


def load_status(paths):
    if not any(paths.values()):
        return None
    import pronto
    status = {}
    for name, path in paths.items():
        if not path:
            continue
        for t in pronto.Ontology(str(path)).terms():
            k = key(t.id)
            if t.obsolete:
                repl = [key(i) for i in getattr(getattr(t, "replaced_by", None), "_ids", ())]
                cons = [key(i) for i in getattr(getattr(t, "consider", None), "_ids", ())]
                status[k] = ("obsolete", repl, cons)
            else:
                status.setdefault(k, ("current", [], []))
        print(f"{name}: {path} loaded")
    return status


def nr(new, old):
    return f"(new: {len(new - old)}, removed: {len(old - new)})"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--date", default=date.today().isoformat(), help="release date, YYYY-MM-DD")
    ap.add_argument("--old-label", required=True); ap.add_argument("--new-label", required=True)
    ap.add_argument("--old-indicated", required=True, type=Path)
    ap.add_argument("--old-contraindicated", required=True, type=Path)
    ap.add_argument("--new-dir", required=True, type=Path, help="folder with indicated.csv, contraindicated.csv, "
                    "drug_similar.csv, disease_similar.csv of the new version")
    ap.add_argument("--old-drug-sim"); ap.add_argument("--old-disease-sim")
    ap.add_argument("--do", type=Path); ap.add_argument("--ordo", type=Path); ap.add_argument("--hp", type=Path)
    ap.add_argument("--changes", type=Path, required=True, help="text file, one change per line")
    ap.add_argument("--notes", type=Path, help="optional text file for a NOTES section")
    ap.add_argument("--pairs-dir", required=True, type=Path)
    ap.add_argument("--changelog", required=True, type=Path)
    a = ap.parse_args()
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", a.date):
        raise SystemExit("--date must be YYYY-MM-DD")
    a.pairs_dir.mkdir(parents=True, exist_ok=True)

    old = {"indicated": read_pairs(a.old_indicated), "contraindicated": read_pairs(a.old_contraindicated)}
    new = {"indicated": read_pairs(a.new_dir / "indicated.csv"),
           "contraindicated": read_pairs(a.new_dir / "contraindicated.csv")}

    status = load_status({"DO": a.do, "ORDO": a.ordo, "HP": a.hp})
    idmap, map_rows, n_obs, n_absent = {}, [], 0, 0
    for k in sorted({key(x) for p in old.values() for _, x in p}):
        if status is None:
            break
        s = status.get(k)
        if s is None:
            n_absent += 1; map_rows.append([k, "absent", "", ""])
        elif s[0] == "obsolete":
            n_obs += 1
            if len(s[1]) == 1:
                idmap[k] = s[1][0]
            map_rows.append([k, "obsolete", "|".join(s[1]), "|".join(s[2])])
    with open(a.pairs_dir / "id_map.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow([f"v{a.old_label}_id", f"status_in_v{a.new_label}_release", "replaced_by", "consider"])
        w.writerows(map_rows)

    norm = lambda ps: {(key(d), idmap.get(key(x), key(x))) for d, x in ps}
    o = {r: norm(p) for r, p in old.items()}
    n = {r: norm(p) for r, p in new.items()}
    o_drugs = {d for p in o.values() for d, _ in p}; n_drugs = {d for p in n.values() for d, _ in p}
    o_dis = {x for p in o.values() for _, x in p}; n_dis = {x for p in n.values() for _, x in p}

    summary = [f"version {a.new_label} (previous: version {a.old_label})",
               f"drugs: {len(n_drugs)} {nr(n_drugs, o_drugs)}",
               f"diseases: {len(n_dis)} {nr(n_dis, o_dis)}", ""]
    files = {"only_old": [], "only_new": [], "both": []}
    for rel, label in (("indicated", "is indicated"), ("contraindicated", "is contraindicated")):
        p2, p3 = o[rel], n[rel]
        gone = p2 - p3
        d3 = {d for d, _ in p3}; x3 = {x for _, x in p3}
        summary += [f"{label}: {len(p3)} pairs {nr(p3, p2)}",
                    f"  removed pairs, drug not in version {a.new_label}: {sum(d not in n_drugs for d, _ in gone)}"
                    f" (PubChem-only drugs: {sum(d.startswith('PUBCHEM') for d, _ in gone)})",
                    f"  removed pairs, disease not in version {a.new_label}: "
                    f"{sum(d in n_drugs and x not in n_dis for d, x in gone)}",
                    f"  removed pairs, drug and disease in the same relation of version {a.new_label}: "
                    f"{sum(d in d3 and x in x3 for d, x in gone)}"]
        for name, s in (("only_old", gone), ("only_new", p3 - p2), ("both", p2 & p3)):
            files[name] += [[rel, d, x] for d, x in sorted(s)]
    for name, rws in files.items():
        with open(a.pairs_dir / f"pairs_{name}.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f, lineterminator="\n"); w.writerow(["relation", "drug", "disease"]); w.writerows(rws)
    both_old = o["indicated"] & o["contraindicated"]
    summary.append(f"pairs both indicated and contraindicated: {len(n['indicated'] & n['contraindicated'])} "
                   f"(version {a.old_label}: {len(both_old)})")
    for label, oldf, newf in (("drug similarity", a.old_drug_sim, a.new_dir / "drug_similar.csv"),
                              ("disease similarity", a.old_disease_sim, a.new_dir / "disease_similar.csv")):
        s3, s2 = read_sim(newf), read_sim(oldf)
        if s3 is not None:
            summary.append(f"{label}: {len(s3)} pairs " + (nr(s3, s2) if s2 is not None else "(previous file not given)"))
    if status is not None:
        summary.append(f"version {a.old_label} disease IDs obsolete in the version {a.new_label} ontology releases: "
                       f"{n_obs} (mapped to a replacement: {len(idmap)}); not found: {n_absent}")

    changes = [l.strip() for l in a.changes.read_text(encoding="utf-8").splitlines() if l.strip()]
    changes = [l if l.startswith("*") or l.startswith("|") or l.startswith(" ") else f"* {l}" for l in changes]
    entry = [a.date, "", "---CHANGES---", *changes, "", "---SUMMARY---", *summary]
    if a.notes:
        entry += ["", "---NOTES---", *a.notes.read_text(encoding="utf-8").rstrip().splitlines()]
    entry += ["", SEP]
    block = "\n".join(entry) + "\n"

    old_text = a.changelog.read_text(encoding="utf-8") if a.changelog.exists() else ""
    kept = [b for b in old_text.split(SEP + "\n") if b.strip() and b.lstrip().splitlines()[0].strip() != a.date]
    a.changelog.write_text(block + "".join(b + SEP + "\n" for b in kept), encoding="utf-8")
    print(block)
    print(f"written: {a.changelog}, {a.pairs_dir}")


if __name__ == "__main__":
    main()