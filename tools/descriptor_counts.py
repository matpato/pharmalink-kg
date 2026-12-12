#!/usr/bin/env python3
# --- Run on the server (inside Docker, from ~/pharmalink-kg) ---
#   bash tools/run.sh descriptor_counts.py --export /home/mpato/MedJsonify/database/output \
#       --export-old /home/mpato/MedJsonify/database/output_20261205 \
#       --benchmark medic --benchmark-dir standalone/input/benchmark/medic
# (tools/run.sh runs the script in the pharmalink-kg image as your user; see tools/README.md)
# --- end ---
"""""Counts for the open descriptor TODOs (PharmaLinkDB v3, 9 Dec 2026). Reads only; writes nothing.

  1. Export breakdown, 5 Dec export -> v3.2 export: pairs removed by the 28 excluded terms,
     duplicates from merging the 6 ChEBI salt forms, the veto after the merge; then checks
     that replaying these steps on the 5 Dec files gives exactly the v3.2 files.
  2. Approval-year coverage of the drugs in the v3.2 export.
  3. DOID:1205 (allergic disease) counts and the most frequent diseases.
  4. A benchmark (medic, hetionet, pharmacotherapydb): counts of its four relation files, with the
     file names of BENCHMARK_CONFIGS in kge/kge_recommender.py.

Usage (inside the pharmalink-kg image, per the server rules):
  python3 descriptor_counts.py --export  /home/mpato/MedJsonify/database/output \
                               --export-old /home/mpato/MedJsonify/database/output_20261205 \
                               --benchmark medic --benchmark-dir /home/mpato/pharmalink-kg/standalone/input/benchmark/medic
Any of the three may be omitted.

Usage (inside the pharmalink-kg image, per the server rules):
  python3 descriptor_counts.py --export  /home/mpato/MedJsonify/database/output \
                               --export-old /home/mpato/MedJsonify/database/output_20261205 \
                               --medic /home/mpato/pharmalink-kg/standalone/input/benchmark/medic
Any of the three may be omitted.

Counts: approval years, MeDIC, the 91/32 pairs and DOID:1205

cd /home/mpato/pharmalink-kg
sudo docker run --rm --entrypoint python3 -v /home/mpato:/home/mpato -w $PWD pharmalink-kg:latest \
  tools/descriptor_counts.py \
  --export     /home/mpato/MedJsonify/database/output \
  --export-old /home/mpato/MedJsonify/database/output_20261205 \
  --medic      standalone/input/benchmark/medic

OR

cd /home/mpato/pharmalink-kg
ls -la standalone/input/benchmark/medic/
sudo docker run --rm --entrypoint python3 -v /home/mpato:/home/mpato -w $PWD pharmalink-kg:latest \
  tools/descriptor_counts.py --medic standalone/input/benchmark/medic

"""

import argparse
import csv
import re
import statistics
from collections import Counter
from pathlib import Path

EXCLUDED = {  # v3.2 additions to EXCLUDED_DISEASE_IDS (knowledge_graph.py)
    "DOID:14566",
    "Orphanet_121311", "Orphanet_459043", "Orphanet_121386", "Orphanet_118138", "Orphanet_120558",
    "Orphanet_201089", "Orphanet_118943", "Orphanet_122574", "Orphanet_132262", "Orphanet_121984",
    "Orphanet_168409", "Orphanet_122862", "Orphanet_159526", "Orphanet_220919", "Orphanet_173230",
    "Orphanet_119199", "Orphanet_244693", "Orphanet_123675", "Orphanet_120969", "Orphanet_123038",
    "Orphanet_124131", "Orphanet_117771", "Orphanet_121802", "Orphanet_583333", "Orphanet_132285",
    "Orphanet_121047", "Orphanet_118716",
}
CANON = {"CHEBI:2679": "DB00182", "CHEBI:34647": "DB01190", "CHEBI:39548": "DB01076",
         "CHEBI:85078": "DB06292", "CHEBI:8868": "DB00884", "CHEBI:75991": "DB08911"}


def rows(path):
    """Rows of a CSV; a header (no digit in the first two cells) is dropped."""
    r = [x for x in csv.reader(open(path, encoding="utf-8")) if x]
    if r and not any(c.isdigit() for c in r[0][0] + (r[0][1] if len(r[0]) > 1 else "")):
        r = r[1:]
    return r


def pairs(path):
    return {(r[0], r[1]) for r in rows(path)}


def prefix(x):
    m = re.match(r"[A-Za-z.]+", x)
    return m.group() if m else "?"


def fmt(n):
    return f"{n:,}"


def export_breakdown(old, new):
    print("=" * 70, "\n1. Export breakdown: 5 Dec export -> v3.2 export\n" + "=" * 70)
    o_ind, o_ci = pairs(old / "indicated.csv"), pairs(old / "contraindicated.csv")
    n_ind, n_ci = pairs(new / "indicated.csv"), pairs(new / "contraindicated.csv")
    print(f"5 Dec: {fmt(len(o_ind))} ind, {fmt(len(o_ci))} CI | v3.2: {fmt(len(n_ind))} ind, {fmt(len(n_ci))} CI")

    old_dis = {e for _, e in o_ind | o_ci}
    new_dis = {e for _, e in n_ind | n_ci}
    gone = old_dis - new_dis
    print(f"diseases 5 Dec {fmt(len(old_dis))} -> v3.2 {fmt(len(new_dis))}; lost {len(gone)}; "
          f"lost and in the excluded list {len(gone & EXCLUDED)}; lost but NOT excluded {sorted(gone - EXCLUDED)}; "
          f"excluded but still present {sorted(EXCLUDED & new_dis)}")

    res = {}
    for name, o in (("ind", o_ind), ("ci", o_ci)):
        ex = {p for p in o if p[1] in EXCLUDED}
        ex_doid = sum(p[1] == "DOID:14566" for p in ex)
        kept = o - ex
        mapped = {(CANON.get(d, d), e) for d, e in kept}
        res[name] = dict(ex=len(ex), ex_doid=ex_doid, ex_ordo=len(ex) - ex_doid,
                         dedup=len(kept) - len(mapped), mapped=mapped,
                         touched=sum(d in CANON for d, _ in kept))
        # excluded pairs counted after the merge instead (for the paper's wording)
        res[name]["ex_after_merge"] = len({(CANON.get(d, d), e) for d, e in ex})
    veto = res["ind"]["mapped"] & res["ci"]["mapped"]
    f_ind, f_ci = res["ind"]["mapped"] - veto, res["ci"]["mapped"]
    for name, label in (("ind", "is indicated"), ("ci", "is contraindicated")):
        r = res[name]
        print(f"\n{label}:\n  pairs with an excluded term: {r['ex']} (DOID:14566 {r['ex_doid']}, "
              f"27 ORDO gene/protein classes {r['ex_ordo']}); counted after the salt merge: {r['ex_after_merge']}"
              f"\n  pairs whose drug is one of the 6 ChEBI forms: {r['touched']}; duplicates removed by the merge: "
              f"{r['dedup']}")
    print(f"\nveto after the merge: {len(veto)} {sorted(veto)}")
    ok_i, ok_c = f_ind == n_ind, f_ci == n_ci
    print(f"replay of 5 Dec -> v3.2: is indicated {'IDENTICAL' if ok_i else 'DIFFERS'} "
          f"({len(f_ind)} vs {len(n_ind)}; only replay {len(f_ind - n_ind)}, only v3.2 {len(n_ind - f_ind)}); "
          f"is contraindicated {'IDENTICAL' if ok_c else 'DIFFERS'} ({len(f_ci)} vs {len(n_ci)})")
    if not (ok_i and ok_c):
        print("  examples only replay:", sorted(f_ind - n_ind)[:5], sorted(f_ci - n_ci)[:5])
        print("  examples only v3.2:  ", sorted(n_ind - f_ind)[:5], sorted(n_ci - f_ci)[:5])
    ri, rc = res["ind"], res["ci"]
    print(f"\nsum check ind: {len(o_ind)} - {ri['ex']} - {ri['dedup']} - {len(veto)} = "
          f"{len(o_ind) - ri['ex'] - ri['dedup'] - len(veto)} (v3.2 {len(n_ind)})")
    print(f"sum check CI : {len(o_ci)} - {rc['ex']} - {rc['dedup']} = {len(o_ci) - rc['ex'] - rc['dedup']} "
          f"(v3.2 {len(n_ci)})")


def approval(new):
    print("\n" + "=" * 70, "\n2. Approval years (v3.2 drugs.csv)\n" + "=" * 70)
    with open(new / "drugs.csv", encoding="utf-8") as f:
        d = list(csv.DictReader(f))
    clinical = {r[0] for r in rows(new / "indicated.csv") + rows(new / "contraindicated.csv")}
    codes = {r["code"] for r in d}
    print(f"drugs.csv rows {len(d)}; drugs in the clinical files {len(clinical)}; "
          f"in drugs.csv but not clinical {len(codes - clinical)}; clinical but not in drugs.csv "
          f"{len(clinical - codes)}; duplicate codes {len(d) - len(codes)}")
    print("columns:", list(d[0].keys()))
    flag_values = Counter(r.get("approved_before_1982", "") for r in d)
    print("approved_before_1982 values:", dict(flag_values))
    true = {"true", "1", "yes", "y", "t"}
    c, years = Counter(), []
    for r in d:
        if r["code"] not in clinical:
            continue
        y = (r.get("approval_year") or "").strip()
        fl = (r.get("approved_before_1982") or "").strip().lower() in true
        hy = bool(re.fullmatch(r"\d{4}(\.0)?", y))
        if hy:
            years.append(int(float(y)))
        c["year and flag" if hy and fl else "year only" if hy else "flag only" if fl else "neither"] += 1
        if prefix(r["code"]) != "DB":
            c[f"  ChEBI drug: {'year' if hy else 'flag' if fl else 'none'}"] += 1
    n = sum(v for k, v in c.items() if not k.startswith(" "))
    for k, v in c.items():
        print(f"  {k:24} {v:5}" + (f"  ({100 * v / n:.1f}%)" if not k.startswith(" ") else ""))
    if years:
        print(f"  years: {min(years)}-{max(years)}, median {statistics.median(years):.0f}; "
              f"before 1982 {sum(y < 1982 for y in years)}; 2020 or later {sum(y >= 2020 for y in years)}; "
              f"after 2026 {sum(y > 2026 for y in years)} (must be 0)")
    none = [r["code"] for r in d if r["code"] in clinical and not (r.get("approval_year") or "").strip()
            and (r.get("approved_before_1982") or "").strip().lower() not in true]
    if none:
        print("  drugs with neither:", none[:20])


def diseases(new):
    print("\n" + "=" * 70, "\n3. Diseases: DOID:1205 and the most frequent\n" + "=" * 70)
    names = {}
    if (new / "diseases.csv").exists():
        with open(new / "diseases.csv", encoding="utf-8") as f:
            names = {r["code"]: r.get("name", "") for r in csv.DictReader(f)}
    ind, ci = pairs(new / "indicated.csv"), pairs(new / "contraindicated.csv")
    for label, p in (("is indicated", ind), ("is contraindicated", ci)):
        cnt = Counter(e for _, e in p)
        print(f"\n{label}: DOID:1205 {cnt.get('DOID:1205', 0)} of {len(p)} pairs "
              f"({100 * cnt.get('DOID:1205', 0) / len(p):.1f}%); drugs {len({d for d, _ in p})}")
        for e, k in cnt.most_common(8):
            print(f"   {k:5}  {e:16} {names.get(e, '')}")


# Same file names as BENCHMARK_CONFIGS in kge/kge_recommender.py
BENCHMARKS = {
    "medic": {"indicated": "medic_indicated.csv", "contraindicated": "medic_contraindicated.csv",
              "drug_similar": "medic_compound_sim.csv", "disease_similar": "medic_disease_sim.csv"},
    "hetionet": {"indicated (CtD)": "hetionet_indicated.csv", "symptomatic (CpD)": "hetionet_symptomatic.csv",
                 "drug_similar": "hetionet_compound_sim.csv", "disease_similar": "hetionet_disease_sim.csv"},
    "pharmacotherapydb": {"disease modifying": "pharmacotherapydb_dm.csv",
                          "symptomatic": "pharmacotherapydb_sym.csv",
                          "drug_similar": "pharmacotherapydb_compound_sim.csv",
                          "disease_similar": "pharmacotherapydb_disease_sim.csv"},
}


def benchmark(path, name):
    print("\n" + "=" * 70, f"\n4. Benchmark {name} in {path}\n" + "=" * 70)
    files = BENCHMARKS[name]
    missing = [f for f in files.values() if not (path / f).exists()]
    if missing:
        print(f"  STOP: missing {missing}; present: {sorted(p.name for p in path.glob('*.csv'))}")
        return
    data = {rel: rows(path / f) for rel, f in files.items()}
    clinical = {rel: r for rel, r in data.items() if "similar" not in rel}
    sims = {rel: r for rel, r in data.items() if "similar" in rel}
    pairs_by = {rel: {tuple(x[:2]) for x in r} for rel, r in clinical.items()}
    drugs = {d for p in pairs_by.values() for d, _ in p}
    dis = {e for p in pairs_by.values() for _, e in p}
    sim_ents = {x for r in sims.values() for row in r for x in row[:2]}
    for rel, f in files.items():
        r = data[rel]
        extra = (f"pairs {fmt(len({frozenset(x[:2]) for x in r}))}" if rel in sims
                 else f"distinct pairs {fmt(len(pairs_by[rel]))}")
        print(f"  {rel:20} {f:38} rows {fmt(len(r)):>7}  {extra}")
    rels = list(pairs_by)
    for i, a in enumerate(rels):
        for b in rels[i + 1:]:
            print(f"  pairs in both {a} and {b}: {len(pairs_by[a] & pairs_by[b])}")
    print(f"  drugs {fmt(len(drugs))}, diseases {fmt(len(dis))}, entities {fmt(len(drugs | dis | sim_ents))} "
          f"(similarity IDs not in clinical files: {len(sim_ents - drugs - dis)})")
    print(f"  all triples (rows) {fmt(sum(len(r) for r in data.values()))}")
    print("  drug prefixes:", dict(Counter(map(prefix, drugs)).most_common()),
          "\n  disease prefixes:", dict(Counter(map(prefix, dis)).most_common()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--export", type=Path)
    ap.add_argument("--export-old", type=Path)
    ap.add_argument("--benchmark-dir", type=Path, help="e.g. standalone/input/benchmark/medic")
    ap.add_argument("--benchmark", choices=sorted(BENCHMARKS), help="which benchmark the folder holds")
    a = ap.parse_args()
    if a.export and a.export_old:
        export_breakdown(a.export_old, a.export)
    if a.export:
        approval(a.export)
        diseases(a.export)
    if a.benchmark_dir:
        if not a.benchmark:
            ap.error("--benchmark-dir needs --benchmark medic|hetionet|pharmacotherapydb")
        benchmark(a.benchmark_dir, a.benchmark)


if __name__ == "__main__":
    main()