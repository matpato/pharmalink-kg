"""
medic_overlap.py -- triple-level overlap between PharmaLinkDB and MeDIC (W1 of reviewer W5N1).

Reads only CSV files (no training, runs in seconds). Reports:
  1. drug and disease ID vocabularies in each resource (how comparable the IDs are);
  2. entity overlap (drugs, diseases);
  3. pair overlap per relation: shared / only PharmaLinkDB / only MeDIC, computed
     (a) over all pairs (a lower bound: different ID vocabularies never match) and
     (b) over the "comparable subset": pairs whose drug AND disease both exist in the other resource;
  4. cross-relation conflicts (indicated in one resource, contraindicated in the other).

Usage (inside the container, input mounted at /data):
    python3 medic_overlap.py \
        --pl-ind  /data/dataset/<indicated file>.csv \
        --pl-con  /data/dataset/<contraindicated file>.csv \
        --me-ind  /data/benchmark/medic/medic_indicated.csv \
        --me-con  /data/benchmark/medic/medic_contraindicated.csv \
        --out     /output/medic_overlap
Writes overlap_summary.csv and the pair lists (shared / only_pharmalink / only_medic) per relation.
"""
from __future__ import annotations

import argparse
import csv
import re
from collections import Counter
from pathlib import Path

DISEASE_PREFIXES = ("DOID", "MONDO", "HP")   # colon CURIEs; Orphanet_ kept as is (pipeline convention)


def norm_disease(x: str) -> str:
    x = x.strip()
    for p in DISEASE_PREFIXES:
        if x.upper().startswith(p + "_"):
            return p + ":" + x[len(p) + 1:]
    return x


def norm_drug(x: str) -> str:
    x = x.strip()
    return re.sub(r"^(CHEBI|UNII|UMLS):", r"\1_", x, flags=re.I)   # drugs use the underscore form


def read_pairs(path: Path) -> set[tuple[str, str]]:
    with open(path, newline="") as f:
        rows = [r for r in csv.reader(f) if len(r) >= 2 and r[0].strip()]
    # header = first row with no digit in either of its first two cells (same rule as kge_recommender)
    if rows and not any(ch.isdigit() for ch in rows[0][0] + rows[0][1]):
        rows = rows[1:]
    return {(norm_drug(r[0]), norm_disease(r[1])) for r in rows}


def vocab(ids) -> Counter:
    return Counter(re.split(r"[:_]", i, maxsplit=1)[0].upper() if re.search(r"[:_]", i)
                   else ("DRUGBANK" if re.match(r"^DB\d+$", i) else "OTHER") for i in ids)


def main() -> None:
    ap = argparse.ArgumentParser()
    for a in ("--pl-ind", "--pl-con", "--me-ind", "--me-con"):
        ap.add_argument(a, required=True, type=Path)
    ap.add_argument("--out", type=Path, default=Path("medic_overlap"))
    ap.add_argument("--exclude", nargs="*", default=["DOID:4"],
                    help="root terms removed by the loader (default DOID:4, as in Table 1)")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    ex = set(args.exclude)
    drop = lambda s: {p for p in s if p[1] not in ex}
    pl = {"indicated": drop(read_pairs(args.pl_ind)), "contraindicated": drop(read_pairs(args.pl_con))}
    me = {"indicated": drop(read_pairs(args.me_ind)), "contraindicated": drop(read_pairs(args.me_con))}
    print(f"Excluded root terms: {sorted(ex)}  -> PharmaLinkDB pairs "
          f"{len(pl['indicated'])} indicated / {len(pl['contraindicated'])} contraindicated (Table 1: 2,549 / 1,380)")

    pl_drugs = {d for s in pl.values() for d, _ in s}
    pl_dis = {z for s in pl.values() for _, z in s}
    me_drugs = {d for s in me.values() for d, _ in s}
    me_dis = {z for s in me.values() for _, z in s}

    print("== ID vocabularies ==")
    for name, ids in [("PharmaLinkDB drugs", pl_drugs), ("MeDIC drugs", me_drugs),
                      ("PharmaLinkDB diseases", pl_dis), ("MeDIC diseases", me_dis)]:
        print(f"  {name:<22} {len(ids):>6}  {dict(vocab(ids).most_common())}")

    print("\n== Entity overlap ==")
    print(f"  drugs    shared {len(pl_drugs & me_drugs):>5} / PharmaLinkDB {len(pl_drugs)} / MeDIC {len(me_drugs)}")
    print(f"  diseases shared {len(pl_dis & me_dis):>5} / PharmaLinkDB {len(pl_dis)} / MeDIC {len(me_dis)}")

    db = lambda ids: {i for i in ids if re.match(r"^DB\d+$", i)}
    pl_db_only = db(pl_drugs) - me_drugs
    print(f"  PharmaLinkDB DrugBank drugs absent from MeDIC (same ID system, so a fair comparison): "
          f"{len(pl_db_only)} of {len(db(pl_drugs))}")
    novel_pairs = {r: {p for p in pl[r] if p[0] in pl_db_only} for r in pl}
    print(f"  PharmaLinkDB pairs on those drugs: {len(novel_pairs['indicated'])} indicated, "
          f"{len(novel_pairs['contraindicated'])} contraindicated")
    with open(args.out / "pharmalink_drugbank_drugs_absent_from_medic.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["drug"]); w.writerows([[d] for d in sorted(pl_db_only)])

    rows = []
    print("\n== Pair overlap ==")
    for rel in ("indicated", "contraindicated"):
        a, b = pl[rel], me[rel]
        shared, only_a, only_b = a & b, a - b, b - a
        # comparable subset: both entities of the pair exist in the other resource
        a_cmp = {p for p in a if p[0] in me_drugs and p[1] in me_dis}
        b_cmp = {p for p in b if p[0] in pl_drugs and p[1] in pl_dis}
        row = {
            "relation": rel,
            "pharmalink_pairs": len(a), "medic_pairs": len(b), "shared": len(shared),
            "only_pharmalink": len(only_a), "only_medic": len(only_b),
            "pct_pharmalink_in_medic": round(100 * len(shared) / len(a), 1) if a else 0,
            "pharmalink_comparable": len(a_cmp),
            "pct_comparable_in_medic": round(100 * len(a_cmp & b) / len(a_cmp), 1) if a_cmp else 0,
            "medic_comparable": len(b_cmp),
            "pct_medic_comparable_in_pharmalink": round(100 * len(b_cmp & a) / len(b_cmp), 1) if b_cmp else 0,
        }
        rows.append(row)
        print(f"  {rel}: PharmaLinkDB {len(a)}, MeDIC {len(b)}, shared {len(shared)} "
              f"({row['pct_pharmalink_in_medic']}% of PharmaLinkDB)")
        print(f"    comparable subset (both entities in the other resource): PharmaLinkDB {len(a_cmp)} pairs, "
              f"{row['pct_comparable_in_medic']}% also in MeDIC; MeDIC {len(b_cmp)} pairs, "
              f"{row['pct_medic_comparable_in_pharmalink']}% also in PharmaLinkDB")
        for tag, s in (("shared", shared), ("only_pharmalink", only_a), ("only_medic", only_b)):
            with open(args.out / f"{rel}_{tag}.csv", "w", newline="") as f:
                w = csv.writer(f); w.writerow(["drug", "disease"]); w.writerows(sorted(s))

    print("\n== Cross-relation conflicts ==")
    c1 = pl["indicated"] & me["contraindicated"]
    c2 = pl["contraindicated"] & me["indicated"]
    print(f"  indicated in PharmaLinkDB, contraindicated in MeDIC: {len(c1)}")
    print(f"  contraindicated in PharmaLinkDB, indicated in MeDIC: {len(c2)}")
    rows.append({"relation": "conflict_PLind_MEcon", "shared": len(c1)})
    rows.append({"relation": "conflict_PLcon_MEind", "shared": len(c2)})

    keys = sorted({k for r in rows for k in r}, key=lambda k: list(rows[0]).index(k) if k in rows[0] else 99)
    with open(args.out / "overlap_summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
    print(f"\nSaved {args.out}/overlap_summary.csv and per-relation pair lists.")


if __name__ == "__main__":
    main()



"""
sudo docker run --rm --entrypoint python3 \
  -v $PHARMALINK/standalone/input:/data -v $PHARMALINK/standalone/output:/output \
  -v $PHARMALINK/benchmark:/code pharmalink-kg:latest /code/medic_overlap.py \
  --pl-ind /data/dataset/indicated.csv --pl-con /data/dataset/contraindicated.csv \
  --me-ind /data/benchmark/medic/medic_indicated.csv --me-con /data/benchmark/medic/medic_contraindicated.csv \
  --out /output/medic_overlap


OUTPUT:  


Excluded root terms: ['DOID:4']  -> PharmaLinkDB pairs 2549 indicated / 1380 contraindicated (Table 1: 2,549 / 1,380)
== ID vocabularies ==
  PharmaLinkDB drugs        561  {'DRUGBANK': 512, 'PUBCHEM': 49}
  MeDIC drugs              1838  {'DRUGBANK': 1498, 'RXCUI': 208, 'PUBCHEM.COMPOUND': 53, 'CHEBI': 37, 'UNII': 25, 'UMLS': 10, 'MESH': 4, 'CHEMBL.COMPOUND': 3}
  PharmaLinkDB diseases     712  {'DOID': 659, 'ORPHANET': 53}
  MeDIC diseases           1989  {'DOID': 834, 'MONDO': 749, 'HP': 259, 'ORPHANET': 147}

== Entity overlap ==
  drugs    shared   405 / PharmaLinkDB 561 / MeDIC 1838
  diseases shared   329 / PharmaLinkDB 712 / MeDIC 1989
  PharmaLinkDB DrugBank drugs absent from MeDIC (same ID system, so a fair comparison): 107 of 512
  PharmaLinkDB pairs on those drugs: 552 indicated, 248 contraindicated

== Pair overlap ==
  indicated: PharmaLinkDB 2549, MeDIC 6777, shared 574 (22.5% of PharmaLinkDB)
    comparable subset (both entities in the other resource): PharmaLinkDB 744 pairs, 77.2% also in MeDIC; MeDIC 932 pairs, 61.6% also in PharmaLinkDB
  contraindicated: PharmaLinkDB 1380, MeDIC 2797, shared 154 (11.2% of PharmaLinkDB)
    comparable subset (both entities in the other resource): PharmaLinkDB 252 pairs, 61.1% also in MeDIC; MeDIC 247 pairs, 62.3% also in PharmaLinkDB

== Cross-relation conflicts ==
  indicated in PharmaLinkDB, contraindicated in MeDIC: 14
  contraindicated in PharmaLinkDB, indicated in MeDIC: 13

Saved /output/medic_overlap/overlap_summary.csv and per-relation pair lists.


sudo docker run --rm --entrypoint python3 pharmalink-kg:latest -c "from importlib.metadata import version; import pykeen.models as m; print(version('pykeen'), m.ComplEx.loss_default.__name__, m.RotatE.loss_default.__name__, m.DistMult.loss_default.__name__)"

OUTPUT:
1.11.1 SoftplusLoss MarginRankingLoss MarginRankingLoss

"""