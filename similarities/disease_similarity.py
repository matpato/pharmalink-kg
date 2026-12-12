###############################################################################
#                                                                             #
# @file: disease_similarity.py                                                #
# @description: Disease-disease similarity from ontology ancestors.           #
#                                                                             #
#   sim(D1, D2) = |A(D1) n A(D2)| / |A(D1) u A(D2)|                           #
#                                                                             #
#   A(D) is the set of is_a superclasses of D, including D itself, computed   #
#   within D's own ontology (DO, ORDO, MONDO or HP), with the ontology root   #
#   and its direct children removed (pharmalink_ids.DiseaseRules), so that    #
#   generic classes do not count as shared ancestors. Pairs from different   #
#   ontologies share no ancestors and are never linked.                       #
#                                                                             #
# @changes v3 (Dec 2026):                                                     #
#   - root/top-level classes removed from the ancestor sets (before, they     #
#     were removed only from the list of diseases);                           #
#   - ontologies are read only from pinned local files (no live downloads);   #
#     their versions and SHA-256 are written to disease_similar.meta.json;    #
#   - identifiers are colon CURIEs (DOID:9352, Orphanet:377788);              #
#   - input files may have 2 or more columns (drug_id, disease_id, labels).   #
#                                                                             #
# @output: disease_similar.csv with header                                    #
#          diseaseA, diseaseB, diseaseA_label, diseaseB_label, score          #
#          Both directions of every pair are written.                         #
#                                                                             #
# @usage:  python3 disease_similarity.py                                      #
#            --indicated-csv       input_v3/indicated.csv                     #
#            --contraindicated-csv input_v3/contraindicated.csv               #
#            --output-dir          input_v3                                   #
#            --obo-file            ontologies/doid-<release>.obo              #
#            --ordo-file           ontologies/ORDO_en_<version>.owl           #
#            [--threshold 0.7] [--mondo-file ...] [--hp-file ...]             #
#                                                                             #
###############################################################################

from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pharmalink_ids import (DiseaseRules, load_ontology, ontology_key,  # noqa: E402
                            ontology_metadata, prefix, to_curie)

DEFAULT_THRESH = 0.70


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Disease-disease similarity from ontology ancestors.")
    p.add_argument("--indicated-csv", required=True)
    p.add_argument("--contraindicated-csv", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--threshold", type=float, default=DEFAULT_THRESH)
    p.add_argument("--obo-file", default=None, help="Pinned Disease Ontology file (.obo or .owl)")
    p.add_argument("--ordo-file", "--ordo_file", dest="ordo_file", default=None,
                   help="Pinned ORDO file (.owl)")
    p.add_argument("--ordo-root", default=None,
                   help="ORDO 'clinical entity' class, if it cannot be found by name")
    p.add_argument("--mondo-file", default=None)
    p.add_argument("--hp-file", default=None)
    return p.parse_args()


def load_disease_ids(*paths: str) -> set[str]:
    ids = set()
    for path in paths:
        df = pd.read_csv(path, header=0, dtype=str)
        col = "disease_id" if "disease_id" in df.columns else (
            "disease" if "disease" in df.columns else df.columns[1])
        ids |= {to_curie(x) for x in df[col].dropna()}
    ids.discard("")
    print(f"Unique disease IDs in the input: {len(ids)}")
    return ids


def build_ancestor_sets(onto, ids: set[str], exclude: set[str], name: str):
    anc_sets: dict[str, frozenset] = {}
    labels: dict[str, str] = {}
    not_found = []
    for c in sorted(ids):
        k = ontology_key(onto, c)
        if k is None:
            not_found.append(c)
            continue
        term = onto[k]
        anc_sets[c] = frozenset(t.id for t in term.superclasses(with_self=True)) - exclude
        labels[c] = term.name or ""
    print(f"{name}: {len(anc_sets)} / {len(ids)} diseases found")
    if not_found:
        print(f"  not found ({len(not_found)}): {not_found[:10]}{' ...' if len(not_found) > 10 else ''}")
    return anc_sets, labels


def compute_similarity(groups: list[dict[str, frozenset]], threshold: float):
    pairs = []
    for anc_sets in groups:                       # within one ontology only
        for d1, d2 in itertools.combinations(sorted(anc_sets), 2):
            a1, a2 = anc_sets[d1], anc_sets[d2]
            union = a1 | a2
            if not union:
                continue
            score = len(a1 & a2) / len(union)
            if score >= threshold:
                pairs.append((d1, d2, score))
                pairs.append((d2, d1, score))
    print(f"Rows with Jaccard >= {threshold} (both directions): {len(pairs)}")
    return pairs


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ids = load_disease_ids(args.indicated_csv, args.contraindicated_csv)
    by_prefix = {p: {i for i in ids if prefix(i) == p} for p in ("DOID", "Orphanet", "MONDO", "HP")}

    if by_prefix["DOID"] and not args.obo_file:
        sys.exit("DOID diseases present: pass the pinned DO file with --obo-file")
    if by_prefix["Orphanet"] and not args.ordo_file:
        sys.exit("Orphanet diseases present: pass the pinned ORDO file with --ordo-file")

    rules = DiseaseRules(do_file=args.obo_file if by_prefix["DOID"] else None,
                         ordo_file=args.ordo_file if by_prefix["Orphanet"] else None,
                         ordo_root=args.ordo_root)
    meta = {"threshold": args.threshold, "ontologies": dict(rules.meta),
            "excluded_ancestors": [c for c, _ in rules.generic_curies()]}

    groups, labels = [], {}
    if rules.do is not None:
        a, l = build_ancestor_sets(rules.do, by_prefix["DOID"], rules.do_generic, "DO")
        groups.append(a); labels.update(l)
    if rules.ordo is not None:
        a, l = build_ancestor_sets(rules.ordo, by_prefix["Orphanet"], rules.ordo_generic, "ORDO")
        groups.append(a); labels.update(l)
    for pfx, path, name in (("MONDO", args.mondo_file, "MONDO"), ("HP", args.hp_file, "HP")):
        if by_prefix[pfx]:
            if not path:
                sys.exit(f"{pfx} diseases present: pass the pinned file with --{pfx.lower()}-file")
            onto = load_ontology(path)
            meta["ontologies"][name] = ontology_metadata(onto, path)
            root = [t.id for t in onto.terms() if not list(t.superclasses(with_self=False))]
            excl = set(root)
            for r in root:
                excl |= {t.id for t in onto[r].subclasses(distance=1, with_self=False)}
            meta[f"excluded_ancestors_{name}"] = sorted(x for x in excl if x.startswith(pfx + ":"))
            a, l = build_ancestor_sets(onto, by_prefix[pfx], excl, name)
            groups.append(a); labels.update(l)

    pairs = compute_similarity(groups, args.threshold)
    out = pd.DataFrame(
        [{"diseaseA": a, "diseaseB": b, "diseaseA_label": labels.get(a, ""),
          "diseaseB_label": labels.get(b, ""), "score": round(s, 6)} for a, b, s in pairs],
        columns=["diseaseA", "diseaseB", "diseaseA_label", "diseaseB_label", "score"])
    from pharmalink_ids import id_forms, in_input_form
    forms = id_forms(args.indicated_csv, args.contraindicated_csv)
    for col in ("diseaseA", "diseaseB"):
        out[col] = out[col].map(lambda d: in_input_form(d, forms))
    
    out_path = out_dir / "disease_similar.csv"
    out.to_csv(out_path, index=False, lineterminator="\n")
    meta["rows"] = len(out)
    meta["diseases_with_edges"] = len(set(out["diseaseA"]))
    (out_dir / "disease_similar.meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Wrote {len(out)} rows ({len(out) // 2} pairs) to {out_path}")


if __name__ == "__main__":
    main()
