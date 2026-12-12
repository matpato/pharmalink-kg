"""
build_medic_csv.py
===================
Builds medic_indicated.csv / medic_contraindicated.csv from the MEDIC dataset
(https://medic.renci.org -- Medicines, Diseases, Indications, and
Contraindications), reusing build_indicated_contraindicated.py's disease
resolution (MONDO -> DOID/Orphanet/HP) and adding a NEW drug resolution
layer: MEDIC's own "drug list.csv" carries an `alternate_ids` column --
a direct, authoritative, OFFLINE crosswalk between UNII/RXCUI/MESH/
PUBCHEM.COMPOUND/CHEMBL.COMPOUND/CAS/UMLS and DRUGBANK for the same drug
(e.g. UNII:N0A21N6RAU <-> DRUGBANK:DB16650 <-> MESH:C000628674 are all the
same deucravacitinib entry). This is a much more reliable resolution path
than fuzzy name matching (translate_ids_by_label.py's approach) -- it's an
exact lookup, not a guess.

Inputs (same schema MEDIC publishes and build_indicated_contraindicated.py
already expects for the indications/contraindications/disease files):
  --indications-csv      final normalized drug id, final normalized drug
                          label, final normalized disease id, ...
  --contraindications-csv  same schema
  --diseases-csv          category_class, label, ..., crossreferences (MONDO)
  --medic-drug-csv        curie, drug_name, ..., alternate_ids, ...  (NEW)

Usage:
    python3 build_medic_csv.py \
        --indications-csv "Indications List.csv" \
        --contraindications-csv "Contraindications List.csv" \
        --diseases-csv "Disease List.csv" \
        --medic-drug-csv "medic drug list.csv" \
        --output-dir /opt/airflow/dags/database/output
"""
import argparse
import ast
import csv
from pathlib import Path

import pandas as pd

from build_indicated_contraindicated import (
    _to_underscore,
    build_mondo_crossref_maps,
    resolve_disease_id as _resolve_disease_id_drop_unresolved,
)

try:
    from build_mondo_crossref_from_obo import build_mondo_maps
except ImportError:
    build_mondo_maps = None


def resolve_disease_id(raw_id: str, mondo_to_doid: dict, mondo_to_orphanet: dict, mondo_to_hp: dict,
                        efo_to_mondo: dict = None, umls_to_mondo: dict = None):
    """
    Same resolution as build_indicated_contraindicated.py's
    resolve_disease_id (DOID/Orphanet/HP pass through; MONDO/EFO/UMLS
    translated via Disease List.csv's crossreferences, preferring DOID
    then Orphanet then HP) -- EXCEPT for this script's own policy on
    unresolved MONDO ids: instead of dropping the row (as
    build_indicated_contraindicated.py does), keep the MONDO id itself
    (underscore-normalised) rather than lose the edge from this benchmark.

    Returns (translated_id, status) where status is one of:
      "direct", "resolved", "kept_as_mondo", "unsupported"
    ("kept_as_mondo" replaces the shared function's "unresolved" -- the id
    is NOT None here, so callers won't drop the row.)
    """
    translated, status = _resolve_disease_id_drop_unresolved(
        raw_id, mondo_to_doid, mondo_to_orphanet, mondo_to_hp, efo_to_mondo, umls_to_mondo)

    if status == "unresolved":
        # raw_id was MONDO with no DOID/Orphanet/HP crossreference found --
        # keep it as-is rather than drop the row.
        return _to_underscore(raw_id), "kept_as_mondo"

    return translated, status


# --------------------------------------------------------------------------- #
# NEW: drug ID resolution via MEDIC's own alternate_ids crosswalk
# --------------------------------------------------------------------------- #

def build_medic_drug_map(medic_drug_csv: str) -> dict:
    """
    Parse MEDIC's drug list.csv into {any_known_id: resolved_id}, where
    resolved_id prefers a DRUGBANK id (already-usable per the rest of the
    pipeline's convention) and falls back to the row's own `curie` if no
    DrugBank id is listed for that drug.

    `alternate_ids` is stored as a Python-list-literal string (e.g.
    "['UNII:N0A21N6RAU', 'DRUGBANK:DB16650', ...]") -- parsed with
    ast.literal_eval rather than manual string splitting, since entries
    can (and do) contain commas inside quoted values elsewhere in this
    dataset; literal_eval handles that correctly, a hand-rolled split
    would not.

    Every id in a drug's alternate_ids list (plus its own curie) maps to
    the SAME resolved_id, so a lookup on any of UNII:/RXCUI:/MESH:/
    PUBCHEM.COMPOUND:/CHEMBL.COMPOUND:/CAS:/UMLS: for that drug succeeds.
    Both colon and underscore forms of each id are indexed, since
    "final normalized drug id" columns use colon format but this
    pipeline's downstream convention is underscore.
    """
    df = pd.read_csv(medic_drug_csv, dtype=str, keep_default_na=False)

    id_map = {}
    rows_with_drugbank = 0
    multi_db_rows = 0
    total_rows = 0

    for _, row in df.iterrows():
        total_rows += 1
        curie = row.get("curie", "").strip()
        alt_ids_raw = row.get("alternate_ids", "").strip()
        if not curie:
            continue

        try:
            alt_ids = ast.literal_eval(alt_ids_raw) if alt_ids_raw else []
            if not isinstance(alt_ids, list):
                alt_ids = []
        except (ValueError, SyntaxError):
            alt_ids = []

        all_ids = {a.strip() for a in alt_ids if a and a.strip()} | {curie}

        # Deterministic (fix 9 Dec 2026): all_ids is a set, whose order changes with Python's hash
        # randomisation, so the old loop picked a random DrugBank ID when a MeDIC row has several
        # (merged products, e.g. trastuzumab DB00072 / DB05773 / DB14962). Take the lowest ID.
        dbs = sorted({a.split(":", 1)[1].strip() for a in all_ids if a.upper().startswith("DRUGBANK:")})
        drugbank_id = dbs[0] if dbs else None
        if len(dbs) > 1:
            multi_db_rows += 1

        if drugbank_id:
            resolved = drugbank_id  # DrugBank's own native format, e.g. DB16650
            rows_with_drugbank += 1
        else:
            resolved = _to_underscore(curie)  # fall back to the row's own id

        for aid in all_ids:
            id_map.setdefault(aid, resolved)
            id_map.setdefault(_to_underscore(aid), resolved)

    print(f"MEDIC drug list: {total_rows} drug(s), {rows_with_drugbank} with a DrugBank id "
          f"({multi_db_rows} with several: lowest DrugBank ID used), {len(id_map)} total id->id mapping(s) indexed")
    return id_map


def resolve_drug_id_via_medic(raw_id: str, medic_drug_map: dict):
    """
    Look up a drug id (any vocabulary) against MEDIC's crosswalk.
    Returns (resolved_id, status) where status is "resolved" (found via
    MEDIC) or "unsupported" (not in the crosswalk at all -- caller decides
    whether to fall back to something else, e.g. translate_ids_by_label.py's
    name-based resolution, or drop the row).
    """
    if not raw_id:
        return None, "unsupported"
    raw_id = raw_id.strip()
    if raw_id in medic_drug_map:
        return medic_drug_map[raw_id], "resolved"
    underscored = _to_underscore(raw_id)
    if underscored in medic_drug_map:
        return medic_drug_map[underscored], "resolved"
    return None, "unsupported"


# --------------------------------------------------------------------------- #
# Build medic_indicated.csv / medic_contraindicated.csv (mirrors
# build_indicated_contraindicated.py's build_pair_csv, but with MEDIC drug
# resolution added and NOT falling back to a bare underscore-converted id
# for unresolved drugs -- unresolved drug rows are dropped and counted,
# same policy already used for unresolved disease ids)
# --------------------------------------------------------------------------- #

def build_pair_csv(source_csv: str, medic_drug_map: dict,
                    mondo_to_doid: dict, mondo_to_orphanet: dict, mondo_to_hp: dict,
                    output_dir: Path, out_name: str,
                    efo_to_mondo: dict = None, umls_to_mondo: dict = None):
    df = pd.read_csv(source_csv, dtype=str, keep_default_na=False)

    required = {"final normalized drug id", "final normalized disease id",
                "final normalized drug label", "final normalized disease label"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{source_csv} is missing required column(s): {missing}")

    rows = {}
    drug_status_counts = {"resolved": 0, "unsupported": 0}
    disease_status_counts = {"direct": 0, "resolved": 0, "kept_as_mondo": 0, "unsupported": 0}
    skipped_empty = 0
    total_rows = 0

    for _, row in df.iterrows():
        total_rows += 1
        drug_id_raw = row["final normalized drug id"].strip()
        disease_id_raw = row["final normalized disease id"].strip()
        drug_label = row["final normalized drug label"].strip()
        disease_label = row["final normalized disease label"].strip()

        if not drug_id_raw or not disease_id_raw:
            skipped_empty += 1
            continue

        drug_id_out, drug_status = resolve_drug_id_via_medic(drug_id_raw, medic_drug_map)
        drug_status_counts[drug_status] += 1
        if drug_id_out is None:
            continue  # drug not in MEDIC's crosswalk at all -- drop

        disease_id_out, disease_status = resolve_disease_id(
            disease_id_raw, mondo_to_doid, mondo_to_orphanet, mondo_to_hp, efo_to_mondo, umls_to_mondo)
        disease_status_counts[disease_status] += 1
        if disease_id_out is None:
            continue  # unsupported disease vocabulary (not MONDO/DOID/Orphanet/HP/EFO/UMLS) -- drop

        key = (drug_id_out, disease_id_out)
        rows.setdefault(key, (drug_label or drug_id_out, disease_label or disease_id_out))

    plain_path = output_dir / f"{out_name}.csv"
    with open(plain_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerows(sorted(rows.keys()))

    labeled_path = output_dir / f"{out_name}_labeled.csv"
    with open(labeled_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["drug", "disease", "drug_label", "disease_label"])
        for (drug_id, disease_id), (drug_label, disease_label) in sorted(rows.items()):
            writer.writerow([drug_id, disease_id, drug_label, disease_label])

    print(f"\n{Path(source_csv).name} -> {plain_path.name} / {labeled_path.name}")
    print(f"  {total_rows} source row(s) -> {len(rows)} unique pair(s) written")
    print(f"  {skipped_empty} row(s) skipped (missing drug or disease id)")
    print(f"  Drugs:    {drug_status_counts['resolved']} resolved via MEDIC crosswalk, "
          f"{drug_status_counts['unsupported']} DROPPED -- not found in MEDIC drug list at all")
    print(f"  Diseases: {disease_status_counts['direct']} already usable, "
          f"{disease_status_counts['resolved']} MONDO/EFO/UMLS translated to DOID/Orphanet/HP, "
          f"{disease_status_counts['kept_as_mondo']} kept as MONDO (no crossreference found), "
          f"{disease_status_counts['unsupported']} DROPPED (unsupported vocabulary)")

    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--indications-csv", required=True)
    parser.add_argument("--contraindications-csv", required=True)
    parser.add_argument("--diseases-csv", default=None,
                         help="MONDO term list CSV with a crossreferences column. "
                              "Optional if --mondo-obo is given.")
    parser.add_argument("--mondo-obo", nargs="?", const="__DOWNLOAD__", default=None,
                         help="Use the full MONDO ontology instead of/in addition to "
                              "--diseases-csv (see build_indicated_contraindicated.py for details)")
    parser.add_argument("--medic-drug-csv", required=True,
                         help="MEDIC's drug list.csv (curie, alternate_ids, ...) -- "
                              "the offline drug id crosswalk")
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    if not args.diseases_csv and not args.mondo_obo:
        parser.error("Need at least one of --diseases-csv or --mondo-obo")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("Loading MEDIC drug crosswalk...")
    medic_drug_map = build_medic_drug_map(args.medic_drug_csv)

    mondo_to_doid, mondo_to_orphanet, mondo_to_hp = {}, {}, {}
    efo_to_mondo, umls_to_mondo = {}, {}

    if args.diseases_csv:
        print("\nLoading MONDO crossreference maps from Disease List.csv...")
        mondo_to_doid, mondo_to_orphanet, mondo_to_hp = build_mondo_crossref_maps(args.diseases_csv)

    if args.mondo_obo:
        if build_mondo_maps is None:
            parser.error("--mondo-obo requires build_mondo_crossref_from_obo.py to be "
                         "alongside this script, and the 'pronto' package installed")
        obo_source = None if args.mondo_obo == "__DOWNLOAD__" else args.mondo_obo
        obo_maps = build_mondo_maps(obo_source)
        mondo_to_doid.update(obo_maps["mondo_to_doid"])
        mondo_to_orphanet.update(obo_maps["mondo_to_orphanet"])
        mondo_to_hp.update(obo_maps["mondo_to_hp"])
        efo_to_mondo = obo_maps["efo_to_mondo"]
        umls_to_mondo = obo_maps["umls_to_mondo"]

    print("\nBuilding medic_indicated.csv / medic_indicated_labeled.csv...")
    build_pair_csv(args.indications_csv, medic_drug_map, mondo_to_doid, mondo_to_orphanet, mondo_to_hp,
                    output_dir, "medic_indicated", efo_to_mondo, umls_to_mondo)

    print("\nBuilding medic_contraindicated.csv / medic_contraindicated_labeled.csv...")
    build_pair_csv(args.contraindications_csv, medic_drug_map, mondo_to_doid, mondo_to_orphanet, mondo_to_hp,
                    output_dir, "medic_contraindicated", efo_to_mondo, umls_to_mondo)

    print("\nDone.")


if __name__ == "__main__":
    main()