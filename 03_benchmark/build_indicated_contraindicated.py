"""
build_indicated_contraindicated.py
===================================
Builds indicated.csv / contraindicated.csv -- the two-column, headerless
drug_id,disease_id format that build_kg_mapping.py / kge_recommender.py
expect -- directly from the already-normalized "indications list.csv" and
"contraindications list.csv". No Neo4j needed for this step.

Both source CSVs already carry a "final normalized drug id" (CHEBI:xxxxx)
and "final normalized disease id" (MONDO:xxxxx) column from an external LLM
name-resolution pass. Two translations happen here:

  1. Drug ID: colon -> underscore  (CHEBI:8327 -> CHEBI_8327)
     to match the Hetionet-style convention drugs_similarity.py /
     disease_similarity.py expect (see _normalise_id in drugs_similarity.py,
     and ROOT_TERMS using DOID_4 / Orphanet_377788-793 with underscores).

  2. Disease ID: MONDO -> DOID/Orphanet, via "Diseases list.csv"'s
     crossreferences column. The rest of the pipeline (disease_similarity.py's
     DOID .obo / ORDO .owl loading, ner_simple.py's disease lexicon) only
     understands DOID:/Orphanet: prefixed ids, not MONDO -- so a MONDO id
     with no translation would silently fail to resolve downstream.
     Preference order: DOID first, then Orphanet (DOID is this project's
     primary disease ontology).

Rows whose disease has no DOID/Orphanet crossreference in Diseases list.csv
are still written out (kept with their MONDO id, converted to underscore
form) rather than dropped -- but they're counted and reported, since
build_kg_mapping.py's resolve_disease_labels() only recognizes DOID/ORPHANET
prefixes and won't be able to label these particular rows. Review the
"unresolved" count in the summary and decide whether to keep or filter them.

Usage:
    python3 build_indicated_contraindicated.py \
        --indications-csv "indications list.csv" \
        --contraindications-csv "contraindications list.csv" \
        --diseases-csv "Diseases list.csv" \
        --output-dir /opt/airflow/dags/database/output
"""
import argparse
import csv
from pathlib import Path

import pandas as pd

try:
    from build_mondo_crossref_from_obo import build_mondo_maps
except ImportError:
    build_mondo_maps = None  # --mondo-obo simply won't be available if this file isn't alongside


def _to_underscore(entity_id: str) -> str:
    """CHEBI:8327 -> CHEBI_8327, MONDO:0005009 -> MONDO_0005009, etc."""
    if not isinstance(entity_id, str):
        return entity_id
    return entity_id.strip().replace(":", "_", 1)


def build_mondo_crossref_maps(diseases_csv: str):
    """
    Parse Diseases list.csv's crossreferences column (semicolon-separated,
    e.g. "MEDGEN:123; DOID:6000; Orphanet:295193; HP:0001234") into three
    dicts: {mondo_id: doid_id}, {mondo_id: orphanet_id}, {mondo_id: hp_id},
    all in underscore form.
    """
    df = pd.read_csv(diseases_csv, dtype=str, keep_default_na=False)

    mondo_to_doid = {}
    mondo_to_orphanet = {}
    mondo_to_hp = {}

    for _, row in df.iterrows():
        mondo_id = row.get("category_class", "").strip()
        if not mondo_id:
            continue
        xrefs = row.get("crossreferences", "")
        if not xrefs:
            continue

        for token in xrefs.split(";"):
            token = token.strip()
            if not token:
                continue
            if token.upper().startswith("DOID:") and mondo_id not in mondo_to_doid:
                mondo_to_doid[mondo_id] = "DOID_" + token.split(":", 1)[1].strip()
            elif token.upper().startswith("ORPHANET:") and mondo_id not in mondo_to_orphanet:
                mondo_to_orphanet[mondo_id] = "Orphanet_" + token.split(":", 1)[1].strip()
            elif token.upper().startswith("HP:") and mondo_id not in mondo_to_hp:
                mondo_to_hp[mondo_id] = "HP_" + token.split(":", 1)[1].strip()

    print(f"Built MONDO->DOID map: {len(mondo_to_doid)} entries")
    print(f"Built MONDO->Orphanet map: {len(mondo_to_orphanet)} entries")
    print(f"Built MONDO->HP map: {len(mondo_to_hp)} entries")
    return mondo_to_doid, mondo_to_orphanet, mondo_to_hp


# Vocabularies that are already directly usable -- no translation needed,
# just normalise the separator to underscore convention.
_ALREADY_USABLE_PREFIXES = ("DOID", "ORPHANET", "ORPHA", "HP")


def resolve_disease_id(raw_id: str, mondo_to_doid: dict, mondo_to_orphanet: dict, mondo_to_hp: dict,
                        efo_to_mondo: dict = None, umls_to_mondo: dict = None):
    """
    Resolve a disease id from ANY of the vocabularies that show up in
    "final normalized disease id" (MONDO, DOID, Orphanet, HP, EFO, UMLS...):

      - Already DOID/Orphanet/HP -> pass through unchanged (just normalised).
      - MONDO -> translate via crossreferences, preferring DOID, then
        Orphanet, then HP.
      - EFO/UMLS -> if efo_to_mondo/umls_to_mondo maps are provided (only
        available when using build_mondo_crossref_from_obo.py's full
        ontology load, not the plain DiseasesList.csv path), reverse-map to
        the corresponding MONDO id first, then chain through the normal
        MONDO resolution above.
      - Anything else -> no translation source available.

    Returns (translated_id, status) where status is one of:
      "direct", "resolved", "unresolved", "unsupported"
    """
    if not isinstance(raw_id, str) or not raw_id.strip():
        return None, "unsupported"

    raw_id = raw_id.strip()
    prefix = raw_id.split(":", 1)[0].split("_", 1)[0].upper()

    if prefix in _ALREADY_USABLE_PREFIXES:
        return _to_underscore(raw_id), "direct"

    if prefix == "MONDO":
        if raw_id in mondo_to_doid:
            return mondo_to_doid[raw_id], "resolved"
        if raw_id in mondo_to_orphanet:
            return mondo_to_orphanet[raw_id], "resolved"
        if raw_id in mondo_to_hp:
            return mondo_to_hp[raw_id], "resolved"
        return None, "unresolved"

    if prefix == "EFO" and efo_to_mondo:
        mondo_id = efo_to_mondo.get(raw_id)
        if mondo_id:
            translated, status = resolve_disease_id(
                mondo_id, mondo_to_doid, mondo_to_orphanet, mondo_to_hp, efo_to_mondo, umls_to_mondo)
            return translated, ("resolved" if status in ("resolved", "direct") else "unresolved")
        return None, "unresolved"

    if prefix == "UMLS" and umls_to_mondo:
        mondo_id = umls_to_mondo.get(raw_id)
        if mondo_id:
            translated, status = resolve_disease_id(
                mondo_id, mondo_to_doid, mondo_to_orphanet, mondo_to_hp, efo_to_mondo, umls_to_mondo)
            return translated, ("resolved" if status in ("resolved", "direct") else "unresolved")
        return None, "unresolved"

    return None, "unsupported"


def build_pair_csv(source_csv: str, mondo_to_doid: dict, mondo_to_orphanet: dict, mondo_to_hp: dict,
                    output_dir: Path, out_name: str, efo_to_mondo: dict = None, umls_to_mondo: dict = None):
    df = pd.read_csv(source_csv, dtype=str, keep_default_na=False)

    required = {"final normalized drug id", "final normalized disease id",
                "final normalized drug label", "final normalized disease label"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{source_csv} is missing required column(s): {missing}")

    # {(drug_id, disease_id): (drug_label, disease_label)}
    rows = {}
    status_counts = {"direct": 0, "resolved": 0, "unresolved": 0, "unsupported": 0}
    skipped_empty = 0
    total_rows = 0

    for _, row in df.iterrows():
        total_rows += 1
        drug_id = row["final normalized drug id"].strip()
        disease_id_raw = row["final normalized disease id"].strip()
        drug_label = row["final normalized drug label"].strip()
        disease_label = row["final normalized disease label"].strip()

        if not drug_id or not disease_id_raw:
            skipped_empty += 1
            continue

        disease_id_out, status = resolve_disease_id(
            disease_id_raw, mondo_to_doid, mondo_to_orphanet, mondo_to_hp, efo_to_mondo, umls_to_mondo)
        status_counts[status] += 1
        if disease_id_out is None:
            continue  # unresolved MONDO/EFO/UMLS or unsupported vocabulary -- drop

        drug_id_out = _to_underscore(drug_id)
        key = (drug_id_out, disease_id_out)
        rows.setdefault(key, (drug_label or drug_id_out, disease_label or disease_id_out))

    # Plain headerless pairs (drugs_similarity.py / disease_similarity.py convention)
    plain_path = output_dir / f"{out_name}.csv"
    with open(plain_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerows(sorted(rows.keys()))

    # Labeled variant, using labels already present in the source CSV --
    # no extra API/ontology lookup needed
    labeled_path = output_dir / f"{out_name}_labeled.csv"
    with open(labeled_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["drug", "disease", "drug_label", "disease_label"])
        for (drug_id, disease_id), (drug_label, disease_label) in sorted(rows.items()):
            writer.writerow([drug_id, disease_id, drug_label, disease_label])

    print(f"{Path(source_csv).name} -> {plain_path.name} / {labeled_path.name}")
    print(f"  {total_rows} source row(s) -> {len(rows)} unique pair(s) written")
    print(f"  {skipped_empty} row(s) skipped (missing drug or disease id)")
    print(f"  {status_counts['direct']} row(s) already in a usable vocabulary (DOID/Orphanet/HP) -- kept as-is")
    print(f"  {status_counts['resolved']} row(s) MONDO/EFO/UMLS -> DOID/Orphanet/HP translated successfully")
    print(f"  {status_counts['unresolved']} row(s) DROPPED -- no crossreference found")
    print(f"  {status_counts['unsupported']} row(s) DROPPED -- vocabulary not MONDO/DOID/Orphanet/HP"
          + ("/EFO/UMLS" if efo_to_mondo or umls_to_mondo else "")
          + " with no translation source available")

    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--indications-csv", required=True)
    parser.add_argument("--contraindications-csv", required=True)
    parser.add_argument("--diseases-csv", default=None,
                         help="MONDO term list CSV with a crossreferences column "
                              "(e.g. DiseasesList.csv). Optional if --mondo-obo is given.")
    parser.add_argument("--mondo-obo", nargs="?", const="__DOWNLOAD__", default=None,
                         help="Use the full MONDO ontology instead of/in addition to "
                              "--diseases-csv: pass a local mondo.obo path, or give the "
                              "flag with no value to download the latest release. More "
                              "complete crossreferences, and also enables resolving "
                              "EFO:/UMLS: disease ids (not possible via --diseases-csv alone).")
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    if not args.diseases_csv and not args.mondo_obo:
        parser.error("Need at least one of --diseases-csv or --mondo-obo")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    mondo_to_doid, mondo_to_orphanet, mondo_to_hp = {}, {}, {}
    efo_to_mondo, umls_to_mondo = {}, {}

    if args.diseases_csv:
        print("Loading MONDO crossreference maps from DiseasesList.csv...")
        mondo_to_doid, mondo_to_orphanet, mondo_to_hp = build_mondo_crossref_maps(args.diseases_csv)

    if args.mondo_obo:
        if build_mondo_maps is None:
            parser.error("--mondo-obo requires build_mondo_crossref_from_obo.py to be "
                         "alongside this script, and the 'pronto' package installed")
        obo_source = None if args.mondo_obo == "__DOWNLOAD__" else args.mondo_obo
        obo_maps = build_mondo_maps(obo_source)
        # Ontology-derived crossrefs are more complete -- let them fill in/override
        # anything the CSV had, rather than the other way round.
        mondo_to_doid.update(obo_maps["mondo_to_doid"])
        mondo_to_orphanet.update(obo_maps["mondo_to_orphanet"])
        mondo_to_hp.update(obo_maps["mondo_to_hp"])
        efo_to_mondo = obo_maps["efo_to_mondo"]
        umls_to_mondo = obo_maps["umls_to_mondo"]

    print("\nBuilding indicated.csv / indicated_labeled.csv...")
    build_pair_csv(args.indications_csv, mondo_to_doid, mondo_to_orphanet, mondo_to_hp,
                    output_dir, "indicated", efo_to_mondo, umls_to_mondo)

    print("\nBuilding contraindicated.csv / contraindicated_labeled.csv...")
    build_pair_csv(args.contraindications_csv, mondo_to_doid, mondo_to_orphanet, mondo_to_hp,
                    output_dir, "contraindicated", efo_to_mondo, umls_to_mondo)

    print("\nDone.")


if __name__ == "__main__":
    main()