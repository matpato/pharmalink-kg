"""
build_mondo_crossref_from_obo.py
=================================
Builds MONDO crossreference maps directly from the official MONDO Disease
Ontology (.obo, loaded natively via pronto -- same approach already used
for DOID in ner_simple.py), instead of relying on DiseasesList.csv. This
gives more complete/authoritative crossreferences, and -- as a bonus --
lets EFO/UMLS-labeled disease ids (previously "unsupported" and dropped in
build_indicated_contraindicated.py) get resolved too, by reverse-mapping
them to their MONDO term first, then chaining through to DOID/Orphanet/HP
the normal way.

Usage as a library:
    from build_mondo_crossref_from_obo import build_mondo_maps
    maps = build_mondo_maps()  # downloads from MONDO_URL
    maps = build_mondo_maps("/path/to/local/mondo.obo")  # or use a local copy

Usage standalone (just to inspect coverage):
    python3 build_mondo_crossref_from_obo.py --obo-file mondo.obo
"""
import argparse

import pronto

MONDO_URL = "http://purl.obolibrary.org/obo/mondo.obo"


def build_mondo_maps(obo_path_or_url: str = None) -> dict:
    """
    Returns:
      {
        "mondo_to_doid":     {mondo_id: "DOID_xxxx"},
        "mondo_to_orphanet": {mondo_id: "Orphanet_xxxx"},
        "mondo_to_hp":       {mondo_id: "HP_xxxx"},
        "efo_to_mondo":      {"EFO:xxxx": mondo_id},
        "umls_to_mondo":     {"UMLS:xxxx": mondo_id},
      }
    """
    source = obo_path_or_url or MONDO_URL
    print(f"Loading MONDO from {source} ... (this is a large file, may take a bit)")
    mondo = pronto.Ontology(source)

    mondo_to_doid = {}
    mondo_to_orphanet = {}
    mondo_to_hp = {}
    efo_to_mondo = {}
    umls_to_mondo = {}

    term_count = 0
    for term in mondo.terms():
        term_count += 1
        mondo_id = term.id  # e.g. 'MONDO:0005439'
        if not mondo_id.startswith("MONDO:"):
            continue

        for xref in term.xrefs:
            xref_id = getattr(xref, "id", None)
            if not xref_id or ":" not in xref_id:
                continue
            prefix, _, suffix = xref_id.partition(":")
            prefix_upper = prefix.upper()

            if prefix_upper == "DOID" and mondo_id not in mondo_to_doid:
                mondo_to_doid[mondo_id] = f"DOID_{suffix}"
            elif prefix_upper in ("ORPHANET", "ORPHA") and mondo_id not in mondo_to_orphanet:
                mondo_to_orphanet[mondo_id] = f"Orphanet_{suffix}"
            elif prefix_upper == "HP" and mondo_id not in mondo_to_hp:
                mondo_to_hp[mondo_id] = f"HP_{suffix}"
            elif prefix_upper == "EFO":
                efo_key = f"EFO:{suffix}"
                if efo_key not in efo_to_mondo:
                    efo_to_mondo[efo_key] = mondo_id
            elif prefix_upper == "UMLS":
                umls_key = f"UMLS:{suffix}"
                if umls_key not in umls_to_mondo:
                    umls_to_mondo[umls_key] = mondo_id

    print(f"  MONDO terms scanned: {term_count}")
    print(f"  MONDO->DOID:      {len(mondo_to_doid)} entries")
    print(f"  MONDO->Orphanet:  {len(mondo_to_orphanet)} entries")
    print(f"  MONDO->HP:        {len(mondo_to_hp)} entries")
    print(f"  EFO->MONDO:       {len(efo_to_mondo)} entries")
    print(f"  UMLS->MONDO:      {len(umls_to_mondo)} entries")

    return {
        "mondo_to_doid": mondo_to_doid,
        "mondo_to_orphanet": mondo_to_orphanet,
        "mondo_to_hp": mondo_to_hp,
        "efo_to_mondo": efo_to_mondo,
        "umls_to_mondo": umls_to_mondo,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--obo-file", default=None, help="Local mondo.obo path (skips download)")
    args = parser.parse_args()
    build_mondo_maps(args.obo_file)


if __name__ == "__main__":
    main()