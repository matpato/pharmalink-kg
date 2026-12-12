"""
Adds drug_name / disease_name columns to every kge_recommendations_*.csv
file. Uses DuckDB throughout instead of loading full CSVs into pandas:

  1. DuckDB scans the whole glob of input files and gets DISTINCT IDs
     directly (out-of-core -- never materializes full files in memory).
  2. Each unique ID is resolved to a name exactly once (local ontology
     or API), producing one small in-memory table (~thousands of rows,
     not the full dataset).
  3. DuckDB re-reads and re-writes each input file with a SQL JOIN
     against that small id->name table, streaming file to file --
     the row-level data never passes through Python at all.

DB##### (DrugBank) IDs: resolved in --mode local if --drugbank-vocab points
to DrugBank's open 'drugbank_vocabulary.csv'; otherwise left as-is (name ==
the ID itself). No public API exists for DrugBank open data, so --mode api
can never resolve these.

Orphanet_##### IDs: resolved in --mode local if --ordo-owl points to a
downloaded ordo.owl (Orphanet Rare Disease Ontology); resolved in --mode api
via EBI OLS4's 'ordo' endpoint. Left as-is if neither is available.

Also writes a standalone id_to_name.csv lookup covering every ID seen.

Local mode (needs doid.owl / chebi.owl on disk, optionally drugbank
vocabulary CSV and/or ordo.owl for full coverage):
    python3 map_ids_to_names.py --mode local \
        --ontology-dir ./ontologies \
        --drugbank-vocab ./ontologies/drugbank_vocabulary.csv \
        --ordo-owl ./ontologies/ordo.owl \
        --input-dir ./output/dataset \
        --output-dir ./output/dataset

API mode (no local files, hits ChEBI + EBI OLS4 REST APIs for CHEBI/DOID/
Orphanet; DrugBank IDs remain unresolved in this mode):
    python3 map_ids_to_names.py --mode api \
        --input-dir ./output/dataset \
        --output-dir ./output/dataset
"""

from __future__ import annotations

import argparse
import ast
import glob
import os
import time

import duckdb
import requests

try:
    import pubchemquery as pcq
except ImportError:
    pcq = None  

CHEBI_COMPOUND_URL = "https://www.ebi.ac.uk/chebi/backend/api/public/compound"
PUBCHEM_PROPERTY_URL = "https://pubchem.ncbi.gov/rest/pug/compound/cid/{cid}/property/Title/JSON"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", required=True, choices=["local", "api"],
                         help="'local' parses doid.owl/chebi.owl from --ontology-dir; "
                              "'api' looks names up via ChEBI + EBI OLS4 REST APIs")
    parser.add_argument("--ontology-dir",
                         help="Directory containing doid.owl and chebi.owl (required for --mode local)")
    parser.add_argument("--drugbank-vocab-csv",
                         help="Path to DrugBank's open 'drugbank_vocabulary.csv' "
                              "(columns include 'DrugBank ID' and 'Common name'). "
                              "Resolves DB##### IDs -- usable in EITHER --mode, since "
                              "no public API exists for DrugBank open data.")
    parser.add_argument("--medic-drug-csv", default=None,
                         help="Path to MEDIC's own drug list CSV (curie, alternate_ids, "
                              "...) -- see build_medic_csv.py's build_medic_drug_map(). "
                              "If given (and --drugbank-vocab-csv is also given), "
                              "PUBCHEM.COMPOUND/PUBCHEM_/CID: ids are resolved via this "
                              "OFFLINE, exact crosswalk (PubChem -> DrugBank id -> "
                              "DrugBank name) before ever falling back to a live "
                              "PubChemQuery lookup. Only covers drugs present in MEDIC's "
                              "own drug list -- IDs it doesn't have still fall through to "
                              "PubChemQuery (if installed) or remain unresolved.")
    parser.add_argument("--orphadata-product1-xml",
                         help=argparse.SUPPRESS)  # deprecated, kept only so old
                                                    # invocations don't hard-fail; unused
    parser.add_argument("--ordo-owl-cache", default="ordo_orphanet.owl",
                         help="Local path to cache ORDO's OWL file (auto-downloaded "
                              "from Orphadata directly if not already present at this "
                              "path). Resolves Orphanet_##### IDs -- usable in EITHER "
                              "--mode, and preferred over the OLS4 'ordo' API lookup "
                              "(kept only as a fallback for IDs somehow still missing "
                              "after this), which was found unreliable. "
                              "Default: 'ordo_orphanet.owl' in the current directory.")
    parser.add_argument("--doid-owl-cache", default="doid.owl",
                         help="Local path to cache doid.owl (auto-downloaded from the "
                              "OBO Foundry directly if not already present at this "
                              "path), same self-caching convention as --ordo-owl-cache. "
                              "Resolves DOID:##### IDs -- usable in EITHER --mode. Point "
                              "this at a persistent path (a mounted volume, not a "
                              "container's own throwaway filesystem) so it only ever "
                              "actually downloads once. Default: 'doid.owl' in the "
                              "current directory.")
    parser.add_argument("--input-dir", required=True,
                         help="Directory containing kge_recommendations_*.csv files "
                              "(columns must include drug, disease)")
    parser.add_argument("--output-dir", required=True,
                         help="Directory to write the name-augmented CSVs and id_to_name.csv")
    parser.add_argument("--pattern", default="kge_recommendations_*.csv",
                         help="Glob pattern (relative to --input-dir) for files to process")
    parser.add_argument("--delay", type=float, default=0.34,
                         help="Seconds between API requests, --mode api only (default: 0.34, ~3 req/s)")
    args = parser.parse_args()
    if args.mode == "local" and not args.ontology_dir:
        parser.error("--ontology-dir is required for --mode local")
    return args


# --------------------------------------------------------------------------
# Local (OWL) -- full dictionaries, ID already the key
# --------------------------------------------------------------------------
def load_id_to_name_local(owl_path: str, prefix: str, id_format: str) -> dict[str, str]:
    """Parse an OWL file and return {id: primary_label}. Returns {} (rather
    than crashing) if owl_path doesn't exist -- e.g. chebi.owl is optional;
    IDs it would have resolved just fall back to the ID itself downstream."""
    from owlready2 import World

    if not os.path.isfile(owl_path):
        print(f"  (skipping {owl_path} -- not found; its IDs will remain unresolved)")
        return {}

    print(f"Parsing {owl_path} ...")
    world = World()
    onto = world.get_ontology(f"file://{owl_path}").load()

    id_to_name: dict[str, str] = {}
    for cls in onto.classes():
        if getattr(cls, "deprecated", False):
            continue
        if prefix not in cls.iri:
            continue
        term_id = id_format.format(cls.iri.split(prefix)[1])
        if getattr(cls, "label", None):
            name = cls.label[0]
            if not name.lower().startswith("obsolete"):
                id_to_name[term_id] = name

    world.close()
    print(f"  {len(id_to_name)} IDs loaded.")
    return id_to_name


def load_drugbank_names_local(vocab_csv_path: str) -> dict[str, str]:
    """
    Parse DrugBank's open 'drugbank_vocabulary.csv' (freely downloadable from
    https://go.drugbank.com/releases/latest#open-data) and return
    {DrugBank ID: Common name}. Expected columns: 'DrugBank ID', 'Common name'
    (column names as published; adjust here if DrugBank changes their header).
    Reads via DuckDB rather than pandas, consistent with the rest of this
    script -- the vocab CSV never gets materialized as a pandas DataFrame.
    """
    print(f"Parsing {vocab_csv_path} ...")
    con = duckdb.connect()
    cols = con.sql(f"SELECT * FROM read_csv_auto('{vocab_csv_path}') LIMIT 0").columns
    id_col = "DrugBank ID" if "DrugBank ID" in cols else cols[0]
    name_col = "Common name" if "Common name" in cols else cols[1]
    rows = con.sql(f"""
        SELECT "{id_col}" AS id, "{name_col}" AS name
        FROM read_csv_auto('{vocab_csv_path}')
    """).fetchall()
    id_to_name = dict(rows)
    print(f"  {len(id_to_name)} DrugBank IDs loaded.")
    return id_to_name


def load_medic_pubchem_to_drugbank(medic_drug_csv: str) -> dict[str, str]:
    """
    Parse MEDIC's own drug list CSV (curie, alternate_ids, ...) and return
    {PubChem id (several formats): DrugBank id}, for every drug whose
    alternate_ids includes both a PUBCHEM.COMPOUND and a DRUGBANK entry.

    This mirrors build_medic_csv.py's build_medic_drug_map(), narrowed to
    just the PubChem->DrugBank direction -- a PubChem id resolved this way
    then gets its actual NAME via drugbank_map (from --drugbank-vocab-csv),
    exactly like any other DB##### id. Fully offline, exact lookup, no API
    call -- see build_medic_csv.py's own docstring for why this crosswalk
    is preferred over name-based guessing where it's available at all.

    `alternate_ids` is a Python-list-literal string (e.g.
    "['UNII:N0A21N6RAU', 'PUBCHEM.COMPOUND:656846', 'DRUGBANK:DB16650']"),
    parsed with ast.literal_eval for the same reason build_medic_csv.py
    does: entries can contain commas inside quoted values, so a hand-rolled
    split would corrupt them.

    Only covers drugs actually present in MEDIC's drug list -- this is a
    specific benchmark vocabulary, not a general PubChem->DrugBank mapping,
    so plenty of PubChem ids in a non-MEDIC dataset will still miss here
    and need to fall through to the live PubChemQuery lookup instead.
    """
    print(f"Parsing {medic_drug_csv} for a PubChem->DrugBank crosswalk...")
    con = duckdb.connect()
    rows = con.sql(f"""
        SELECT curie, alternate_ids FROM read_csv_auto('{medic_drug_csv}')
    """).fetchall()

    pubchem_to_drugbank: dict[str, str] = {}
    for curie, alt_ids_raw in rows:
        try:
            alt_ids = ast.literal_eval(alt_ids_raw) if alt_ids_raw else []
            if not isinstance(alt_ids, list):
                continue
        except (ValueError, SyntaxError):
            continue

        all_ids = {a.strip() for a in alt_ids if a and a.strip()}
        if curie:
            all_ids.add(curie.strip())

        drugbank_id = next(
            (a.split(":", 1)[1].strip() for a in all_ids if a.upper().startswith("DRUGBANK:")),
            None,
        )
        if not drugbank_id:
            continue

        for aid in all_ids:
            if aid.upper().startswith("PUBCHEM.COMPOUND:"):
                numeric = aid.split(":", 1)[1].strip()
                # index every format this pipeline's data has been seen using
                pubchem_to_drugbank[f"PUBCHEM.COMPOUND:{numeric}"] = drugbank_id
                pubchem_to_drugbank[f"PUBCHEM_{numeric}"] = drugbank_id
                pubchem_to_drugbank[f"CID:{numeric}"] = drugbank_id

    print(f"  {len(pubchem_to_drugbank)} PubChem id -> DrugBank id mapping(s) from MEDIC crosswalk.")
    return pubchem_to_drugbank


def load_orphadata_names_local(product1_xml_path: str) -> dict[str, str]:
    """
    DEPRECATED / UNUSED -- kept only as a documented fallback idea.
    Superseded by ensure_ordo_owl() + load_id_to_name_local() below, which
    reuses the already-proven CHEBI/DOID OWL parser against ORDO's OWL
    export directly (same IRI pattern: 'http://www.orpha.net/ORDO/Orphanet_NNNN',
    confirmed via the OBO Foundry registry), rather than guessing at the
    Orphadata product1 XML schema without being able to test it.
    """
    raise NotImplementedError(
        "Superseded -- use ensure_ordo_owl() + load_id_to_name_local() instead."
    )


ORDO_URL = "https://www.orphadata.com/data/ontologies/ordo/last_version/ordo_orphanet.owl"
DOID_URL = "http://purl.obolibrary.org/obo/doid.owl"


def ensure_ordo_owl(cache_path: str) -> str:
    """
    Download ORDO's OWL export to cache_path if it isn't already there, and
    return cache_path. This is the authoritative, current ORDO ontology file
    (same source publishing en_product1, but as OWL rather than XML/JSON),
    hosted directly by Orphadata rather than via the OLS4 mirror -- which
    was found unreliable (short_form lookups 404ing even for confirmed-real
    Orphanet IDs; see e.g. Orphanet_1163, Orphanet_1164).
    """
    if os.path.exists(cache_path):
        print(f"  Using cached {cache_path} (delete it to force a re-download).")
        return cache_path
    print(f"  Downloading {ORDO_URL} -> {cache_path} ...")
    os.makedirs(os.path.dirname(os.path.abspath(cache_path)) or ".", exist_ok=True)
    resp = requests.get(ORDO_URL, timeout=120)
    resp.raise_for_status()
    with open(cache_path, "wb") as f:
        f.write(resp.content)
    print(f"  Downloaded {len(resp.content):,} bytes.")
    return cache_path


def ensure_doid_owl(cache_path: str) -> str:
    """
    Download the Disease Ontology's OWL export to cache_path if it isn't
    already there, and return cache_path -- same self-caching convention as
    ensure_ordo_owl() above, so DOID:##### IDs resolve without needing a
    separate priming step or a pre-supplied --ontology-dir/doid.owl. Point
    --doid-owl-cache at a persistent mounted path (e.g. inside a Docker
    volume) so this only ever actually downloads once.
    """
    if os.path.exists(cache_path):
        print(f"  Using cached {cache_path} (delete it to force a re-download).")
        return cache_path
    print(f"  Downloading {DOID_URL} -> {cache_path} ...")
    os.makedirs(os.path.dirname(os.path.abspath(cache_path)) or ".", exist_ok=True)
    resp = requests.get(DOID_URL, timeout=120)
    resp.raise_for_status()
    with open(cache_path, "wb") as f:
        f.write(resp.content)
    print(f"  Downloaded {len(resp.content):,} bytes.")
    return cache_path


# --------------------------------------------------------------------------
# API -- resolve one ID at a time, by request
# --------------------------------------------------------------------------
def lookup_chebi_name_api(chebi_id: str) -> str | None:
    """
    ChEBI's legacy SOAP-era webservices were retired 1 Sept 2025. This
    uses the current ChEBI 2.0 REST API (bare numeric ID, JSON response).
    """
    numeric_id = chebi_id.split(":")[-1] if ":" in chebi_id else chebi_id
    resp = requests.get(f"{CHEBI_COMPOUND_URL}/{numeric_id}", timeout=10)
    if resp.status_code == 404:
        return None
    resp.raise_for_status()
    data = resp.json()
    return data.get("ascii_name") or data.get("name")


def lookup_pubchem_name_api(pubchem_id: str) -> str | None:
    """
    Fetch the preferred title (e.g. 'Aspirin') for a PubChem compound via
    PUG REST, given an ID like 'PUBCHEM_656846' or 'CID:656846'. There is
    no bulk/local ontology export practical for this (unlike CHEBI/DOID/
    ORDO's OWL files) -- PubChem names are only resolvable via this
    per-ID API call, in either --mode, same as DrugBank's local-CSV-only
    situation is the mirror image of.
    """
    numeric_id = pubchem_id.split("_")[-1] if "_" in pubchem_id else pubchem_id.split(":")[-1]
    resp = requests.get(PUBCHEM_PROPERTY_URL.format(cid=numeric_id), timeout=10)
    if resp.status_code == 404:
        return None
    resp.raise_for_status()
    props = resp.json().get("PropertyTable", {}).get("Properties", [])
    return props[0].get("Title") if props else None


def lookup_doid_name_api(doid: str) -> str | None:
    """
    Fetch the canonical label for a DOID via the EBI OLS4 API.

    Uses the same double-URL-encoded full-IRI lookup pattern as
    lookup_orphanet_name_api() below, rather than the short_form query
    param this used previously -- that form (GET .../doid/terms?short_form=X)
    is the OLS3-era filter style, and against OLS4 it comes back empty even
    for terms that definitely exist (same failure mode independently found
    and fixed for the ORDO lookup in this file; see its docstring). The
    direct-IRI route is the one OLS4's own docs/examples use.
    """
    numeric_id = doid.split(":")[-1] if ":" in doid else doid.replace("DOID_", "")
    iri = f"http://purl.obolibrary.org/obo/DOID_{numeric_id}"
    from urllib.parse import quote
    double_encoded = quote(quote(iri, safe=""), safe="")
    url = f"https://www.ebi.ac.uk/ols4/api/ontologies/doid/terms/{double_encoded}"
    resp = requests.get(url, timeout=10)
    if resp.status_code == 404:
        return None
    resp.raise_for_status()
    data = resp.json()
    if "label" in data:
        return data.get("label")
    terms = data.get("_embedded", {}).get("terms", [])
    return terms[0].get("label") if terms else None


def lookup_orphanet_name_api(orphanet_id: str) -> str | None:
    """
    Fetch the canonical label for an Orphanet ID via EBI OLS4's ORDO
    (Orphanet Rare Disease Ontology) endpoint.

    Uses the double-URL-encoded full-IRI lookup pattern
    (/api/ontologies/{ont}/terms/{double_encoded_iri}) rather than the
    short_form query param -- short_form lookups were found to 404 broadly
    against the live ORDO endpoint during testing (including for IDs
    independently confirmed to exist), which points at an endpoint/index
    mismatch rather than genuinely-missing terms. The double-encoded-IRI
    form is the standard, documented OLS lookup pattern and doesn't depend
    on OLS4 having correctly derived a short_form for this ontology.

    NOTE: this was not fully verified against a live, uncached response in
    the environment this was written in (the fetch tool used to test it
    returned inconsistent/stale results under rate limiting) -- run the
    curl check in the accompanying comment before trusting this at scale.

    curl -s "https://www.ebi.ac.uk/ols4/api/ontologies/ordo/terms/http%253A%252F%252Fwww.orpha.net%252FORDO%252FOrphanet_586" | python3 -m json.tool
    (expect a term whose "label" is "Cystic fibrosis" -- if this 404s or
    returns something else, the IRI prefix or ontology id below is wrong
    and needs adjusting before relying on this function.)
    """
    iri = f"http://www.orpha.net/ORDO/{orphanet_id}"
    from urllib.parse import quote
    double_encoded = quote(quote(iri, safe=""), safe="")
    url = f"https://www.ebi.ac.uk/ols4/api/ontologies/ordo/terms/{double_encoded}"
    resp = requests.get(url, timeout=10)
    if resp.status_code == 404:
        return None
    resp.raise_for_status()
    data = resp.json()
    # single-term responses come back as a bare object; some OLS4 routes
    # wrap results in {"_embedded": {"terms": [...]}} instead -- handle both
    if "label" in data:
        return data.get("label")
    terms = data.get("_embedded", {}).get("terms", [])
    return terms[0].get("label") if terms else None


def lookup_pubchem_name_api(pubchem_id: str) -> str | None:
    """
    Fetch a compound's name from PubChem via the PubChemQuery package, given
    an id like 'PUBCHEM_656846', 'PUBCHEM.COMPOUND:656846', or 'CID:656846'.
    Returns None (not an exception) if PubChemQuery isn't installed, so
    callers degrade the same way a missing local ontology file does.

    pcq.compound(cid) returns a Compound OBJECT, not a name string --
    .Title is the closest match to what CHEBI/DOID/ORDO's lookups already
    return here (a common display name), falling back to .IUPACName if
    .Title isn't populated for a given compound.
    """
    if pcq is None:
        return None
    numeric_id = pubchem_id.split("_")[-1] if "_" in pubchem_id else pubchem_id.split(":")[-1]
    compound = pcq.compound(int(numeric_id))
    return getattr(compound, "Title", None) or getattr(compound, "IUPACName", None)


def build_id_to_name_api(ids: list[str], delay: float) -> dict[str, str]:
    """
    Resolve a list of unique IDs to names, one API call per ID.
    DrugBank (DB#####) and PubChem (PUBCHEM*/CID:) IDs are both skipped
    here entirely -- DrugBank has no public API at all, and PubChem gets a
    dedicated offline-crosswalk-then-API pass in main() instead (see
    load_medic_pubchem_to_drugbank / lookup_pubchem_name_api), so no delay
    is wasted sleeping between calls for IDs this loop can't usefully
    resolve on its own anyway.
    """
    id_to_name: dict[str, str] = {}
    for i, entity_id in enumerate(ids, 1):
        if entity_id.startswith("DB") or entity_id.upper().startswith(("PUBCHEM", "CID:")):
            id_to_name[entity_id] = entity_id
            continue
        name = None
        try:
            if entity_id.startswith("CHEBI:"):
                name = lookup_chebi_name_api(entity_id)
            elif entity_id.startswith("DOID"):
                name = lookup_doid_name_api(entity_id)
            elif entity_id.startswith("Orphanet"):
                name = lookup_orphanet_name_api(entity_id)
        except requests.RequestException as exc:
            print(f"  lookup failed for {entity_id!r}: {exc}")
        id_to_name[entity_id] = name if name else entity_id
        time.sleep(delay)
        if i % 100 == 0:
            print(f"  ...{i}/{len(ids)} resolved")
    return id_to_name


# --------------------------------------------------------------------------
# Driver -- DuckDB handles all the file I/O, Python only ever holds the
# small (unique-ID-sized) id_to_name table.
# --------------------------------------------------------------------------
def main() -> None:
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    input_files = sorted(glob.glob(os.path.join(args.input_dir, args.pattern)))
    if not input_files:
        print(f"No files matched {args.pattern!r} in {args.input_dir}")
        return

    con = duckdb.connect()  # in-memory DuckDB, used purely as a query engine
    glob_path = os.path.join(args.input_dir, args.pattern)

    # -- Distinct IDs across ALL files, computed by DuckDB directly on disk --
    # (never materializes full rows in Python or even in DuckDB's own memory
    # beyond what's needed for the DISTINCT aggregation)
    ids_df = con.sql(f"""
        SELECT DISTINCT id FROM (
            SELECT drug AS id FROM read_csv(
                '{glob_path}', union_by_name=true,
                types={{'contraindicated_score': 'DOUBLE'}}
            )
            UNION
            SELECT disease AS id FROM read_csv(
                '{glob_path}', union_by_name=true,
                types={{'contraindicated_score': 'DOUBLE'}}
            )
        )
    """).df()
    all_ids = ids_df["id"].tolist()
    print(f"{len(input_files)} files, {len(all_ids)} unique drug/disease IDs across all of them.")

    # -- DrugBank names come from a local CSV regardless of --mode, since no
    #    public API for DrugBank open data exists. Loaded once, merged in below. --
    drugbank_map: dict[str, str] = {}
    if args.drugbank_vocab_csv:
        drugbank_map = load_drugbank_names_local(args.drugbank_vocab_csv)
    else:
        print("  --drugbank-vocab-csv not given -- DB##### IDs will remain unresolved.")

    # -- Orphanet names: auto-download ORDO's OWL directly from Orphadata and
    #    parse it with the same proven parser used for CHEBI/DOID, regardless
    #    of --mode. This replaced an OLS4 API lookup that 404'd on IDs
    #    independently confirmed to be real (e.g. Orphanet_1163, Orphanet_1164). --
    print("Resolving Orphanet names via ORDO OWL (auto-downloaded if not cached)...")
    ordo_map: dict[str, str] = {}
    try:
        ordo_path = ensure_ordo_owl(args.ordo_owl_cache)
        ordo_map = load_id_to_name_local(ordo_path, "Orphanet_", "Orphanet_{}")
    except (requests.RequestException, OSError) as exc:
        print(f"  [warning] could not download/parse ORDO OWL ({exc}) -- "
              f"Orphanet_##### IDs will fall back to the OLS4 API lookup "
              f"(unreliable) or remain unresolved.")

    # -- Same self-download-and-cache treatment for DOID as ORDO above, so
    #    DOID:##### IDs resolve without needing a pre-supplied
    #    --ontology-dir/doid.owl. Runs regardless of --mode, same as ORDO --
    #    used as a fallback below, checked after the --ontology-dir copy so
    #    an existing manually-placed doid.owl still takes precedence. --
    print("Resolving DOID names via doid.owl (auto-downloaded if not cached)...")
    doid_auto_map: dict[str, str] = {}
    try:
        doid_path = ensure_doid_owl(args.doid_owl_cache)
        doid_auto_map = load_id_to_name_local(doid_path, "DOID_", "DOID_{}")
    except (requests.RequestException, OSError) as exc:
        print(f"  [warning] could not download/parse doid.owl ({exc}) -- "
              f"DOID:##### IDs will fall back to the OLS4 API lookup or remain unresolved.")

    # -- PubChem names: two-stage, offline-first, regardless of --mode --
    #    same convention as DrugBank/ORDO/DOID above. Stage 1 (free, no
    #    network): MEDIC's own crosswalk maps a PubChem id straight to a
    #    DrugBank id, which drugbank_map (above) can already name. Stage 2
    #    (only for whatever stage 1 missed): a live PubChemQuery call per
    #    remaining PubChem id. There's no bulk/local ontology option for
    #    PubChem at all, so unlike CHEBI/DOID/ORDO this can't self-download
    #    a single cacheable file -- it's necessarily a per-ID cost for
    #    anything not in MEDIC's list. --
    pubchem_map: dict[str, str] = {}
    pubchem_ids = [eid for eid in all_ids if eid.upper().startswith(("PUBCHEM", "CID:"))]
    if pubchem_ids:
        if args.medic_drug_csv and drugbank_map:
            print(f"Resolving {len(pubchem_ids)} PubChem id(s) via the offline MEDIC crosswalk...")
            medic_pubchem_map = load_medic_pubchem_to_drugbank(args.medic_drug_csv)
            for eid in pubchem_ids:
                drugbank_id = medic_pubchem_map.get(eid)
                if drugbank_id and drugbank_id in drugbank_map:
                    pubchem_map[eid] = drugbank_map[drugbank_id]
            print(f"  {len(pubchem_map)}/{len(pubchem_ids)} resolved via MEDIC crosswalk "
                  f"(the rest {'will' if pcq else 'would, if PubChemQuery were installed,'} "
                  f"fall through to a live lookup).")
        remaining = [eid for eid in pubchem_ids if eid not in pubchem_map]
        if remaining and pcq is not None:
            print(f"Resolving {len(remaining)} remaining PubChem id(s) via PubChemQuery...")
            for eid in remaining:
                try:
                    pubchem_map[eid] = lookup_pubchem_name_api(eid) or eid
                except Exception as exc:  # PubChemQuery's own exception types aren't documented
                    print(f"  lookup failed for {eid!r}: {exc}")
                    pubchem_map[eid] = eid
                time.sleep(args.delay)
        elif remaining:
            print(f"  PubChemQuery not installed -- {len(remaining)} PubChem id(s) "
                  f"will remain unresolved (add 'PubChemQuery' to requirements.txt "
                  f"and rebuild the image to enable this fallback).")

    # -- Resolve every unique ID exactly once (small, fits comfortably in memory) --
    if args.mode == "local":
        chebi_map = load_id_to_name_local(
            os.path.join(args.ontology_dir, "chebi.owl"), "CHEBI_", "CHEBI:{}"
        )
        doid_map = load_id_to_name_local(
            os.path.join(args.ontology_dir, "doid.owl"), "DOID_", "DOID_{}"
        )
        id_to_name = {
            eid: chebi_map.get(eid) or doid_map.get(eid)
                 or drugbank_map.get(eid) or ordo_map.get(eid)
                 or doid_auto_map.get(eid) or pubchem_map.get(eid) or eid
            for eid in all_ids
        }
    else:
        # API-resolvable IDs (CHEBI/DOID) still go through the API; DrugBank
        # IDs are skipped by build_id_to_name_api's dispatch (no API exists
        # for them); Orphanet/DOID IDs the API lookup missed get a second
        # chance from ordo_map/doid_auto_map below; PubChem IDs are skipped
        # there too and resolved entirely via pubchem_map above instead.
        print(f"Resolving {len(all_ids)} IDs via API...")
        id_to_name = build_id_to_name_api(sorted(all_ids), args.delay)
        id_to_name = {
            eid: drugbank_map.get(eid) or ordo_map.get(eid) or doid_auto_map.get(eid)
                 or pubchem_map.get(eid) or name
            for eid, name in id_to_name.items()
        }

    # -- Register the small id->name table with DuckDB directly (no pandas
    #    DataFrame in between), then let DuckDB stream each input file
    #    straight to its output file via a JOIN. Row-level recommendation
    #    data never passes through Python at all. --
    con.execute("CREATE TABLE id_map (id VARCHAR, name VARCHAR)")
    con.executemany("INSERT INTO id_map VALUES (?, ?)", sorted(id_to_name.items()))

    for path in input_files:
        out_path = os.path.join(args.output_dir, os.path.basename(path))
        tmp_path = out_path + ".tmp"
        con.sql(f"""
            COPY (
                SELECT
                    r.disease,
                    r.drug,
                    dis.name AS disease_label,
                    d.name AS drug_label,
                    r.* EXCLUDE (disease, drug)
                FROM read_csv_auto('{path}') r
                LEFT JOIN id_map d   ON r.drug = d.id
                LEFT JOIN id_map dis ON r.disease = dis.id
            ) TO '{tmp_path}' (HEADER, DELIMITER ',')
        """)
        os.replace(tmp_path, out_path)  # atomic -- safe even if out_path == path
        row_count = con.sql(f"SELECT COUNT(*) FROM read_csv_auto('{out_path}')").fetchone()[0]
        print(f"  -> {out_path} ({row_count} rows, +disease_label/drug_label)")

    unmapped = sum(1 for eid, name in id_to_name.items() if name == eid)
    lookup_path = os.path.join(args.output_dir, "id_to_name.csv")
    con.sql(f"COPY id_map TO '{lookup_path}' (HEADER, DELIMITER ',')")
    print(f"\nWrote {lookup_path} ({len(id_to_name)} IDs, {unmapped} left unmapped -- likely DB##### DrugBank IDs).")


if __name__ == "__main__":
    main()