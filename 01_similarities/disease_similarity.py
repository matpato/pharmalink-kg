###############################################################################
#                                                                             #
# @file: disease_similarity.py                                                #
# @description: Computes pairwise disease-disease similarity using            #
#               ontological semantic similarity on the Disease Ontology (DO). #
#                                                                             #
#               Method: Jaccard coefficient on shared ancestors in the DO     #
#               hierarchy (superclasses). Two diseases are similar if they    #
#               share many common ancestor terms relative to their total      #
#               ancestor sets. This is equivalent to the Resnik-family        #
#               of ontology-based semantic similarity measures and requires   #
#               only the DO OBO file -- no gene database or API needed.       #
#                                                                             #
#               Jaccard(D1, D2) = |ancestors(D1) n ancestors(D2)|            #
#                                 ------------------------------              #
#                                 |ancestors(D1) u ancestors(D2)|            #
#                                                                             #
# @source:  Disease Ontology (DO), CC0 license                                #
#           https://disease-ontology.org                                     #
#           OBO file: DiseaseOntology/HumanDiseaseOntology on GitHub         #
#                                                                             #
# @output:  disease_similar.csv - two columns, no header: diseaseA, diseaseB #
#           Similarity is symmetric - both directions are written.            #
#                                                                             #
# @usage:   python3 disease_similarity.py                                     #
#             --indicated-csv       /data/indicated.csv                       #
#             --contraindicated-csv /data/contraindicated.csv                 #
#             --output-dir          /data                                     #
#             [--threshold          0.5]                                      #
#             [--obo-url            <url>]                                    #
#             [--obo-file           /data/doid.obo]                          #
#                                                                             #
###############################################################################

from __future__ import annotations

import argparse
import csv
import io
import itertools
import urllib.request
from pathlib import Path

import pandas as pd

OBO_URL = (
    "https://raw.githubusercontent.com/DiseaseOntology/"
    "HumanDiseaseOntology/main/src/ontology/doid.obo"
)
ORDO_URL = (
    "https://www.orphadata.com/data/ontologies/ordo/last_version/ordo_orphanet.owl"
)
MONDO_URL = (
    "http://purl.obolibrary.org/obo/mondo.obo"
)
HP_URL = (
    "http://purl.obolibrary.org/obo/hp.obo"
)
DEFAULT_THRESH = 0.70    # ancestor Jaccard -- 0.5 is conservative, use 0.3 for more pairs

ROOT_TERMS = {
    "DOID:4", "DOID_4", # Disease
    "Orphanet_377788",  # "Disease"
    "Orphanet_377789",  # "Malformation syndrome"
    "Orphanet_377790",  # "Biological anomaly"
    "Orphanet_377791",  # "Morphological anomaly"
    "Orphanet_377792",  # "Clinical syndrome"
    "Orphanet_377793",  # "Particular clinical situation in a disease or syndrome"
}

import subprocess, sys

def _ensure_pronto():
    try:
        import pronto
    except ImportError:
        print("Installing pronto...")
        subprocess.check_call([
            sys.executable, "-m", "pip", "install", "pronto",
            "--break-system-packages", "-q"
        ])
        import pronto

_ensure_pronto()

# ---------------------------------------------------------------------------- #
# 1. Parse arguments
# ---------------------------------------------------------------------------- #

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compute disease-disease similarity via DO semantic similarity."
    )
    parser.add_argument("--indicated-csv",       required=True)
    parser.add_argument("--contraindicated-csv", required=True)
    parser.add_argument("--output-dir",          required=True)
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESH,
                        help=f"Ancestor Jaccard threshold (default {DEFAULT_THRESH}). "
                             "Use 0.3 for more pairs, 0.7 for only very close diseases.")
    parser.add_argument("--obo-url", default=OBO_URL,
                        help="URL to the DO OBO file - change to use a different release.")
    parser.add_argument("--obo-file", default=None,
                        help="Path to a cached doid.obo - skips download if provided.")
    parser.add_argument(
        "--ordo_file", type=str, default=None,
        help="Path to a local cached ORDO OWL file (skips download if present)."
    )
    parser.add_argument(
        "--ordo_url", type=str, default=ORDO_URL,
        help="URL to download the Orphanet Rare Disease Ontology file from."
    )
    parser.add_argument(
        "--mondo-file", type=str, default=None,
        help="Path to a local cached mondo.owl/mondo.obo (skips download if present)."
    )
    parser.add_argument(
        "--mondo-url", type=str,
        default=MONDO_URL,
        help="URL to download the MONDO ontology from, if --mondo-file isn't given."
    )
    parser.add_argument(
        "--hp-file", type=str, default=None,
        help="Path to a local cached hp.obo/hp.owl (skips download if present)."
    )
    parser.add_argument(
        "--hp-url", type=str,
        default=HP_URL,
        help="URL to download the Human Phenotype Ontology from, if --hp-file isn't given."
    )
    return parser.parse_args()


# ---------------------------------------------------------------------------- #
# 2. Load disease IDs from pipeline CSVs
# ---------------------------------------------------------------------------- #

def _read_csv_auto(path: str) -> pd.DataFrame:
    """Read a drug-disease CSV; drop relation column if present."""
    df = pd.read_csv(path, header=0)
    if df.shape[1] == 3:
        df = df.iloc[:, [0, 2]]
    df.columns = ["drug", "disease"]
    return df


def load_disease_ids(indicated_csv: str, contraindicated_csv: str) -> set[str]:
    ind_df    = _read_csv_auto(indicated_csv)
    contra_df = _read_csv_auto(contraindicated_csv)
    ids = set(ind_df["disease"].astype(str)) | set(contra_df["disease"].astype(str))

    def is_valid(d: str) -> bool:
        if not d or d in ROOT_TERMS:
            return False
        stripped = (
            d.replace("DOID_", "").replace("DOID:", "")
             .replace("Orphanet_", "").replace("ORPHA:", "")
             .strip()
        )
        return bool(stripped)

    ids = {d for d in ids if is_valid(d)}
    print(f"Unique disease IDs in your dataset: {len(ids)}")
    print(f"  Sample: {list(ids)[:5]}")
    return ids


# ---------------------------------------------------------------------------- #
# 3. Load Disease Ontology OBO
# ---------------------------------------------------------------------------- #

def load_obo(obo_file: str | None, obo_url: str):
    """Load the DO OBO file using pronto. Returns a pronto.Ontology."""
    try:
        import pronto
    except ImportError:
        raise ImportError(
            "pronto is required: pip install pronto --break-system-packages"
        )

    if obo_file and Path(obo_file).exists():
        print(f"Using cached OBO file: {obo_file}")
        return pronto.Ontology(obo_file)

    print(f"Downloading Disease Ontology OBO from {obo_url} ...")
    with urllib.request.urlopen(obo_url) as r:
        data = r.read()
    print(f"  {len(data)/1e6:.1f} MB received. Parsing...")
    onto = pronto.Ontology(io.BytesIO(data))
    print(f"  Loaded {len(onto)} terms.")
    return onto


# ---------------------------------------------------------------------------- #
# 4. Build ancestor sets per disease
# ---------------------------------------------------------------------------- #

def normalise(raw_id: str) -> str:
    """Existing DO normalisation -- e.g. DOID_2018 -> DOID:2018."""
    if raw_id.upper().startswith("DOID"):
        return raw_id.replace("DOID_", "DOID:") if "DOID_" in raw_id else raw_id
    raise ValueError(f"normalise() called on non-DOID id: {raw_id}")


def normalise_ordo(raw_id: str) -> str:
    """
    ORDO terms in this pronto build are keyed by full IRI
    (e.g. 'http://www.orpha.net/ORDO/Orphanet_98715'), unlike DO's
    bare CURIE keys -- so normalisation here means constructing that IRI.
    """
    if raw_id.startswith("http://www.orpha.net/ORDO/"):
        return raw_id  # already full IRI
    if raw_id.startswith("Orphanet_"):
        return f"http://www.orpha.net/ORDO/{raw_id}"
    if raw_id.upper().startswith("ORPHA:"):
        num = raw_id.split(":", 1)[1]
        return f"http://www.orpha.net/ORDO/Orphanet_{num}"
    raise ValueError(f"normalise_ordo() called on non-Orphanet id: {raw_id}")


def normalise_mondo(raw_id: str) -> str:
    """MONDO_0017545 -> MONDO:0017545 -- pronto's MONDO terms (loaded from
    either .obo or .owl) are keyed by plain colon-CURIE, not a
    reconstructed IRI the way ORDO's OWL terms are (confirmed against a
    real mondo.owl load: category_class values like 'MONDO:0017545'
    matched directly as dict keys, no IRI construction needed)."""
    if raw_id.upper().startswith("MONDO"):
        return raw_id.replace("MONDO_", "MONDO:") if "MONDO_" in raw_id else raw_id
    raise ValueError(f"normalise_mondo() called on non-MONDO id: {raw_id}")


def normalise_hp(raw_id: str) -> str:
    """HP_0001681 -> HP:0001681 -- same plain colon-CURIE convention as
    DOID/MONDO (HP is standard OBO Foundry format, no IRI reconstruction
    needed)."""
    if raw_id.upper().startswith("HP"):
        return raw_id.replace("HP_", "HP:") if "HP_" in raw_id else raw_id
    raise ValueError(f"normalise_hp() called on non-HP id: {raw_id}")


_NORMALISERS = {
    "DO": normalise,
    "ORDO": normalise_ordo,
    "MONDO": normalise_mondo,
    "HP": normalise_hp,
}


def build_ancestor_sets(
    onto,
    target_diseases: set[str],
    ontology_name: str = "DO",
) -> tuple[dict[str, frozenset], dict[str, str]]:
    """
    For each disease ID in target_diseases that exists in the ontology,
    compute its full ancestor set (including itself).

    ontology_name: "DO" or "ORDO" -- selects the ID-normalisation rule and
    is only used for the summary print, so mixed-ontology runs report
    correctly instead of always saying "found in DO".

    Returns:
        ancestor_sets : {normalised_id -> frozenset of ancestor term IDs}
        original_fmt  : {normalised_id -> original ID from your dataset}
    """
    normalise_fn = _NORMALISERS[ontology_name]

    ancestor_sets: dict[str, frozenset] = {}
    original_fmt:  dict[str, str]       = {}
    not_found = []

    for raw_id in target_diseases:
        try:
            norm = normalise_fn(raw_id)
        except ValueError:
            not_found.append(raw_id)
            continue
        if norm in onto:
            term = onto[norm]
            anc  = frozenset(t.id for t in term.superclasses(with_self=True))
            ancestor_sets[norm] = anc
            original_fmt[norm]  = raw_id
        else:
            not_found.append(raw_id)

    print(f"Diseases found in {ontology_name}: {len(ancestor_sets)} / {len(target_diseases)}")
    if not_found:
        print(f"  Not found ({len(not_found)}): {not_found[:10]}"
              f"{'...' if len(not_found) > 10 else ''}")
    return ancestor_sets, original_fmt


# ---------------------------------------------------------------------------- #
# 5. Compute pairwise semantic similarity
# ---------------------------------------------------------------------------- #

def compute_similarity(
    ancestor_sets: dict[str, frozenset],
    threshold: float,
    original_fmt: dict[str, str],
) -> list[tuple[str, str]]:
    diseases = sorted(ancestor_sets.keys())
    n        = len(diseases)
    total    = n * (n - 1) // 2
    print(f"Computing {total:,} pairwise similarities for {n} diseases...")

    pairs: list[tuple[str, str]] = []
    for d1, d2 in itertools.combinations(diseases, 2):
        a1, a2 = ancestor_sets[d1], ancestor_sets[d2]
        score = len(a1 & a2) / len(a1 | a2)
        if score >= threshold:
            # write back original ID format (DOID_XXXX or DOID:XXXX)
            o1 = original_fmt[d1]
            o2 = original_fmt[d2]
            pairs.append((o1, o2, score))
            pairs.append((o2, o1, score)) 

    print(f"Pairs above Jaccard >= {threshold}: {len(pairs)}")
    return pairs


# ---------------------------------------------------------------------------- #
# 6. Write output
# ---------------------------------------------------------------------------- #

def write_output(pairs, output_dir, original_fmt=None, name_map=None):
    """
    pairs: iterable of (id1, id2, score) using normalised IDs
    original_fmt: {normalised_id -> original ID as it appeared in your dataset}
    name_map: {normalised_id -> ontology term name}
    """
    original_fmt = original_fmt or {}
    name_map = name_map or {}

    rows = []
    for id1, id2, score in pairs:
        rows.append({
            "diseaseA":       original_fmt.get(id1, id1),
            "diseaseB":       original_fmt.get(id2, id2),
            "diseaseA_label": name_map.get(id1, ""),
            "diseaseB_label": name_map.get(id2, ""),
            "score":          score,
        })
    out_df = pd.DataFrame(rows, columns=[
        "diseaseA", "diseaseB", "diseaseA_label", "diseaseB_label", "score"
    ])
    out_path = Path(output_dir) / "disease_similar.csv"
    out_df.to_csv(out_path, index=False)
    print(f"Wrote {len(out_df)} pairs to {out_path}")


def build_name_map(onto, ancestor_ids: dict[str, str]) -> dict[str, str]:
    """
    ancestor_ids: {normalised_id (full IRI or DOID:x) -> original short-form ID}
                  i.e. pass `original_fmt` (or the slice of it for this ontology),
                  not just the normalised keys alone.
    Returns {original_short_form_id -> term name}, matching the ID form
    write_output actually has in `pairs`.
    """
    names = {}
    for norm_id, raw_id in ancestor_ids.items():
        if norm_id in onto:
            term = onto[norm_id]
            names[raw_id] = term.name if term.name else raw_id
    return names

# ---------------------------------------------------------------------------- #
# 7. Main
# ---------------------------------------------------------------------------- #

def main() -> None:
    args       = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    disease_ids               = load_disease_ids(args.indicated_csv, args.contraindicated_csv)
    # onto                    = load_obo(args.obo_file, args.obo_url)
    # ancestor_sets, orig_fmt = build_ancestor_sets(onto, disease_ids)

    do_ids = {d for d in disease_ids if d.upper().startswith("DOID")}
    ordo_ids = {d for d in disease_ids if d.upper().startswith(("ORPHANET", "ORPHA"))}
    mondo_ids = {d for d in disease_ids if d.upper().startswith("MONDO")}
    hp_ids = {d for d in disease_ids if d.upper().startswith("HP")}

    ancestor_sets, orig_fmt = {}, {}
    name_map = {}
    if do_ids:
        do_onto = load_obo(args.obo_file, args.obo_url)
        a, f = build_ancestor_sets(do_onto, do_ids, ontology_name="DO")
        ancestor_sets.update(a); orig_fmt.update(f)
        # name_map.update(build_name_map(do_onto, set(ancestor_sets) & {normalise(d) for d in do_ids}))
        name_map.update(build_name_map(do_onto, f))

    if ordo_ids:
        ordo_onto = load_obo(args.ordo_file, args.ordo_url)
        # term = ordo_onto["http://www.orpha.net/ORDO/Orphanet_98715"]
        # print(repr(term.name))
        # exit()
        a, f = build_ancestor_sets(ordo_onto, ordo_ids, ontology_name="ORDO")
        ancestor_sets.update(a); orig_fmt.update(f)
        # name_map.update(build_name_map(ordo_onto, set(ancestor_sets) & {normalise_ordo(d) for d in ordo_ids}))
        name_map.update(build_name_map(ordo_onto, f))
        # print(f"name_map size: {len(name_map)}")
        # print(f"Orphanet_98715 in name_map: {'http://www.orpha.net/ORDO/Orphanet_98715' in name_map}")
        # print(f"Sample: {list(name_map.items())[:3]}")
        # exit()

        # Sanity
        sample_ids = [t.id for i, t in enumerate(ordo_onto.terms()) if i < 5]
        print(sample_ids)

    if mondo_ids:
        # Any disease id that reached here as a bare MONDO_xxxx has one --
        # build_medic_csv.py's "kept_as_mondo" fallback, or any other
        # source that couldn't translate MONDO -> DOID/Orphanet/HP.
        # load_obo() works unchanged for MONDO -- pronto auto-detects
        # .obo vs .owl, so the same loader works for any of the three
        # ontologies, just pointed at a different file/URL.
        mondo_onto = load_obo(args.mondo_file, args.mondo_url)
        a, f = build_ancestor_sets(mondo_onto, mondo_ids, ontology_name="MONDO")
        ancestor_sets.update(a); orig_fmt.update(f)
        name_map.update(build_name_map(mondo_onto, f))

    if hp_ids:
        # HP (Human Phenotype Ontology) -- same OBO Foundry format as
        # DOID/MONDO, so load_obo()/build_ancestor_sets() work unchanged.
        hp_onto = load_obo(args.hp_file, args.hp_url)
        a, f = build_ancestor_sets(hp_onto, hp_ids, ontology_name="HP")
        ancestor_sets.update(a); orig_fmt.update(f)
        name_map.update(build_name_map(hp_onto, f))

    if len(ancestor_sets) < 2:
        print(
            "WARNING: fewer than 2 diseases matched in the Disease Ontology.\n"
            "Check that your disease IDs use DOID format (DOID:XXXX or DOID_XXXX).\n"
            "An empty disease_similar.csv will be written."
        )
        write_output([], output_dir)
        return

    pairs = compute_similarity(ancestor_sets, args.threshold, orig_fmt)
    write_output(pairs, output_dir, orig_fmt, name_map)
    print("Done.")


if __name__ == "__main__":
    main()