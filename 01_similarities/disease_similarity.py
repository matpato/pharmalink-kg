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
DEFAULT_THRESH = 0.70   # ancestor Jaccard -- 0.5 is conservative, use 0.3 for more pairs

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
    return parser.parse_args()


# ---------------------------------------------------------------------------- #
# 2. Load disease IDs from pipeline CSVs
# ---------------------------------------------------------------------------- #

def _read_csv_auto(path: str) -> pd.DataFrame:
    """Read with or without header; drop relation column if present."""
    peek = pd.read_csv(path, nrows=1, header=None)
    has_header = (
        isinstance(peek.iloc[0, 0], str) and
        not peek.iloc[0, 0].replace("_", "").replace(":", "").isdigit()
    )
    df = pd.read_csv(path, header=0 if has_header else None)
    if df.shape[1] == 3:
        df = df.iloc[:, [0, 2]]
    df.columns = ["drug", "disease"]
    return df


def load_disease_ids(indicated_csv: str, contraindicated_csv: str) -> set[str]:
    ind_df    = _read_csv_auto(indicated_csv)
    contra_df = _read_csv_auto(contraindicated_csv)
    ids = set(ind_df["disease"].astype(str)) | set(contra_df["disease"].astype(str))
    
    # drop empty or malformed IDs
    ids = {d for d in ids if d and d != "DOID_" and d.replace("DOID_","").replace("DOID:","").strip()}
    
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

def normalise(raw: str) -> str:
    """DOID_9352 -> DOID:9352, already DOID:9352 unchanged."""
    return raw.replace("DOID_", "DOID:").strip()


def build_ancestor_sets(
    onto,
    target_diseases: set[str],
) -> tuple[dict[str, frozenset], dict[str, str]]:
    """
    For each disease ID in target_diseases that exists in the ontology,
    compute its full ancestor set (including itself).

    Returns:
        ancestor_sets : {normalised_doid -> frozenset of ancestor term IDs}
        original_fmt  : {normalised_doid -> original ID from your dataset}
    """
    ancestor_sets: dict[str, frozenset] = {}
    original_fmt:  dict[str, str]       = {}
    not_found = []

    for raw_id in target_diseases:
        norm = normalise(raw_id)
        if norm in onto:
            term = onto[norm]
            anc  = frozenset(t.id for t in term.superclasses(with_self=True))
            ancestor_sets[norm] = anc
            original_fmt[norm]  = raw_id
        else:
            not_found.append(raw_id)

    print(f"Diseases found in DO: {len(ancestor_sets)} / {len(target_diseases)}")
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
        j = len(a1 & a2) / len(a1 | a2)
        if j >= threshold:
            # write back original ID format (DOID_XXXX or DOID:XXXX)
            o1 = original_fmt[d1]
            o2 = original_fmt[d2]
            pairs.append((o1, o2))
            pairs.append((o2, o1))

    print(f"Pairs above Jaccard >= {threshold}: {len(pairs)//2}")
    return pairs


# ---------------------------------------------------------------------------- #
# 6. Write output
# ---------------------------------------------------------------------------- #

def write_output(pairs: list[tuple[str, str]], output_dir: Path) -> None:
    out_path = output_dir / "disease_similar.csv"
    with open(out_path, "w", newline="") as f:
        csv.writer(f).writerows(pairs)
    print(f"Written: {out_path}  ({len(pairs)} rows, {len(pairs)//2} unique pairs)")


# ---------------------------------------------------------------------------- #
# 7. Main
# ---------------------------------------------------------------------------- #

def main() -> None:
    args       = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    disease_ids             = load_disease_ids(args.indicated_csv, args.contraindicated_csv)
    onto                    = load_obo(args.obo_file, args.obo_url)
    ancestor_sets, orig_fmt = build_ancestor_sets(onto, disease_ids)

    if len(ancestor_sets) < 2:
        print(
            "WARNING: fewer than 2 diseases matched in the Disease Ontology.\n"
            "Check that your disease IDs use DOID format (DOID:XXXX or DOID_XXXX).\n"
            "An empty disease_similar.csv will be written."
        )
        write_output([], output_dir)
        return

    pairs = compute_similarity(ancestor_sets, args.threshold, orig_fmt)
    write_output(pairs, output_dir)
    print("Done.")


if __name__ == "__main__":
    main()