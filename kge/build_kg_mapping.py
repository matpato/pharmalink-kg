###############################################################################
#                                                                             #
# @file: build_kg_mapping.py                                                 #
# @description: Third mapping step -- adds human-readable labels to the raw  #
#               indicated/contraindicated triples, and concatenates all four #
#               relations (CtD, CcD, CrC, DrD) into one kg_full.csv.         #
#                                                                             #
#               Deliberately reuses the label-resolution code already        #
#               written for the two similarity scripts instead of            #
#               duplicating it:                                              #
#                 - drug labels    -> drugs_similarity._resolve_labels       #
#                                     (ChEBI API / DrugBank vocab fallback)  #
#                 - disease labels -> disease_similarity.build_name_map      #
#                                     (DO / ORDO ontology term names)        #
#                                                                             #
# @outputs:                                                                  #
#   triples_indicated_labeled.csv        drug_id,disease_id,drug_label,      #
#                                         disease_label                      #
#   triples_contraindicated_labeled.csv  (same columns)                     #
#   kg_full.csv                          drug_id,disease_id,drug_label,     #
#                                         disease_label,relation             #
#                                         relation in {CtD, CcD, CrC, DrD}   #
#                                                                             #
#   NOTE on kg_full.csv: for CrC rows both id/label columns hold DRUGS       #
#   (drugsA -> drug_id, drugsB -> disease_id -- just reused column names,    #
#   not a real drug/disease pair), and for DrD rows both columns hold        #
#   DISEASES. This mirrors what kg_recommender.py / extend_kg.py already     #
#   consume (they read head/tail generically), but don't be misled by the   #
#   column names when reading CrC/DrD rows directly.                        #
#                                                                             #
# @usage:                                                                    #
#   python3 build_kg_mapping.py \                                          #
#     --indicated-csv       /data/indicated.csv \                          #
#     --contraindicated-csv /data/contraindicated.csv \                    #
#     --drug-similar-csv    /data/drug_similar.csv \                       #
#     --disease-similar-csv /data/disease_similar.csv \                    #
#     --output-dir          /data \                                        #
#     [--drugbank-vocab-csv /data/drugbank_vocab.csv] \                    #
#     [--obo-file /data/doid.obo] [--ordo-file /data/ordo.owl]             #
#                                                                             #
###############################################################################

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import pandas as pd

# --- reuse existing scripts from similarities/ --------------------------- #
# similarities isn't mounted alongside this file (only 05_ids is, per the
# docker run command), so it has to be resolved separately. SIMILARITIES_DIR
# lets the caller point at wherever it's actually mounted; the default assumes
# it's mounted as a sibling of this script's own directory inside the
# container (e.g. -v $PHARMALINK/similarities:/opt/airflow/dags/similarities
# alongside -v $PHARMALINK/05_ids:/opt/airflow/dags/ids).

_SIMILARITIES_DIR = os.environ.get(
    "SIMILARITIES_DIR",
    str(Path(__file__).resolve().parent.parent / "similarities"),
)
if not Path(_SIMILARITIES_DIR).is_dir():
    raise ModuleNotFoundError(
        f"Can't find drugs_similarity.py / disease_similarity.py -- "
        f"SIMILARITIES_DIR resolved to '{_SIMILARITIES_DIR}', which doesn't exist "
        f"in this container. Mount similarities and/or set the SIMILARITIES_DIR "
        f"env var (-e SIMILARITIES_DIR=/opt/airflow/dags/similarities) to match."
    )
if _SIMILARITIES_DIR not in sys.path:
    sys.path.insert(0, _SIMILARITIES_DIR)

from drugs_similarity import (
    _normalise_drug_id,
    _resolve_labels as _resolve_drug_labels,
    load_drugbank_data,
)
from disease_similarity import (
    OBO_URL,
    ORDO_URL,
    ROOT_TERMS,
    load_obo,
    build_ancestor_sets,
    build_name_map,
)

RELATION_CODES = {
    "indicated": "CtD",         # Compound--treats--Disease
    "contraindicated": "CcD",   # Compound--causes--Disease
    "drug_similar": "CrC",      # Compound--resembles--Compound
    "disease_similar": "DrD",   # Disease--resembles--Disease
}

LABELED_COLUMNS = ["drug_id", "disease_id", "drug_label", "disease_label"]
KG_FULL_COLUMNS = LABELED_COLUMNS + ["relation"]

# Known non-therapeutic ChEBI compounds that MedJsonify's extraction has
# linked into the drug column -- water, urea, and other common solvents/
# metabolites/lab analytes mentioned in clinical text get misidentified
# as "the drug given" rather than recognized as not-a-treatment. Unlike
# ROOT_TERMS (disease-side ontology placeholders), these are specific,
# valid ChEBI entries -- the problem isn't a failed ID, it's a wrong
# category for an otherwise-real entity.
NON_DRUG_IDS = {
    # "CHEBI:15377", "CHEBI_15377", # water
    # "CHEBI:16199", "CHEBI_16199", # urea
    # "CHEBI:16134", "CHEBI_16134", # ammonia,syndrome
    # add more here as they're found 
}

# Disease terms too generic to be a useful recommendation target -- valid
# DOID/Orphanet entities (not root-node artifacts, see ROOT_TERMS), but
# broad categories rather than specific diagnoses. Found via keyword-pattern
# discovery over id_to_name.csv; not exhaustive -- see the depth-from-root
# approach in [session notes / wherever you're tracking this] for a more
# systematic follow-up.
GENERIC_DISEASE_IDS = {
    # "DOID:162", "DOID_162", # cancer
    # "DOID:225", "DOID_225", # syndrome
    # "Orphanet:557493", "Orphanet_557493", # disorder
    # add more here as confirmed from the discovery query
}

# --------------------------------------------------------------------------- #
# 1. Read raw (drug, disease) pair CSVs
# --------------------------------------------------------------------------- #
def _read_similarity_csv_flex(path: str, id_a: str, id_b: str) -> pd.DataFrame:
    """
    Read a drug_similar/disease_similar CSV, auto-detecting whether a
    header row is present (same digit-based sniff used elsewhere in this
    pipeline), and normalizing the first two columns to id_a/id_b.
    Extra columns (labels, tanimoto, morgan, score) are kept as-is if
    present, under their original names.
    """
    peek = pd.read_csv(path, nrows=1, header=None)
    first_cell = str(peek.iloc[0, 0])
    has_header = not any(c.isdigit() for c in first_cell)

    df = pd.read_csv(path, header=0 if has_header else None)
    if not has_header:
        # name only the first two columns; leave any extras auto-numbered
        # (0,1,2,3,4,5) since we don't know their original names without a header
        cols = list(df.columns)
        cols[0], cols[1] = id_a, id_b
        df.columns = cols
    else:
        df = df.rename(columns={df.columns[0]: id_a, df.columns[1]: id_b})

    return df


def _read_pair_csv(path: str) -> pd.DataFrame:
    """
    Drops any row whose disease_id is a Disease Ontology / Orphanet root term
    (see ROOT_TERMS) -- e.g. DOID:4, which just means "disease" and signals
    a failed normalisation rather than a real entity.

    Also drops any row whose drug_id is a known non-therapeutic compound
    (see NON_DRUG_IDS) -- e.g. water, urea -- a distinct extraction failure
    on the drug side: the ID resolves fine, but the entity was never a
    treatment.
    """
    df = pd.read_csv(path, header=None)
    first_cell = str(df.iloc[0, 0])
    if not any(c.isdigit() for c in first_cell):
        df = df.iloc[1:].reset_index(drop=True)
    df = df.iloc[:, :2]
    df.columns = ["drug_id", "disease_id"]

    before = len(df)
    df = df[~df["disease_id"].astype(str).isin(ROOT_TERMS)].reset_index(drop=True)
    dropped_root = before - len(df)
    if dropped_root:
        print(f"  {Path(path).name}: dropped {dropped_root} row(s) with a root-term disease id "
              f"(e.g. DOID:4) out of {before}")

    before_nondrug = len(df)
    df = df[~df["drug_id"].astype(str).isin(NON_DRUG_IDS)].reset_index(drop=True)
    dropped_nondrug = before_nondrug - len(df)
    if dropped_nondrug:
        print(f"  {Path(path).name}: dropped {dropped_nondrug} row(s) with a non-drug "
              f"entity id (e.g. water, urea) out of {before_nondrug}")

    before_generic = len(df)
    df = df[~df["disease_id"].astype(str).isin(GENERIC_DISEASE_IDS)].reset_index(drop=True)
    dropped_generic = before_generic - len(df)
    if dropped_generic:
        print(f"  {Path(path).name}: dropped {dropped_generic} row(s) with an overly-generic "
            f"disease id (e.g. cancer) out of {before_generic}")

    return df


def remove_root_terms(
    df: pd.DataFrame,
    id_col: str,
    root_terms: set[str] = ROOT_TERMS,
) -> pd.DataFrame:
    """
    Drop any row whose id_col value is a known ontology root/placeholder
    node (see ROOT_TERMS) -- these denote generic concepts like "disease"
    or "malformation syndrome", not real mappings, and their presence in
    extracted triples signals a failed normalisation upstream (see Dataset
    Statistics, sec:dataset_statistics).
    """
    before = len(df)
    filtered = df[~df[id_col].isin(root_terms)].reset_index(drop=True)
    removed = before - len(filtered)
    if removed:
        print(f"Removed {removed} row(s) referencing root term(s) in column '{id_col}'")
    return filtered

# --------------------------------------------------------------------------- #
# 2. Label resolution -- thin wrappers around the existing scripts
# --------------------------------------------------------------------------- #
def resolve_drug_labels(drug_ids: set[str], drugbank_vocab_csv: str | None) -> dict[str, str]:
    """drug_id -> display name, via drugs_similarity._resolve_labels
    (ChEBI REST API for CHEBI: ids, DrugBank vocab for DB ids)."""
    vocab = load_drugbank_data(drugbank_vocab_csv) if drugbank_vocab_csv else None
    normalised = sorted({_normalise_drug_id(str(d)) for d in drug_ids})
    return _resolve_drug_labels(normalised, vocab)


def resolve_disease_labels(
    disease_ids: set[str],
    obo_file: str | None,
    obo_url: str,
    ordo_file: str | None,
    ordo_url: str,
) -> dict[str, str]:
    """disease_id -> ontology term name, via disease_similarity's DO/ORDO
    loading + build_name_map -- same split disease_similarity.main() uses."""
    disease_ids = {str(d) for d in disease_ids}
    do_ids = {d for d in disease_ids if d.upper().startswith("DOID")}
    ordo_ids = {d for d in disease_ids if d.upper().startswith(("ORPHANET", "ORPHA"))}

    name_map: dict[str, str] = {}
    if do_ids:
        do_onto = load_obo(obo_file, obo_url)
        _, orig_fmt = build_ancestor_sets(do_onto, do_ids, ontology_name="DO")
        name_map.update(build_name_map(do_onto, orig_fmt))
    if ordo_ids:
        ordo_onto = load_obo(ordo_file, ordo_url)
        _, orig_fmt = build_ancestor_sets(ordo_onto, ordo_ids, ontology_name="ORDO")
        name_map.update(build_name_map(ordo_onto, orig_fmt))

    # unresolved ids (not found in either ontology) fall back to their own id
    return {d: name_map.get(d, d) for d in disease_ids}


# --------------------------------------------------------------------------- #
# 3. Build the two labeled triples files
# --------------------------------------------------------------------------- #
def build_labeled_triples(
    pairs_df: pd.DataFrame,
    drug_labels: dict[str, str],
    disease_labels: dict[str, str],
) -> pd.DataFrame:
    out = pairs_df.copy()
    out["drug_id"] = out["drug_id"].map(lambda d: _normalise_drug_id(str(d)))
    out["drug_label"] = out["drug_id"].map(lambda d: drug_labels.get(d, d))
    out["disease_label"] = out["disease_id"].map(lambda d: disease_labels.get(str(d), str(d)))
    return out[LABELED_COLUMNS]


# --------------------------------------------------------------------------- #
# 4. Build kg_full.csv -- concatenate all four relations, both directions
#    for the two symmetric similarity relations
# --------------------------------------------------------------------------- #
def _ensure_labels(
    df: pd.DataFrame, id_a: str, id_b: str, label_a: str, label_b: str,
    labels: dict[str, str], normalise=lambda x: str(x),
) -> pd.DataFrame:
    """
    Guarantee df has usable label_a/label_b columns before _symmetrize.

    The two similarity scripts disagree on whether these columns exist:
      - drugs_similarity.py's compute_similar_csv() writes ONLY
        drugsA,drugsB,tanimoto,morgan -- no label columns at all.
      - disease_similarity.py's write_output() DOES write diseaseA_label/
        diseaseB_label, but falls back to "" (empty string) for any id
        write_output's name_map didn't resolve -- so the columns exist but
        aren't guaranteed to be populated.

    Previously _symmetrize assumed label_a/label_b already existed and were
    populated; for drugs that silently no-oped in .rename() (pandas doesn't
    raise on a missing rename key) and only surfaced later as a KeyError on
    LABELED_COLUMNS, and for diseases it would have passed empty strings
    straight through into kg_full.csv without erroring at all.

    Handles both: create the column from `labels` if missing, otherwise
    backfill only the empty/NaN entries from `labels`, falling back to the
    raw id itself as a last resort.
    """
    out = df.copy()
    out[id_a] = out[id_a].map(normalise)
    out[id_b] = out[id_b].map(normalise)

    for id_col, label_col in ((id_a, label_a), (id_b, label_b)):
        if label_col not in out.columns:
            out[label_col] = pd.NA
        missing = out[label_col].isna() | (out[label_col].astype(str).str.strip() == "")
        out.loc[missing, label_col] = out.loc[missing, id_col].map(
            lambda d: labels.get(d, d)
        )
    return out

def _canonicalize_and_expand(df: pd.DataFrame, id_a: str, id_b: str) -> pd.DataFrame:
    pairs = set()
    for a, b in zip(df[id_a], df[id_b]):
        pairs.add((min(str(a), str(b)), max(str(a), str(b))))   # <- collapses dual-direction input automatically
    rows = []
    for a, b in pairs:
        rows.append((a, b))
        rows.append((b, a))
    return pd.DataFrame(rows, columns=[id_a, id_b])


def _symmetrize(df: pd.DataFrame, id_a: str, id_b: str, label_a: str, label_b: str) -> pd.DataFrame:
    """
    drug_similar.csv / disease_similar.csv store one row per unordered pair
    (see the commented-out reverse-direction lines in both source scripts).
    kg_full.csv needs both (h,r,t) and (t,r,h), so add the reverse rows here
    rather than upstream -- keeps the similarity CSVs themselves de-duplicated.

    Deliberately does NOT assume the input has exactly one row per unordered
    pair -- upstream convention has changed at least once, and silently
    double-adding the reverse to an already-symmetric file quietly quadruples
    every edge. Canonicalise to one row per unordered pair first, then
    symmetrize exactly once -- correct regardless of whether the source has
    1 or 2 rows per pair.

    Requires df to already have label_a/label_b columns, fully populated --
    call _ensure_labels() first.
    """
    key = df[[id_a, id_b]].apply(lambda r: tuple(sorted(r)), axis=1)
    df = df.loc[~key.duplicated()].reset_index(drop=True)

    fwd = df.rename(columns={id_a: "drug_id", id_b: "disease_id",
                              label_a: "drug_label", label_b: "disease_label"})
    rev = df.rename(columns={id_b: "drug_id", id_a: "disease_id",
                              label_b: "drug_label", label_a: "disease_label"})
    return pd.concat([fwd, rev], ignore_index=True)[LABELED_COLUMNS]

def _read_pairs_symmetric(path: str) -> list[tuple[str, str]]:
    """
    Undirected pairs -- read regardless of whether the source stores one
    direction or both, dedupe to canonical (A,B) where A <= B, then expand
    to store both (A,B) and (B,A). Callers get a fully symmetric list and
    never need to symmetrize again downstream.
    """
    df = _read_similarity_csv(path)
    seen = set()
    dropped = 0
    for a, b in zip(df.iloc[:, 0], df.iloc[:, 1]):
        a, b = str(a), str(b)
        if a in ROOT_TERMS or b in ROOT_TERMS:
            dropped += 1
            continue
        seen.add((min(a, b), max(a, b)))   # dedupe first, regardless of input direction

    if dropped:
        print(f"  {path}: dropped {dropped} row(s) referencing a root term (e.g. DOID:4)")

    pairs = []
    for a, b in seen:
        pairs.append((a, b))
        pairs.append((b, a))
    return pairs

def build_kg_full(
    indicated_labeled: pd.DataFrame,
    contraindicated_labeled: pd.DataFrame,
    drug_similar_csv: str,
    disease_similar_csv: str,
    drug_labels: dict[str, str],
    disease_labels: dict[str, str],
) -> pd.DataFrame:
    parts = []

    ind = indicated_labeled.copy()
    ind["relation"] = RELATION_CODES["indicated"]
    parts.append(ind)

    contra = contraindicated_labeled.copy()
    contra["relation"] = RELATION_CODES["contraindicated"]
    parts.append(contra)

    drug_sim = _read_similarity_csv_flex(drug_similar_csv, "drugsA", "drugsB")
    if not drug_sim.empty:
        drug_sim = _ensure_labels(
            drug_sim, "drugsA", "drugsB", "drugsA_label", "drugsB_label",
            drug_labels, # normalise=lambda d: _normalise_drug_id(str(d)),
        )
        drug_sim = _symmetrize(drug_sim, "drugsA", "drugsB", "drugsA_label", "drugsB_label")
        drug_sim["relation"] = RELATION_CODES["drug_similar"]
        parts.append(drug_sim)

    disease_sim = _read_similarity_csv_flex(disease_similar_csv, "diseaseA", "diseaseB") 
    if not disease_sim.empty:
        disease_sim = _ensure_labels(
            disease_sim, "diseaseA", "diseaseB", "diseaseA_label", "diseaseB_label",
            disease_labels,
        )
        disease_sim = _symmetrize(disease_sim, "diseaseA", "diseaseB", "diseaseA_label", "diseaseB_label")
        disease_sim["relation"] = RELATION_CODES["disease_similar"]
        parts.append(disease_sim)

    return pd.concat(parts, ignore_index=True)[KG_FULL_COLUMNS]


# --------------------------------------------------------------------------- #
# 5. Main
# --------------------------------------------------------------------------- #
def main() -> None:
    parser = argparse.ArgumentParser(
        description="Add labels to indicated/contraindicated triples and build kg_full.csv"
    )
    parser.add_argument(
        "--dataset-dir", default=None,
        help="Directory containing indicated.csv, contraindicated.csv, drug_similar.csv, "
             "disease_similar.csv (same fixed-filename convention as drugs_similarity.py's "
             "--input-dir / disease_similarity.py's --output-dir). Overridden per-file by "
             "the explicit --*-csv flags below if given.",
    )
    parser.add_argument("--indicated-csv", default=None)
    parser.add_argument("--contraindicated-csv", default=None)
    parser.add_argument("--drug-similar-csv", default=None,
                         help="Output of drugs_similarity.py (drug_similar.csv)")
    parser.add_argument("--disease-similar-csv", default=None,
                         help="Output of disease_similarity.py (disease_similar.csv)")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--drugbank-vocab-csv", default=None)
    parser.add_argument("--obo-file", default=None)
    parser.add_argument("--obo-url", default=OBO_URL)
    parser.add_argument("--ordo-file", default=None)
    parser.add_argument("--ordo-url", default=ORDO_URL)
    args = parser.parse_args()

    # --dataset-dir fills in any of the four input paths that weren't given explicitly
    if args.dataset_dir:
        dataset_dir = Path(args.dataset_dir)
        args.indicated_csv = args.indicated_csv or str(dataset_dir / "indicated.csv")
        args.contraindicated_csv = args.contraindicated_csv or str(dataset_dir / "contraindicated.csv")
        args.drug_similar_csv = args.drug_similar_csv or str(dataset_dir / "drug_similar.csv")
        args.disease_similar_csv = args.disease_similar_csv or str(dataset_dir / "disease_similar.csv")

    missing = [
        name for name, val in [
            ("--indicated-csv", args.indicated_csv),
            ("--contraindicated-csv", args.contraindicated_csv),
            ("--drug-similar-csv", args.drug_similar_csv),
            ("--disease-similar-csv", args.disease_similar_csv),
        ] if not val
    ]
    if missing:
        parser.error(f"Missing required input(s): {', '.join(missing)} "
                      "(pass --dataset-dir, or each flag explicitly)")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    indicated = _read_pair_csv(args.indicated_csv)
    contraindicated = _read_pair_csv(args.contraindicated_csv)

    all_drug_ids = set(indicated["drug_id"]) | set(contraindicated["drug_id"])
    all_disease_ids = set(indicated["disease_id"]) | set(contraindicated["disease_id"])

    # Also resolve labels for ids that ONLY appear in the similarity files --
    # drug_similar.csv / disease_similar.csv can reference drugs/diseases not
    # present in indicated.csv or contraindicated.csv (e.g. two drugs that
    # are structurally similar but neither treats/causes anything in this
    # dataset slice), and build_kg_full needs a label for every id it sees.
    drug_sim_df = _read_similarity_csv_flex(args.drug_similar_csv, "drugsA", "drugsB")
    if not drug_sim_df.empty:
        all_drug_ids |= set(drug_sim_df["drugsA"]) | set(drug_sim_df["drugsB"])

    disease_sim_df = _read_similarity_csv_flex(args.disease_similar_csv, "diseaseA", "diseaseB")
    if not disease_sim_df.empty:
        all_disease_ids |= set(disease_sim_df["diseaseA"]) | set(disease_sim_df["diseaseB"])
    
    print(f"Resolving labels for {len(all_drug_ids)} drugs and {len(all_disease_ids)} diseases...")
    drug_labels = resolve_drug_labels(all_drug_ids, args.drugbank_vocab_csv)
    disease_labels = resolve_disease_labels(
        all_disease_ids, args.obo_file, args.obo_url, args.ordo_file, args.ordo_url
    )

    indicated_labeled = build_labeled_triples(indicated, drug_labels, disease_labels)
    contraindicated_labeled = build_labeled_triples(contraindicated, drug_labels, disease_labels)

    ind_path = output_dir / "triples_indicated_labeled.csv"
    contra_path = output_dir / "triples_contraindicated_labeled.csv"
    indicated_labeled.to_csv(ind_path, index=False)
    contraindicated_labeled.to_csv(contra_path, index=False)
    print(f"Wrote {len(indicated_labeled)} rows -> {ind_path}")
    print(f"Wrote {len(contraindicated_labeled)} rows -> {contra_path}")

    kg_full = build_kg_full(
        indicated_labeled, contraindicated_labeled,
        args.drug_similar_csv, args.disease_similar_csv,
        drug_labels, disease_labels,
    )
    kg_full_path = output_dir / "kg_full.csv"
    kg_full.to_csv(kg_full_path, index=False)
    print(f"Wrote {len(kg_full)} rows -> {kg_full_path}")
    print(kg_full["relation"].value_counts().to_string())


if __name__ == "__main__":
    main()