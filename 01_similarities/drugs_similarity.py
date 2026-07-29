###############################################################################
#                                                                             #
# @file: drugs_similarity.py                                             #
# @description: Calculate structural similarity between drugs (CHEBI IDs)     #
# @date: June 2026                                                            #
# @version: 1.0                                                               #
#                                                                             #
# (author: Matilde Pato & Carolina Pereira)                                   #
#                                                                             #
# Reads CHEBI IDs from indicated.csv and contraindicated.csv, computes        #
# pairwise Tanimoto + Morgan structural similarity via RDKit/ChEBI SMILES,    #
# filters pairs where |tanimoto| < 0.7, and writes drug_similar.csv.               #
#                                                                             #
#                                                                             #
# 1. Compute drug similarity
# sudo docker exec airflow-webserver python3 /opt/airflow/dags/similarities/drugs_similarity.py \
#  --input-dir  /opt/airflow/input \
#  --output-dir /opt/airflow/input
###############################################################################

import itertools
import logging
import os
import requests
from pathlib import Path

import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import rdMolDescriptors

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')


# ---------------------------------------------------------------------------- #
# Constants
# ---------------------------------------------------------------------------- #

SIMILARITY_THRESHOLD = 0.70   # |tanimoto| < threshold → include in drug_similar.csv
JACCARD_THRESHOLD = 0.3      # lower bar for functional fallback
MIN_INDICATION_SET_SIZE = 2  # drugs with FEWER indications than this are excluded
                              # from the Jaccard fallback entirely (both mitigations
                              # from the sparse-indication false-positive disclosure
                              # collapse into this one threshold: set to 2 to exactly
                              # implement "exclude single-indication drugs"; set higher
                              # for a stricter general minimum-set-size requirement).
                              # Without this, two unrelated drugs that each have only
                              # ONE recorded indication -- and it happens to be the
                              # same one -- score a trivial Jaccard of 1.0 and are
                              # flagged as "similar," even though a single shared
                              # indication is not meaningful evidence of similarity.
CHEBI_API            = "https://www.ebi.ac.uk/chebi/backend/api/public/compound"
PUBCHEM_NAME_API = "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name"
PUBCHEM_XREF_API = "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/xref/RegistryID"

CHEBI_PREFIX = "CHEBI:"

# ---------------------------------------------------------------------------- #
# CSV helpers
# ---------------------------------------------------------------------------- #

def _read_csv_no_header(path: str) -> pd.DataFrame:
    """
    Read a two-column CSV (drug, disease) always returning headerless data.
    If a header row is present it is detected and dropped automatically.
    IDs (CHEBI_10023, DB01069, DOID_0050073) always contain digits;
    header labels (drugs, disease) never do -- reliable discriminator.
    """
    df = pd.read_csv(path, header=None)
    # if the first row looks like a header (no digits in first cell), drop it
    first_cell = str(df.iloc[0, 0])
    if not any(c.isdigit() for c in first_cell):
        df = df.iloc[1:].reset_index(drop=True)
    
    return df

def _normalise_drug_id(drug_id: str) -> str:
    """Normalise CHEBI_10023 -> CHEBI:10023 (underscore -> colon separator)."""
    drug_id = drug_id.strip()
    if drug_id.startswith("CHEBI:"):
        return drug_id.replace(":", "_", 1)
    return drug_id


def _extract_drug_ids(csv_path: str) -> list:
    """Return unique drug IDs from the first column of a drug-disease CSV."""
    df = _read_csv_no_header(csv_path)
    return [_normalise_drug_id(x) for x in df.iloc[:, 0].dropna().unique()]


# ---------------------------------------------------------------------------- #
# RDKit helpers  (adapted from KB)
# ---------------------------------------------------------------------------- #

class _MyFloat:
    """Workaround for rdkit returning floats that don't support subscript."""
    def __init__(self, f):
        self.f = f
    def __getitem__(self, index):
        return self.f

def load_drugbank_data(drugbank_file: str):
    """
    Load and preprocess DrugBank data from a CSV file.

    Args:
        drugbank_file (str): Path to the DrugBank CSV file

    Returns:
        pandas.DataFrame: Preprocessed DrugBank data with standardized columns
    """
    drugbank = pd.read_csv(drugbank_file, encoding='ISO-8859-1')

    expected_columns = ['DrugBank ID', 'Common name', 'Synonyms']
    available_columns = drugbank.columns.tolist()
    missing_columns = [col for col in expected_columns if col not in available_columns]
    if missing_columns:
        raise ValueError(f"Missing expected columns in DrugBank file: {missing_columns}")

    drugbank = drugbank[expected_columns]
    drugbank.rename(columns={
        'DrugBank ID': 'DRUGBANK_ID',
        'Common name': 'GENERIC_NAME',
        'Synonyms': 'SYNONYMS'
    }, inplace=True)

    drugbank['SYNONYMS'] = drugbank['SYNONYMS'].fillna('').str.lower().str.split(r';\s*')
    drugbank['GENERIC_NAME'] = drugbank['GENERIC_NAME'].fillna('').str.lower().str.strip()

    return drugbank

def _load_drugbank_names(vocab_csv_path: str) -> dict[str, str]:
    """
    Parse DrugBank's open 'drugbank_vocabulary.csv' (freely downloadable from
    https://go.drugbank.com/releases/latest#open-data) and return
    {DrugBank ID: Common name}. This file has NO structural data (no SMILES)
    -- it only maps DB##### -> a name, which is then used to query PubChem's
    name-search endpoint (PUBCHEM_NAME_API) as a fallback when the direct
    DB##### -> PubChem xref/RegistryID lookup fails to return SMILES.
    """
    logging.info(f"Loading DrugBank vocabulary from {vocab_csv_path} ...")
    vocab = pd.read_csv(vocab_csv_path)
    id_col = "DrugBank ID" if "DrugBank ID" in vocab.columns else vocab.columns[0]
    name_col = "Common name" if "Common name" in vocab.columns else vocab.columns[1]
    names = dict(zip(vocab[id_col], vocab[name_col]))
    logging.info(f"  {len(names)} DrugBank ID -> name mappings loaded.")
    return names

def _resolve_labels(drug_ids: list, drugbank_vocab: pd.DataFrame | None) -> dict[str, str]:
    """Best-effort id -> display name for IDs that never got a name via
    _fetch_smiles (e.g. failed_ids that only made it into Jaccard fallback)."""
    vocab_lookup = {}
    if drugbank_vocab is not None:
        vocab_lookup = drugbank_vocab.set_index("DRUGBANK_ID").to_dict("index")

    labels = {}
    for drug_id in drug_ids:
        if drug_id.startswith("DB") and drug_id in vocab_lookup:
            labels[drug_id] = vocab_lookup[drug_id].get("GENERIC_NAME") or drug_id
        elif drug_id.startswith("CHEBI"):
            try:
                numeric_id = drug_id.split(":")[1]
                resp = requests.get(f"{CHEBI_API}/{numeric_id}/", timeout=15)
                labels[drug_id] = resp.json().get("name", drug_id) if resp.ok else drug_id
            except Exception:
                labels[drug_id] = drug_id
        else:
            labels[drug_id] = drug_id
    return labels

def _mol_from_smiles(smile: str):
    try:
        mol = Chem.MolFromSmiles(smile, sanitize=False)
        mol.UpdatePropertyCache(strict=False)
        Chem.SanitizeMol(
            mol,
            Chem.SanitizeFlags.SANITIZE_FINDRADICALS |
            Chem.SanitizeFlags.SANITIZE_KEKULIZE |
            Chem.SanitizeFlags.SANITIZE_SETAROMATICITY |
            Chem.SanitizeFlags.SANITIZE_SETCONJUGATION |
            Chem.SanitizeFlags.SANITIZE_SETHYBRIDIZATION |
            Chem.SanitizeFlags.SANITIZE_SYMMRINGS,
            catchErrors=True,
        )
        return mol
    except Exception as e:
        logging.debug(f"Molecule error: {e}")
        return None


def _structural_similarity(smile1: str, smile2: str) -> dict:
    """
    Compute Tanimoto (RDKit fingerprint) and Morgan (Dice) similarity
    between two SMILES strings.

    Returns dict with keys 'tanimoto' and 'morgan' (both 0.0 on failure).
    """
    result = {'tanimoto': 0.0, 'morgan': 0.0}
    try:
        mol1 = _mol_from_smiles(smile1)
        mol2 = _mol_from_smiles(smile2)
        if mol1 is None or mol2 is None:
            return result

        # Tanimoto
        fp1 = Chem.RDKFingerprint(mol1)
        fp2 = Chem.RDKFingerprint(mol2)
        result['tanimoto'] = _MyFloat(round(DataStructs.TanimotoSimilarity(fp1, fp2), 7))[0]

        # Morgan / Dice
        mfp1 = rdMolDescriptors.GetMorganFingerprint(mol1, 2)
        mfp2 = rdMolDescriptors.GetMorganFingerprint(mol2, 2)
        result['morgan'] = _MyFloat(round(DataStructs.DiceSimilarity(mfp1, mfp2), 7))[0]

    except Exception as e:
        logging.debug(f"Similarity error: {e}")

    return result


# ---------------------------------------------------------------------------- #
# ChEBI SMILES fetcher  (adapted from KB)
# ---------------------------------------------------------------------------- #


def _fetch_smiles(drug_ids: list, drugbank_names: dict | None = None) -> pd.DataFrame:
    """
    Fetch SMILES for a list of drug IDs (ChEBI or DrugBank) via their
    respective REST APIs.
      ChEBI  (CHEBI_XXXXX) -> ChEBI 2.0 REST API
      DrugBank (DB0XXXXX)  -> PubChem xref/RegistryID API, falling back to
                              PubChem's name-search API if drugbank_names
                              provides a name for that ID and the xref
                              lookup didn't return SMILES (xref/RegistryID
                              doesn't recognize every DrugBank ID; the name
                              search often succeeds where it doesn't).
    Args:
        drug_ids: list of ChEBI/DrugBank IDs to resolve.
        drugbank_names: optional {DrugBank ID: name} dict (see
            _load_drugbank_names) enabling the name-search fallback for
            DB##### IDs. If None, DB##### IDs only get the xref lookup,
            same as before this fallback was added.
    Returns a DataFrame with columns ['chebi', 'smile'].
    ('chebi' column name kept for compatibility with downstream code.)
    """
    drugbank_names = drugbank_names or {}
   
    smile_rows = []
    for raw_id in drug_ids:
        drug_id = _normalise_drug_id(raw_id)
        try:
            if drug_id.startswith("CHEBI"):
                # --- ChEBI ---
                numeric_id = drug_id.split(":")[1]
                resp = requests.get(
                    f"{CHEBI_API}/{numeric_id}/",
                    timeout=15,
                )
                if resp.ok:
                    data   = resp.json()
                    struct = data.get("default_structure", {})
                    smiles = struct.get("smiles") if isinstance(struct, dict) else None
                    if smiles:
                        smile_rows.append({"drug_id": drug_id, "smile": smiles})
                        logging.info(f"  Got SMILES for {drug_id} (ChEBI)")
                    else:
                        logging.debug(f"  No SMILES for {drug_id}: keys={list(data.keys())}")
                else:
                    logging.warning(f"  HTTP {resp.status_code} for {drug_id}: {resp.text[:100]}")

            elif drug_id.startswith("DB"):
                resp = requests.get(
                    f"{PUBCHEM_XREF_API}/{drug_id}/property/SMILES,ConnectivitySMILES,IsomericSMILES,CanonicalSMILES/JSON",
                    timeout=15,
                )
                smiles = None
                if resp.ok:
                    data = resp.json()
                    props = data.get("PropertyTable", {}).get("Properties", [{}])[0]
                    # PubChem's xref/RegistryID endpoint returns "SMILES" (and
                    # "ConnectivitySMILES"), not "IsomericSMILES"/"CanonicalSMILES" --
                    # request all four and take whichever is actually present.
                    smiles = (
                        props.get("IsomericSMILES")
                        or props.get("CanonicalSMILES")
                        or props.get("SMILES")
                        or props.get("ConnectivitySMILES")
                    )
                    if smiles:
                        smile_rows.append({"drug_id": drug_id, "smile": smiles})
                        logging.info(f"  Got SMILES for {drug_id} (DrugBank/PubChem xref)")
                    else:
                        logging.debug(f"  200 OK but no SMILES property for {drug_id} via xref: raw={data}")
                else:
                    logging.debug(f"  xref HTTP {resp.status_code} for {drug_id}: {resp.text[:200]}")

                # -- Name-search fallback: xref/RegistryID doesn't recognize every
                #    DrugBank ID. If we have a name for this ID (from the DrugBank
                #    vocabulary CSV) and the xref lookup above didn't yield SMILES,
                #    try PubChem's name-search endpoint instead. --
                if not smiles and drug_id in drugbank_names:
                    name = drugbank_names[drug_id]
                    try:
                        name_resp = requests.get(
                            f"{PUBCHEM_NAME_API}/{requests.utils.quote(name)}/property/"
                            f"SMILES,ConnectivitySMILES,IsomericSMILES,CanonicalSMILES/JSON",
                            timeout=15,
                        )
                        if name_resp.ok:
                            name_data = name_resp.json()
                            name_props = name_data.get("PropertyTable", {}).get("Properties", [{}])[0]
                            name_smiles = (
                                name_props.get("IsomericSMILES")
                                or name_props.get("CanonicalSMILES")
                                or name_props.get("SMILES")
                                or name_props.get("ConnectivitySMILES")
                            )
                            if name_smiles:
                                smile_rows.append({"drug_id": drug_id, "smile": name_smiles})
                                logging.info(f"  Got SMILES for {drug_id} (DrugBank/PubChem "
                                             f"NAME fallback, name={name!r})")
                            else:
                                logging.warning(f"  xref AND name-search both failed for "
                                                 f"{drug_id} (name={name!r}): no SMILES property")
                        else:
                            logging.warning(f"  name-search HTTP {name_resp.status_code} for "
                                             f"{drug_id} (name={name!r}): {name_resp.text[:200]}")
                    except Exception as e:
                        logging.warning(f"  name-search error for {drug_id} (name={name!r}): {e}")
                elif not smiles:
                    logging.warning(f"  No SMILES via xref for {drug_id}, and no DrugBank "
                                     f"name available for the name-search fallback "
                                     f"(pass --drugbank-vocab-csv to enable it)")
            
            else:
                logging.warning(f"  Unknown ID format, skipping: {drug_id}")

        except Exception as e:
            logging.warning(f"  Error fetching {drug_id}: {e}")

    return pd.DataFrame(smile_rows, columns=["drug_id", "smile"])


def _jaccard_similarity(set_a: set, set_b: set) -> float:
    if not set_a and not set_b:
        return 0.0
    return len(set_a & set_b) / len(set_a | set_b)


# Root/generic ontology terms (e.g. DOID:4 = the Disease Ontology's root
# "disease" node, Orphanet_377788 = ORDO's root "disease" node) that signal
# a failed normalisation rather than a real clinical indication -- see
# kge_recommender.py's remove_root_term() and build_kg_mapping's own
# filtering, both of which already exclude these from every OTHER stage of
# the pipeline. This module's Jaccard fallback was the one place still
# reading indicated.csv without applying that same filter.
#
# Prefer importing the canonical list from disease_similarity so there's a
# single source of truth (avoids two independently-maintained root-term
# lists silently drifting apart). Falls back to a local copy, with a loud
# warning, if that module isn't importable in this environment -- update
# the fallback set below to match disease_similarity.ROOT_TERMS if they
# ever diverge, or better, fix the import path instead.
try:
    from disease_similarity import ROOT_TERMS
except ImportError:
    logging.warning(
        "Could not import ROOT_TERMS from disease_similarity -- falling back to "
        "a local copy in drugs_similarity.py. This may drift out of sync with "
        "the canonical list used elsewhere in the pipeline (kge_recommender.py, "
        "build_kg_mapping). Fix the import path if disease_similarity.py is "
        "reachable from here."
    )
    ROOT_TERMS = {
        "DOID:4", "DOID_4",         # Disease Ontology root ("disease")
        "Orphanet_377788",          # "Disease"
        "Orphanet_377789",          # "Malformation syndrome"
        "Orphanet_377790",          # "Biological anomaly"
        "Orphanet_377791",          # "Morphological anomaly"
        "Orphanet_377792",          # "Clinical syndrome"
        "Orphanet_377793",          # "Particular clinical situation in a disease or syndrome"
    }


def _build_drug_disease_map(indicated_csv: str) -> dict[str, set]:
    """
    drug -> set of diseases it treats, from indicated.csv.

    Rows referencing a root/generic ontology term (see ROOT_TERMS above) are
    dropped, matching the filtering already applied elsewhere in the
    pipeline (kge_recommender.py's remove_root_term(), build_kg_mapping).
    Without this, e.g. DOID:4 ("disease" itself) or Orphanet_377788 showing
    up as a shared "indication" between two otherwise-unrelated drugs
    inflates their Jaccard score for no clinically meaningful reason.
    """
    df = pd.read_csv(indicated_csv, header=None)
    drug_diseases = {}
    n_root_rows = 0
    for drug, disease in zip(df.iloc[:, 0], df.iloc[:, 1]):
        disease = str(disease)
        if disease in ROOT_TERMS:
            n_root_rows += 1
            continue
        drug = _normalise_drug_id(str(drug))
        drug_diseases.setdefault(drug, set()).add(disease)
    if n_root_rows:
        logging.info(f"  Dropped {n_root_rows} row(s) referencing a root term "
                      f"({', '.join(sorted(ROOT_TERMS))}) while building the "
                      f"drug->indications map.")
    return drug_diseases

# ---------------------------------------------------------------------------- #
# Core logic
# ---------------------------------------------------------------------------- #

def compute_similar_csv(
    indicated_csv: str,
    contraindicated_csv: str,
    output_path: str,
    threshold: float = SIMILARITY_THRESHOLD,
    jaccard_threshold: float = JACCARD_THRESHOLD,
    min_indication_set_size: int = MIN_INDICATION_SET_SIZE,
    drugbank_vocab_csv: str | None = None,
    enable_jaccard_fallback: bool = False,
) -> pd.DataFrame:
    """
    Compute pairwise structural similarity between all drugs (ChEBI and
    DrugBank) found in indicated.csv and contraindicated.csv, filter by
    threshold, and write drug_similar.csv.

    Duplicates are eliminated at the source: each unordered pair (A, B) is
    computed exactly once by canonicalising to min(A,B), max(A,B) before
    building the combinations list.
    
    Args:
        indicated_csv:       Path to indicated.csv
        contraindicated_csv: Path to contraindicated.csv
        output_path:         Path to write drug_similar.csv
        threshold:           Keep pairs where tanimoto >= threshold (default 0.7)
                             Both tanimoto and morgan use the same 0-1 scale.
        jaccard_threshold:   Minimum Jaccard score (over indicated-disease sets)
                             for the no-SMILES functional fallback to flag a
                             pair as similar (default 0.3).
        min_indication_set_size: Drugs with fewer than this many recorded
                             indications are excluded from the Jaccard
                             fallback entirely -- prevents sparse-indication
                             false positives, where two unrelated drugs that
                             each have only one indication (and it happens to
                             match) would otherwise score a trivial Jaccard
                             of 1.0. Default 2 (excludes single-indication
                             drugs, per the disclosed mitigation).
        drugbank_vocab_csv:  Optional path to DrugBank's open
                             'drugbank_vocabulary.csv'. Enables a name-search
                             SMILES fallback for DB##### IDs where the
                             xref/RegistryID lookup fails to return SMILES
                             (that endpoint doesn't recognize every DrugBank
                             ID). Without this, those IDs fall straight
                             through to the Jaccard indication-set fallback
                             instead, same as before this was added.
        enable_jaccard_fallback: If False (default), drugs with no resolvable
                             SMILES (e.g. large biologics -- antibodies,
                             therapeutic proteins -- that don't have
                             meaningful small-molecule SMILES representations
                             in ChEBI/PubChem) are simply EXCLUDED from
                             drug_similar.csv, rather than scored via the Jaccard
                             indication-overlap fallback. This matches a
                             strict "similar = structurally similar per
                             Tanimoto" definition: functional/indication-based
                             similarity is a different, weaker signal and
                             was previously written into the same
                             tanimoto/morgan columns as if it were
                             structural, which is misleading for downstream
                             consumers that assume those columns mean
                             structural similarity specifically. Set True to
                             restore the old fallback behavior.
    Returns:
        DataFrame with columns [drugsA, drugsB, drugsA_label, drugsB_label,
        tanimoto, morgan]. Labels are resolved via _resolve_labels (ChEBI
        REST API for CHEBI ids, DrugBank vocab CSV for DB ids -- same
        mechanism used for build_kg_mapping.py's drug labels), so
        drug_similar.csv carries its own labels rather than relying on a
        downstream script to backfill them. Mirrors disease_similarity.py's
        write_output(), which already does this for diseaseA_label/
        diseaseB_label.
    """
    # 1. collect unique drug IDs
    all_drug_ids = list(set(
        _extract_drug_ids(indicated_csv) +
        _extract_drug_ids(contraindicated_csv)
    ))
    chebi_ids    = [d for d in all_drug_ids if d.startswith("CHEBI")]
    drugbank_ids = [d for d in all_drug_ids if d.startswith("DB")]
    logging.info(f"Found {len(chebi_ids)} ChEBI and {len(drugbank_ids)} DrugBank drugs")

    if len(all_drug_ids) < 2:
        logging.warning("Not enough drugs to compute similarity.")
        return pd.DataFrame(columns=['drugsA', 'drugsB', 'drugsA_label', 'drugsB_label', 'tanimoto', 'morgan'])

    # 2. fetch SMILES
    logging.info("Fetching SMILES (this may take a while)...")
    drugbank_names = _load_drugbank_names(drugbank_vocab_csv) if drugbank_vocab_csv else {}
    # _load_drugbank_names above returns a plain {DB id: name} dict for the
    # SMILES name-search fallback; _resolve_labels wants the fuller
    # DRUGBANK_ID/GENERIC_NAME/SYNONYMS DataFrame from load_drugbank_data
    # instead -- same CSV, two different shapes for two different callers.
    drugbank_vocab_df = load_drugbank_data(drugbank_vocab_csv) if drugbank_vocab_csv else None
    smiles_df  = _fetch_smiles(all_drug_ids, drugbank_names=drugbank_names)
    smiles_map = smiles_df.set_index('drug_id')['smile'].to_dict()  # correct key
    valid_ids  = sorted(smiles_map.keys())  # sorted → combinations already canonical
    logging.info(f"Got SMILES for {len(valid_ids)} / {len(all_drug_ids)} drugs")

    # NOTE: previously this returned early here whenever fewer than 2 drugs
    # had valid SMILES -- which silently skipped the Jaccard fallback below
    # too, even though that fallback exists specifically to handle drugs
    # WITHOUT SMILES. Now `rows` is initialised here and structural
    # similarity is simply skipped (not the whole function) when there
    # aren't enough valid SMILES to compare.
    rows = []
    if len(valid_ids) < 2:
        logging.warning("Not enough drugs with valid SMILES -- skipping structural "
                         "similarity, but the Jaccard fallback below still runs.")
    else:
        # 3. compute pairwise similarity -- no duplicates by construction
        pairs = list(itertools.combinations(valid_ids, 2))
        logging.info(f"Computing {len(pairs)} pairs...")
        for i, (drugA, drugB) in enumerate(pairs):
            if i % 100 == 0:
                logging.info(f"  {i}/{len(pairs)} pairs processed...")
            sim = _structural_similarity(smiles_map[drugA], smiles_map[drugB])
            # Tanimoto-only inclusion criterion: Morgan/Dice is still computed and
            # reported (informational) but no longer independently qualifies a pair.
            # "Similar" is defined as structural similarity per Tanimoto specifically
            # -- matches this file's own header docstring ("filters pairs where
            # |tanimoto| < 0.7"), which the old `tanimoto OR morgan` condition had
            # drifted away from.
            if sim['tanimoto'] >= threshold:
                rows.append((drugA, drugB, sim['tanimoto'], sim['morgan']))

    # Two drugs are similar if they treat the same diseases -- OFF BY DEFAULT.
    # See enable_jaccard_fallback docstring above: "similar" is defined here
    # as structural (Tanimoto) similarity specifically. Drugs with no
    # resolvable SMILES (typically large biologics -- antibodies, therapeutic
    # proteins -- that don't have a meaningful small-molecule SMILES
    # representation) are excluded from drug_similar.csv entirely by default,
    # rather than scored via this weaker functional-overlap substitute.
    failed_ids    = [d for d in all_drug_ids if d not in smiles_map]
    if failed_ids:
        logging.info(
            f"{len(failed_ids)} drug(s) had no resolvable SMILES and are "
            f"{'being scored via the Jaccard fallback' if enable_jaccard_fallback else 'EXCLUDED from drug_similar.csv (enable_jaccard_fallback=False)'}: "
            f"{failed_ids}"
        )

    if enable_jaccard_fallback:
        drug_diseases = _build_drug_disease_map(indicated_csv)

        # Exclude drugs with too few recorded indications from the fallback --
        # a Jaccard score computed over a 1-element set is trivial (either 0.0
        # or 1.0, nothing in between) and not meaningful evidence of similarity.
        # See MIN_INDICATION_SET_SIZE docstring above.
        excluded_sparse = [
            d for d in failed_ids
            if len(drug_diseases.get(d, set())) < min_indication_set_size
        ]
        if excluded_sparse:
            logging.info(
                f"Excluding {len(excluded_sparse)} drug(s) from the Jaccard fallback "
                f"(fewer than {min_indication_set_size} recorded indications): "
                f"{excluded_sparse}"
            )
        eligible_failed_ids = [d for d in failed_ids if d not in excluded_sparse]

        for drugA, drugB in itertools.combinations(eligible_failed_ids, 2):
            j = _jaccard_similarity(drug_diseases.get(drugA, set()), drug_diseases.get(drugB, set()))
            if j >= jaccard_threshold:
                rows.append((drugA, drugB, j, j))  # store jaccard in both tanimoto and morgan columns

        n_total_failed_pairs = len(list(itertools.combinations(failed_ids, 2)))
        n_eligible_pairs = len(list(itertools.combinations(eligible_failed_ids, 2)))
        if n_total_failed_pairs > n_eligible_pairs:
            logging.info(
                f"Skipped {n_total_failed_pairs - n_eligible_pairs} pair(s) in the Jaccard "
                f"fallback due to min_indication_set_size={min_indication_set_size} "
                f"(would otherwise have been evaluated)."
            )

    result_df = pd.DataFrame(rows, columns=['drugsA', 'drugsB', 'tanimoto', 'morgan'])
    logging.info(f"Found {len(result_df)} similar pairs")

    # 3b. resolve display names for every drug that made it into a pair, and
    # attach them as drugsA_label/drugsB_label -- so drug_similar.csv carries
    # its own labels the same way disease_similar.csv already does via
    # disease_similarity.py's write_output(), instead of leaving a downstream
    # script (build_kg_mapping.py) to backfill them after the fact.
    if not result_df.empty:
        pair_drug_ids = sorted(set(result_df['drugsA']) | set(result_df['drugsB']))
        logging.info(f"Resolving display names for {len(pair_drug_ids)} drug(s) in drug_similar.csv...")
        drug_labels = _resolve_labels(pair_drug_ids, drugbank_vocab_df)
        result_df['drugsA_label'] = result_df['drugsA'].map(lambda d: drug_labels.get(d, d))
        result_df['drugsB_label'] = result_df['drugsB'].map(lambda d: drug_labels.get(d, d))
    else:
        result_df['drugsA_label'] = pd.Series(dtype=str)
        result_df['drugsB_label'] = pd.Series(dtype=str)
    result_df = result_df[['drugsA', 'drugsB', 'drugsA_label', 'drugsB_label', 'tanimoto', 'morgan']]

    # 4. write -- header, no index
    os.makedirs(Path(output_path).parent, exist_ok=True)
    result_df.to_csv(output_path, index=False)
    logging.info(f"Saved -> {output_path}")
    return result_df


# ---------------------------------------------------------------------------- #
# Standalone usage
# ---------------------------------------------------------------------------- #

if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description="Compute structural drug similarity")
    parser.add_argument(
        '--input-dir',
        default=str(Path(__file__).parent.parent.parent / 'MedJsonify' / '04_database' / 'output'),
        help='Directory containing indicated.csv and contraindicated.csv',
    )
    parser.add_argument(
        '--output-dir',
        default=None,
        help='Directory to write drug_similar.csv (defaults to --input-dir)',
    )
    parser.add_argument(
        '--min-indication-set-size',
        type=int,
        default=MIN_INDICATION_SET_SIZE,
        help=f'Drugs with fewer recorded indications than this are excluded from '
             f'the Jaccard functional-similarity fallback (default {MIN_INDICATION_SET_SIZE}, '
             f'which excludes single-indication drugs -- see MIN_INDICATION_SET_SIZE docstring).',
    )
    parser.add_argument(
        '--drugbank-vocab-csv',
        default=None,
        help='Path to the DrugBank vocabulary CSV (for name/synonym SMILES fallback)',
    )
    parser.add_argument(
        '--enable-jaccard-fallback',
        action='store_true',
        default=False,
        help='Score drugs with no resolvable SMILES (e.g. large biologics) via the '
             'Jaccard indication-overlap fallback instead of excluding them from '
             'drug_similar.csv. OFF by default -- "similar" means structural (Tanimoto) '
             'similarity specifically; see enable_jaccard_fallback docstring.',
    )
    args = parser.parse_args()
    input_dir  = Path(args.input_dir)
    output_dir = Path(args.output_dir) if args.output_dir else input_dir

    result = compute_similar_csv(
        indicated_csv=str(input_dir / 'indicated.csv'),
        contraindicated_csv=str(input_dir / 'contraindicated.csv'),
        output_path=str(output_dir / 'drug_similar.csv'),
        min_indication_set_size=args.min_indication_set_size,
        drugbank_vocab_csv=args.drugbank_vocab_csv,
        enable_jaccard_fallback=args.enable_jaccard_fallback,
    )
    print(f"\nDone: {len(result)} pairs written to {output_dir / 'drug_similar.csv'}")