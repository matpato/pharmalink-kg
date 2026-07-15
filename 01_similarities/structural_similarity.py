###############################################################################
#                                                                             #
# @file: structural_similarity.py                                             #
# @description: Calculate structural similarity between drugs (CHEBI IDs)     #
# @date: June 2026                                                            #
# @version: 1.0                                                               #
#                                                                             #
#                                                                             #
# Reads CHEBI IDs from indicated.csv and contraindicated.csv, computes        #
# pairwise Tanimoto + Morgan structural similarity via RDKit/ChEBI SMILES,    #
# filters pairs where |tanimoto| < 0.7, and writes similar.csv.               #
#                                                                             #
#                                                                             #
# 1. Compute drug similarity
# sudo docker exec airflow-webserver python3 /opt/airflow/dags/similarities/structural_similarity.py \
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

SIMILARITY_THRESHOLD = 0.7   # |tanimoto| < threshold → include in similar.csv
JACCARD_THRESHOLD = 0.3      # lower bar for functional fallback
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

def _extract_drug_ids(csv_path: str) -> list:
    """Return unique drug IDs from the first column of a drug-disease CSV."""
    df = _read_csv_no_header(csv_path)
    return [_normalise_id(x) for x in df.iloc[:, 0].dropna().unique()]


# ---------------------------------------------------------------------------- #
# RDKit helpers  (adapted from KB)
# ---------------------------------------------------------------------------- #

class _MyFloat:
    """Workaround for rdkit returning floats that don't support subscript."""
    def __init__(self, f):
        self.f = f
    def __getitem__(self, index):
        return self.f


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

def _normalise_id(drug_id: str) -> str:
    """Normalise CHEBI_10023 -> CHEBI:10023 (underscore -> colon separator)."""
    drug_id = drug_id.strip()
    if drug_id.startswith("CHEBI_"):
        return drug_id.replace("CHEBI_", "CHEBI:", 1)
    return drug_id


def _fetch_smiles(drug_ids: list) -> pd.DataFrame:
    """
    Fetch SMILES for a list of drug IDs (ChEBI or DrugBank) via their
    respective REST APIs.
      ChEBI  (CHEBI_XXXXX) -> ChEBI 2.0 REST API
      DrugBank (DB0XXXXX)  -> PubChem xref/RegistryID API
    Returns a DataFrame with columns ['chebi', 'smile'].
    ('chebi' column name kept for compatibility with downstream code.)
    """
   
    smile_rows = []
    for raw_id in drug_ids:
        drug_id = _normalise_id(raw_id)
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
                        logging.warning(f"  200 OK but no SMILES property for {drug_id}: raw={data}")
                else:
                    logging.warning(f"  HTTP {resp.status_code} for {drug_id}: {resp.text[:200]}")
            
            else:
                logging.warning(f"  Unknown ID format, skipping: {drug_id}")

        except Exception as e:
            logging.warning(f"  Error fetching {drug_id}: {e}")

    return pd.DataFrame(smile_rows, columns=["drug_id", "smile"])


def _jaccard_similarity(set_a: set, set_b: set) -> float:
    if not set_a and not set_b:
        return 0.0
    return len(set_a & set_b) / len(set_a | set_b)


def _build_drug_disease_map(indicated_csv: str) -> dict[str, set]:
    """drug -> set of diseases it treats, from indicated.csv."""
    df = pd.read_csv(indicated_csv, header=None)
    drug_diseases = {}
    for drug, disease in zip(df.iloc[:, 0], df.iloc[:, 1]):
        drug = _normalise_id(str(drug))
        drug_diseases.setdefault(drug, set()).add(str(disease))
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
) -> pd.DataFrame:
    """
    Compute pairwise structural similarity between all drugs (ChEBI and
    DrugBank) found in indicated.csv and contraindicated.csv, filter by
    threshold, and write similar.csv.

    Duplicates are eliminated at the source: each unordered pair (A, B) is
    computed exactly once by canonicalising to min(A,B), max(A,B) before
    building the combinations list.
    
    Args:
        indicated_csv:       Path to indicated.csv
        contraindicated_csv: Path to contraindicated.csv
        output_path:         Path to write similar.csv
        threshold:           Keep pairs where tanimoto >= threshold (default 0.7)
                             Both tanimoto and morgan use the same 0-1 scale.
    Returns:
        DataFrame with columns [drugsA, drugsB, tanimoto, morgan]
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
        return pd.DataFrame(columns=['drugsA', 'drugsB', 'tanimoto', 'morgan'])

    # 2. fetch SMILES
    logging.info("Fetching SMILES (this may take a while)...")
    smiles_df  = _fetch_smiles(all_drug_ids)
    smiles_map = smiles_df.set_index('drug_id')['smile'].to_dict()  # correct key
    valid_ids  = sorted(smiles_map.keys())  # sorted → combinations already canonical
    logging.info(f"Got SMILES for {len(valid_ids)} / {len(all_drug_ids)} drugs")

    if len(valid_ids) < 2:
        logging.warning("Not enough drugs with valid SMILES.")
        return pd.DataFrame(columns=['drugsA', 'drugsB', 'tanimoto', 'morgan'])

    # 3. compute pairwise similarity -- no duplicates by construction
    pairs = list(itertools.combinations(valid_ids, 2))
    logging.info(f"Computing {len(pairs)} pairs...")
    rows = []
    for i, (drugA, drugB) in enumerate(pairs):
        if i % 100 == 0:
            logging.info(f"  {i}/{len(pairs)} pairs processed...")
        sim = _structural_similarity(smiles_map[drugA], smiles_map[drugB])
        if sim['tanimoto'] >= threshold or sim['morgan'] >= threshold:
            rows.append((drugA, drugB, sim['tanimoto'], sim['morgan']))

    # Two drugs are similar if they treat the same diseases
    failed_ids    = [d for d in all_drug_ids if d not in smiles_map]
    drug_diseases = _build_drug_disease_map(indicated_csv)

    for drugA, drugB in itertools.combinations(failed_ids, 2):
        j = _jaccard_similarity(drug_diseases.get(drugA, set()), drug_diseases.get(drugB, set()))
        if j >= jaccard_threshold:
            rows.append((drugA, drugB, j, j))  # store jaccard in both tanimoto and morgan columns


    result_df = pd.DataFrame(rows, columns=['drugsA', 'drugsB', 'tanimoto', 'morgan'])
    logging.info(f"Found {len(result_df)} similar pairs")

    # 4. write -- no header, no index
    os.makedirs(Path(output_path).parent, exist_ok=True)
    result_df.to_csv(output_path, index=False, header=False)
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
        help='Directory to write similar.csv (defaults to --input-dir)',
    )
    args = parser.parse_args()
    input_dir  = Path(args.input_dir)
    output_dir = Path(args.output_dir) if args.output_dir else input_dir

    result = compute_similar_csv(
        indicated_csv=str(input_dir / 'indicated.csv'),
        contraindicated_csv=str(input_dir / 'contraindicated.csv'),
        output_path=str(output_dir / 'similar.csv'),
    )
    print(f"\nDone: {len(result)} pairs written to {output_dir / 'similar.csv'}")
