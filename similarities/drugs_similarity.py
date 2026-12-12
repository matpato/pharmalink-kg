###############################################################################
#                                                                             #
# @file: drugs_similarity.py                                                  #
# @description: Structural similarity between drugs.                          #
# @version: 1.1 (Dec 2026; v1.0 June 2026)                                    #
# (author: Matilde Pato & Carolina Pereira)                                   #
#                                                                             #
# Reads the drug identifiers in indicated.csv and contraindicated.csv,        #
# fetches SMILES, and links two drugs when the Tanimoto coefficient of their  #
# RDKit topological fingerprints is >= 0.7. The Dice coefficient of their     #
# Morgan fingerprints (radius 2) is computed and reported, but not used to    #
# select pairs. Drugs without a SMILES (mainly biologics) get no edges        #
# unless --enable-jaccard-fallback is given.                                  #
#                                                                             #
# SMILES sources                                                              #
#   drugbank:DB#####       PubChem xref/RegistryID; if that fails, PubChem    #
#                          name search with the name from DrugBank's open     #
#                          vocabulary (--drugbank-vocab-csv)                  #
#   pubchem.compound:CID   PubChem, directly by CID              (new in 1.1) #
#   CHEBI:#####            ChEBI 2.0 REST API                                  #
#                                                                             #
# Changes in 1.1                                                              #
#   - identifiers are colon CURIEs (pharmalink_ids.to_curie);                 #
#   - PubChem drugs were skipped before; they now get SMILES and names;       #
#   - fixed the ChEBI branch (the old normaliser turned CHEBI: into CHEBI_    #
#     and the lookup then split on ':');                                      #
#   - the Jaccard fallback reads its input with header detection.             #
#                                                                             #
# Output: drug_similar.csv with header                                        #
#   drugsA, drugsB, drugsA_label, drugsB_label, tanimoto, morgan, method      #
#   One row per unordered pair; the KGE loader adds both directions.          #
#                                                                             #
# Usage                                                                       #
#   python3 drugs_similarity.py --input-dir input_v3 --output-dir input_v3 \  #
#       --drugbank-vocab-csv drugbank_vocabulary.csv                          #
###############################################################################

import itertools
import json
import logging
import os
import re
import sys
import time
from pathlib import Path

import pandas as pd
import requests
from rdkit import Chem, DataStructs
from rdkit.Chem import rdMolDescriptors

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pharmalink_ids import parse_drug, to_curie  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

SIMILARITY_THRESHOLD = 0.70
JACCARD_THRESHOLD = 0.3
MIN_INDICATION_SET_SIZE = 2
CHEBI_API = "https://www.ebi.ac.uk/chebi/backend/api/public/compound"
PUBCHEM = "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound"
SMILES_PROPS = "SMILES,ConnectivitySMILES,IsomericSMILES,CanonicalSMILES"


# --------------------------------------------------------------------------- #
# CSV helpers
# --------------------------------------------------------------------------- #

def _read_relation(path: str) -> pd.DataFrame:
    """Two or more columns (drug, disease, ...); header detected and dropped."""
    df = pd.read_csv(path, header=None, dtype=str)
    # In future header like drug_v3,disease_v3 substitute by:
    # if str(df.iloc[0, 0]).strip().lower() in {"drug:code", "drug", "head"}:
    if not any(c.isdigit() for c in str(df.iloc[0, 0]) + str(df.iloc[0, 1])):
        df = df.iloc[1:].reset_index(drop=True)
    return df


def _extract_drug_ids(csv_path: str) -> list:
    df = _read_relation(csv_path)
    return sorted({to_curie(x) for x in df.iloc[:, 0].dropna()})


# --------------------------------------------------------------------------- #
# Names
# --------------------------------------------------------------------------- #

def _load_drugbank_names(vocab_csv_path: str) -> dict[str, str]:
    """{'DB00002': 'cetuximab', ...} from DrugBank's open vocabulary CSV."""
    logging.info(f"Loading DrugBank vocabulary from {vocab_csv_path} ...")
    vocab = pd.read_csv(vocab_csv_path, encoding="ISO-8859-1", dtype=str)
    id_col = "DrugBank ID" if "DrugBank ID" in vocab.columns else vocab.columns[0]
    name_col = "Common name" if "Common name" in vocab.columns else vocab.columns[1]
    names = {i: str(n).strip().lower() for i, n in zip(vocab[id_col], vocab[name_col]) if isinstance(n, str)}
    logging.info(f"  {len(names)} DrugBank ID -> name mappings loaded.")
    return names


def _pubchem_titles(cids: list[str]) -> dict[str, str]:
    out = {}
    for i in range(0, len(cids), 100):
        chunk = cids[i:i + 100]
        try:
            r = requests.get(f"{PUBCHEM}/cid/{','.join(chunk)}/property/Title/JSON", timeout=30)
            if r.ok:
                for p in r.json().get("PropertyTable", {}).get("Properties", []):
                    if p.get("Title"):
                        out[str(p["CID"])] = p["Title"].lower()
        except Exception as e:
            logging.warning(f"PubChem title request failed: {e}")
        time.sleep(0.3)
    return out


def _resolve_labels(drug_ids: list, drugbank_names: dict) -> dict[str, str]:
    labels = {}
    pubchem = [parse_drug(d)[1] for d in drug_ids if parse_drug(d)[0] == "pubchem"]
    titles = _pubchem_titles(pubchem) if pubchem else {}
    for d in drug_ids:
        kind, local = parse_drug(d)
        if kind == "drugbank":
            labels[d] = drugbank_names.get(local) or d
        elif kind == "pubchem":
            labels[d] = titles.get(local) or d
        elif kind == "chebi":
            try:
                r = requests.get(f"{CHEBI_API}/{local}/", timeout=15)
                labels[d] = r.json().get("name", d) if r.ok else d
            except Exception:
                labels[d] = d
        else:
            labels[d] = d
    return labels


# --------------------------------------------------------------------------- #
# RDKit
# --------------------------------------------------------------------------- #

def _mol_from_smiles(smile: str):
    try:
        mol = Chem.MolFromSmiles(smile, sanitize=False)
        mol.UpdatePropertyCache(strict=False)
        Chem.SanitizeMol(
            mol,
            Chem.SanitizeFlags.SANITIZE_FINDRADICALS | Chem.SanitizeFlags.SANITIZE_KEKULIZE |
            Chem.SanitizeFlags.SANITIZE_SETAROMATICITY | Chem.SanitizeFlags.SANITIZE_SETCONJUGATION |
            Chem.SanitizeFlags.SANITIZE_SETHYBRIDIZATION | Chem.SanitizeFlags.SANITIZE_SYMMRINGS,
            catchErrors=True)
        return mol
    except Exception as e:
        logging.debug(f"Molecule error: {e}")
        return None


MIN_HEAVY_ATOMS = 6  # v1.2 (2026-12-05)


def _parent_mol(smile: str):
    """v1.2: (molecule, None) for the largest carbon-containing fragment, or (None, reason).
    Counter-ions are dropped. Molecules with no carbon, or whose parent fragment has fewer than
    MIN_HEAVY_ATOMS heavy atoms, get no structural similarity: their RDKit fingerprints are empty
    or nearly so, and any two of them score Tanimoto 1.0 (v3 run 1: a 20-drug inorganic clique)."""
    try:
        mol = Chem.MolFromSmiles(smile, sanitize=False)
        if mol is None:
            return None, "parse_error"
        frags = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=False)
        organic = [f for f in frags if any(a.GetAtomicNum() == 6 for a in f.GetAtoms())]
        if not organic:
            return None, "no_carbon"
        parent = max(organic, key=lambda f: f.GetNumHeavyAtoms())
        if parent.GetNumHeavyAtoms() < MIN_HEAVY_ATOMS:
            return None, "too_small"
        parent.UpdatePropertyCache(strict=False)
        Chem.SanitizeMol(
            parent,
            Chem.SanitizeFlags.SANITIZE_FINDRADICALS | Chem.SanitizeFlags.SANITIZE_KEKULIZE |
            Chem.SanitizeFlags.SANITIZE_SETAROMATICITY | Chem.SanitizeFlags.SANITIZE_SETCONJUGATION |
            Chem.SanitizeFlags.SANITIZE_SETHYBRIDIZATION | Chem.SanitizeFlags.SANITIZE_SYMMRINGS,
            catchErrors=True)
        return parent, None
    except Exception as e:
        logging.debug(f"Molecule error: {e}")
        return None, "parse_error"


def _structural_similarity(smile1: str, smile2: str) -> dict:
    """Tanimoto on RDKit topological fingerprints; Dice on Morgan (radius 2)."""
    result = {"tanimoto": 0.0, "morgan": 0.0}
    try:
        m1, m2 = _mol_from_smiles(smile1), _mol_from_smiles(smile2)
        if m1 is None or m2 is None:
            return result
        result["tanimoto"] = round(DataStructs.TanimotoSimilarity(
            Chem.RDKFingerprint(m1), Chem.RDKFingerprint(m2)), 7)
        result["morgan"] = round(DataStructs.DiceSimilarity(
            rdMolDescriptors.GetMorganFingerprint(m1, 2),
            rdMolDescriptors.GetMorganFingerprint(m2, 2)), 7)
    except Exception as e:
        logging.debug(f"Similarity error: {e}")
    return result


# --------------------------------------------------------------------------- #
# SMILES
# --------------------------------------------------------------------------- #

def _first_smiles(props: dict):
    return (props.get("IsomericSMILES") or props.get("CanonicalSMILES")
            or props.get("SMILES") or props.get("ConnectivitySMILES"))


def _pubchem_props(url: str):
    r = requests.get(url, timeout=15)
    if not r.ok:
        return None, r.status_code
    props = r.json().get("PropertyTable", {}).get("Properties", [{}])[0]
    return _first_smiles(props), 200


def _fetch_smiles(drug_ids: list, drugbank_names: dict | None = None) -> pd.DataFrame:
    """Return DataFrame [drug_id, smile, source]."""
    drugbank_names = drugbank_names or {}
    rows = []
    for d in drug_ids:
        kind, local = parse_drug(d)
        smiles, source = None, None
        try:
            if kind == "chebi":
                r = requests.get(f"{CHEBI_API}/{local}/", timeout=15)
                if r.ok:
                    struct = r.json().get("default_structure", {})
                    smiles = struct.get("smiles") if isinstance(struct, dict) else None
                    source = "chebi"
            elif kind == "drugbank":
                smiles, _ = _pubchem_props(f"{PUBCHEM}/xref/RegistryID/{local}/property/{SMILES_PROPS}/JSON")
                source = "pubchem_xref"
                if not smiles and local in drugbank_names:
                    name = requests.utils.quote(drugbank_names[local])
                    smiles, _ = _pubchem_props(f"{PUBCHEM}/name/{name}/property/{SMILES_PROPS}/JSON")
                    source = "pubchem_name"
            elif kind == "pubchem":
                smiles, _ = _pubchem_props(f"{PUBCHEM}/cid/{local}/property/{SMILES_PROPS}/JSON")
                source = "pubchem_cid"
            else:
                logging.warning(f"  Unknown identifier, skipping: {d}")
        except Exception as e:
            logging.warning(f"  Error fetching {d}: {e}")
        if smiles:
            rows.append({"drug_id": d, "smile": smiles, "source": source})
        else:
            logging.info(f"  No SMILES for {d}")
        time.sleep(0.2)   # stay below PubChem's 5 requests/second
    return pd.DataFrame(rows, columns=["drug_id", "smile", "source"])


# --------------------------------------------------------------------------- #
# Optional functional fallback (off by default)
# --------------------------------------------------------------------------- #

def _jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if (a or b) else 0.0


def _build_drug_disease_map(indicated_csv: str) -> dict[str, set]:
    df = _read_relation(indicated_csv)
    m: dict[str, set] = {}
    for drug, dis in zip(df.iloc[:, 0], df.iloc[:, 1]):
        m.setdefault(to_curie(drug), set()).add(to_curie(dis))
    return m


# --------------------------------------------------------------------------- #
# Core
# --------------------------------------------------------------------------- #

def compute_similar_csv(indicated_csv, contraindicated_csv, output_path,
                        threshold=SIMILARITY_THRESHOLD, jaccard_threshold=JACCARD_THRESHOLD,
                        min_indication_set_size=MIN_INDICATION_SET_SIZE,
                        drugbank_vocab_csv=None, enable_jaccard_fallback=False) -> pd.DataFrame:
    all_ids = sorted(set(_extract_drug_ids(indicated_csv)) | set(_extract_drug_ids(contraindicated_csv)))
    kinds = pd.Series([parse_drug(d)[0] or "unknown" for d in all_ids]).value_counts().to_dict()
    logging.info(f"Drugs by vocabulary: {kinds}")

    drugbank_names = _load_drugbank_names(drugbank_vocab_csv) if drugbank_vocab_csv else {}
    smiles_df = _fetch_smiles(all_ids, drugbank_names)
    smiles_map = dict(zip(smiles_df["drug_id"], smiles_df["smile"]))
    valid = sorted(smiles_map)
    logging.info(f"Got SMILES for {len(valid)} / {len(all_ids)} drugs")

    # v1.2: one parent molecule and one fingerprint pair per drug
    fps, excluded = {}, {}
    for d in valid:
        m, why = _parent_mol(smiles_map[d])
        if m is None:
            excluded.setdefault(why, []).append(d)
            continue
        try:
            fps[d] = (Chem.RDKFingerprint(m), rdMolDescriptors.GetMorganFingerprint(m, 2))
        except Exception as e:
            logging.debug(f"Fingerprint error {d}: {e}")
            excluded.setdefault("fingerprint_error", []).append(d)
    logging.info(f"Structural similarity for {len(fps)} drugs; excluded "
                 f"{dict((k, len(v)) for k, v in excluded.items())}")
    rows = []
    for a, b in itertools.combinations(sorted(fps), 2):
        t = round(DataStructs.TanimotoSimilarity(fps[a][0], fps[b][0]), 7)
        if t >= threshold:
            rows.append((a, b, t, round(DataStructs.DiceSimilarity(fps[a][1], fps[b][1]), 7), "tanimoto"))

    failed = [d for d in all_ids if d not in smiles_map]
    if enable_jaccard_fallback and failed:
        dd = _build_drug_disease_map(indicated_csv)
        eligible = [d for d in failed if len(dd.get(d, set())) >= min_indication_set_size]
        for a, b in itertools.combinations(eligible, 2):
            j = _jaccard(dd.get(a, set()), dd.get(b, set()))
            if j >= jaccard_threshold:
                rows.append((a, b, None, None, "indication_jaccard"))
    logging.info(f"{len(failed)} drug(s) without SMILES; fallback "
                 f"{'ON' if enable_jaccard_fallback else 'OFF (no edges for them)'}")

    df = pd.DataFrame(rows, columns=["drugsA", "drugsB", "tanimoto", "morgan", "method"])
    ids = sorted(set(df["drugsA"]) | set(df["drugsB"]))
    labels = _resolve_labels(ids, drugbank_names) if ids else {}
    df["drugsA_label"] = df["drugsA"].map(lambda d: labels.get(d, d))
    df["drugsB_label"] = df["drugsB"].map(lambda d: labels.get(d, d))
    df = df[["drugsA", "drugsB", "drugsA_label", "drugsB_label", "tanimoto", "morgan", "method"]]
    from pharmalink_ids import id_forms, in_input_form
    forms = id_forms(indicated_csv, contraindicated_csv)
    
    for col in ("drugsA", "drugsB"):
        df[col] = df[col].map(lambda d: in_input_form(d, forms))

    rev = df.rename(columns={"drugsA": "drugsB", "drugsB": "drugsA",
                             "drugsA_label": "drugsB_label", "drugsB_label": "drugsA_label"})
    df = pd.concat([df, rev[df.columns]], ignore_index=True).drop_duplicates(["drugsA", "drugsB"])
    os.makedirs(Path(output_path).parent, exist_ok=True)
    df.to_csv(output_path, index=False, lineterminator="\n")
    meta = {"threshold": threshold, "drugs": len(all_ids), "drugs_by_vocabulary": kinds,
            "drugs_with_smiles": len(valid),
            "smiles_sources": smiles_df["source"].value_counts().to_dict(),
            "drugs_without_smiles": failed, "fallback": enable_jaccard_fallback,
            "pairs": len(df), "drugbank_vocabulary": drugbank_vocab_csv,
            "version": "1.2",
            "structure_rule": {"parent": "largest carbon-containing fragment",
                               "min_heavy_atoms": MIN_HEAVY_ATOMS, "requires_carbon": True},
            "drugs_excluded_structure": excluded}
    Path(str(output_path).replace(".csv", ".meta.json")).write_text(json.dumps(meta, indent=2), encoding="utf-8")
    logging.info(f"Saved {len(df)} pairs -> {output_path}")
    return df


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description="Compute structural drug similarity")
    p.add_argument("--input-dir", required=True)
    p.add_argument("--output-dir", default=None)
    p.add_argument("--min-indication-set-size", type=int, default=MIN_INDICATION_SET_SIZE)
    p.add_argument("--drugbank-vocab-csv", default=None)
    p.add_argument("--enable-jaccard-fallback", action="store_true", default=False)
    a = p.parse_args()
    ind = Path(a.input_dir)
    out = Path(a.output_dir) if a.output_dir else ind
    r = compute_similar_csv(str(ind / "indicated.csv"), str(ind / "contraindicated.csv"),
                            str(out / "drug_similar.csv"),
                            min_indication_set_size=a.min_indication_set_size,
                            drugbank_vocab_csv=a.drugbank_vocab_csv,
                            enable_jaccard_fallback=a.enable_jaccard_fallback)
    print(f"\nDone: {len(r)} pairs written to {out / 'drug_similar.csv'}")
