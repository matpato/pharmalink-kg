###############################################################################
#                                                                             #
# @file: build_pharmacotherapydb_csv.py                                      #
# @description: Splits the raw PharmacotherapyDB indications file into the   #
#               DM / SYM / NOT category CSVs consumed by kge_recommender.py, #
#               plus a pooled indicated.csv (DM+SYM) so that Step 1's        #
#               existing structural_similarity.py / disease_similarity.py    #
#               can compute similar.csv / disease_similar.csv unmodified.    #
#                                                                             #
# Does NOT compute any similarity itself -- structural_similarity.py and     #
# disease_similarity.py already fetch SMILES (CHEBI- and DrugBank-ID aware)  #
# and compute Tanimoto/Morgan and DOID-Jaccard similarity respectively, so   #
# duplicating that here would just be a second, untested implementation of   #
# logic that already exists and already works.                              #
#                                                                             #
# IMPORTANT -- pooled indicated.csv is for ID-COLLECTION ONLY.               #
# structural_similarity.py / disease_similarity.py only use indicated.csv    #
# to build the universe of drug/disease IDs to compute pairwise similarity   #
# over -- they never train on it as a relation. kge_recommender.py's graded  #
# schema keeps reading pharmacotherapydb_dm.csv / pharmacotherapydb_sym.csv  #
# separately as two distinct ranking relations; the pooled file here is not  #
# wired into BENCHMARK_CONFIGS and must not be used for training.            #
#                                                                             #
# IMPORTANT -- NOT is not contraindication. PharmacotherapyDB's NOT category #
# means "no evidence of therapeutic benefit," reviewed and rejected by a     #
# curator -- it is NOT evidence of harm. It is written to                    #
# pharmacotherapydb_not.csv for use as curated negative evidence in          #
# evaluation only, and is never merged into contraindicated.csv.             #
# contraindicated.csv must come from a separate safety source (e.g.          #
# DrugCentral, FAERS) -- see --contraindicated-csv below.                    #
#                                                                             #
# @usage:                                                                    #
#   python3 build_pharmacotherapydb_csv.py \                                #
#       --indications-csv /data/benchmark/pharmacotherapydb_raw.tsv \        #
#       --output-dir      /data/benchmark \                                 #
#       --contraindicated-csv /data/benchmark/drugcentral_contraindicated.csv#
#                                                                             #
#   # then, same as the Hetionet path:                                      #
#   bash standalone/run_pharmalink-kg.sh --step 1 --benchmark pharmacotherapydb
#                                                                             #
###############################################################################

from __future__ import annotations

import argparse
import logging
import shutil
from pathlib import Path

import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("build_pharmacotherapydb_csv")

VALID_CATEGORIES = {"DM", "SYM", "NOT"}


# ---------------------------------------------------------------------------- #
# 1. Read the raw indications file
# ---------------------------------------------------------------------------- #

def read_indications(path: Path) -> pd.DataFrame:
    """
    Reads the raw PharmacotherapyDB indications file. Auto-detects the
    delimiter (tab or comma) rather than assuming one.
    Expected columns (case-insensitive, order-independent):
        doid_id, drugbank_id, disease, drug, category, n_curators, n_resources
    Only doid_id, drugbank_id, category are actually required.
    """
    df = pd.read_csv(path, sep=None, engine="python")
    df.columns = [c.strip().lower() for c in df.columns]

    required = {"doid_id", "drugbank_id", "category"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{path}: missing required column(s) {missing}. Found: {list(df.columns)}")

    df["doid_id"] = df["doid_id"].astype(str).str.strip()
    df["drugbank_id"] = df["drugbank_id"].astype(str).str.strip()
    df["category"] = df["category"].astype(str).str.strip().str.upper()

    unknown = set(df["category"].unique()) - VALID_CATEGORIES
    if unknown:
        log.warning(f"Unexpected category value(s) {unknown} -- rows with these will be dropped.")
        df = df[df["category"].isin(VALID_CATEGORIES)]

    counts = df["category"].value_counts()
    log.info(
        f"Read {len(df)} rows from {path}: "
        f"{counts.get('DM', 0)} DM, {counts.get('SYM', 0)} SYM, {counts.get('NOT', 0)} NOT"
    )
    return df


# ---------------------------------------------------------------------------- #
# 2. Split by category
# ---------------------------------------------------------------------------- #

def split_by_category(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """
    Splits into DM / SYM / NOT (drug, disease) pair frames, using
    drugbank_id and doid_id directly -- no ID remapping. Both
    structural_similarity.py (via its CHEBI/DB branch in _fetch_smiles) and
    disease_similarity.py (via normalise(), which already handles
    'DOID:9352' unchanged and 'DOID_9352' -> 'DOID:9352') accept these IDs
    as-is, so no ChEBI pre-mapping step is needed here.
    """
    out = {}
    for cat in ("DM", "SYM", "NOT"):
        sub = df[df["category"] == cat][["drugbank_id", "doid_id"]].drop_duplicates()
        sub.columns = ["drug", "disease"]
        out[cat] = sub.reset_index(drop=True)
        log.info(f"  {cat}: {len(out[cat])} unique (drug, disease) pairs")
    return out


# ---------------------------------------------------------------------------- #
# 3. Write outputs
# ---------------------------------------------------------------------------- #

def write_split_csvs(splits: dict[str, pd.DataFrame], output_dir: Path) -> None:
    """
    Writes the three training/eval files, two columns, no header -- matching
    the format _read_csv_no_header / _read_csv_auto in the similarity
    scripts, and _read_drug_disease_csv in kge_recommender.py, already
    expect and auto-detect.
    """
    filenames = {
        "DM": "pharmacotherapydb_dm.csv",
        "SYM": "pharmacotherapydb_sym.csv",
        "NOT": "pharmacotherapydb_not.csv",   # eval negatives only, never trained on
    }
    for cat, fname in filenames.items():
        path = output_dir / fname
        splits[cat].to_csv(path, index=False, header=False)
        log.info(f"Wrote {len(splits[cat])} rows -> {path}")


def write_pooled_indicated_csv(splits: dict[str, pd.DataFrame], output_dir: Path) -> Path:
    """
    Writes a pooled DM+SYM file as indicated.csv, purely so Step 1's
    structural_similarity.py / disease_similarity.py -- which hard-expect
    files named indicated.csv / contraindicated.csv -- can run unmodified
    against this benchmark's drug/disease ID universe. This file is NOT a
    training relation and is not referenced by BENCHMARK_CONFIGS.
    """
    pooled = pd.concat([splits["DM"], splits["SYM"]], ignore_index=True).drop_duplicates()
    path = output_dir / "pharmacotherapydb_indicated.csv"
    pooled.to_csv(path, index=False, header=False)
    log.info(f"Wrote pooled DM+SYM -> {path} ({len(pooled)} rows, "
             f"ID-collection only -- NOT a training relation)")
    return path


def ensure_contraindicated_csv(output_dir: Path, source: str | None) -> Path:
    """
    Step 1's similarity scripts require a contraindicated.csv to exist.
    PharmacotherapyDB's NOT category is deliberately NOT used here (see
    module docstring) -- contraindication must come from a real safety
    source. If --contraindicated-csv is given, it's copied into place;
    otherwise an empty stub is written with a loud warning, since Step 1
    will run but the resulting similarity graph will be missing any drug or
    disease that only appears via contraindication evidence.
    """
    dest = output_dir / "pharmacotherapydb_contraindicated.csv"
    if source:
        shutil.copy(source, dest)
        log.info(f"Copied contraindicated.csv from {source} -> {dest}")
    elif not dest.exists():
        pd.DataFrame(columns=["drug", "disease"]).to_csv(dest, index=False, header=False)
        log.warning(
            f"No --contraindicated-csv given and {dest} does not already exist -- "
            "wrote an EMPTY contraindicated.csv stub. Step 1 will run, but the drug/"
            "disease universe used for similarity will be missing anything that only "
            "appears via contraindication evidence. Supply a real safety-source file "
            "(e.g. DrugCentral) before a final run."
        )
    else:
        log.info(f"Using existing {dest} (not overwritten).")
    return dest


# ---------------------------------------------------------------------------- #
# 4. Main
# ---------------------------------------------------------------------------- #

def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--input-dir", default=None,
                         help="Directory containing the raw PharmacotherapyDB file. "
                              "Looks for --indications-filename inside it unless "
                              "--indications-csv is given explicitly.")
    parser.add_argument("--indications-filename", default="pharmacotherapydb_indications.csv",
                         help="Filename to look for inside --input-dir "
                              "(default: pharmacotherapydb_indications.csv).")
    parser.add_argument("--indications-csv", default=None,
                         help="Explicit path to the raw PharmacotherapyDB indications file. "
                              "Overrides --input-dir/--indications-filename if given.")
    parser.add_argument("--output-dir", required=True,
                         help="Directory to write pharmacotherapydb_{dm,sym,not}.csv, "
                              "plus indicated.csv / contraindicated.csv for Step 1.")
    parser.add_argument("--contraindicated-csv", default=None,
                         help="Path to a real safety-source contraindicated.csv (e.g. DrugCentral). "
                              "If omitted, an empty stub is written (see warning).")
    args = parser.parse_args()

    if args.indications_csv:
        indications_path = Path(args.indications_csv)
    elif args.input_dir:
        indications_path = Path(args.input_dir) / args.indications_filename
    else:
        raise SystemExit(
            "Must supply either --indications-csv (explicit path) or "
            "--input-dir (looks for --indications-filename inside it)."
        )

    if not indications_path.exists():
        raise SystemExit(
            f"Indications file not found: {indications_path}\n"
            f"Place your raw PharmacotherapyDB export there, or pass "
            f"--indications-csv / --indications-filename to point elsewhere."
        )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    df = read_indications(indications_path)
    splits = split_by_category(df)

    write_split_csvs(splits, output_dir)
    write_pooled_indicated_csv(splits, output_dir)
    ensure_contraindicated_csv(output_dir, args.contraindicated_csv)

    log.info("Done. Next: bash standalone/run_pharmalink-kg.sh --step 1 --benchmark pharmacotherapydb")

if __name__ == "__main__":
    main()