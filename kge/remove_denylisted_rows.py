#!/usr/bin/env python3
"""
remove_denylisted_rows.py

Drops rows from a set of CSV files wherever a drug/disease column matches
a known-bad entity id -- combining three distinct denylists we've built up
this session (they're different failure modes, kept separate rather than
merged into one undifferentiated list):

  ROOT_TERMS         -- Disease Ontology / Orphanet root/placeholder nodes
                         (e.g. DOID:4 = generic "disease"). Signals a failed
                         normalisation upstream, not a real diagnosis.
  NON_DRUG_IDS        -- valid ChEBI compounds that aren't therapeutics
                         (water, urea, ...) -- an extraction-side category
                         error on the drug column, not a bad ID.
  GENERIC_DISEASE_IDS -- valid DOID/Orphanet entities that are real but too
                         broad to be a useful diagnosis (e.g. "cancer").

Works on ANY set of CSVs that have a drug-id and/or disease-id column --
indicated.csv/contraindicated.csv (drug_id,disease_id), kge_recommendations_*.csv
(drug,disease), etc. Column names are configurable via --drug-col/--disease-col
since they differ across files in this pipeline.

Usage:
    python3 remove_denylisted_rows.py \
        --input-dir ./output/dataset \
        --pattern "kge_recommendations_*.csv" \
        --drug-col drug --disease-col disease \
        --output-dir ./output/dataset/cleaned

    python3 remove_denylisted_rows.py \
        --input-dir ./dataset \
        --pattern "indicated.csv,contraindicated.csv" \
        --drug-col drug_id --disease-col disease_id \
        --output-dir ./dataset/cleaned

Extra ids can be layered on top of the built-in lists without editing this
file, via a plain text file (one id per line, '#' comments allowed):
    --extra-drug-ids my_extra_drug_denylist.txt
    --extra-disease-ids my_extra_disease_denylist.txt
"""

from __future__ import annotations

import argparse
import glob
import os

import pandas as pd

# --------------------------------------------------------------------------
# Built-in denylists -- keep in sync with build_kg_mapping.py's copies if
# you also update the lists there; not imported directly since this script
# is meant to be runnable standalone against ANY file set, not just the
# indicated/contraindicated pair CSVs build_kg_mapping.py touches.
# --------------------------------------------------------------------------
ROOT_TERMS = {
    "DOID:4", "DOID_4",
    "Orphanet_377788",  # "Disease"
    "Orphanet_377789",  # "Malformation syndrome"
    "Orphanet_377790",  # "Biological anomaly"
    "Orphanet_377791",  # "Morphological anomaly"
    "Orphanet_377792",  # "Clinical syndrome"
    "Orphanet_377793",  # "Particular clinical situation in a disease or syndrome"
}

NON_DRUG_IDS = {
    "CHEBI:15377",  # water
    "CHEBI:16199",  # urea
    # add more as confirmed -- see the id_to_name.csv discovery query
}

GENERIC_DISEASE_IDS = {
    "DOID:162",  # cancer
    # add more as confirmed
}


def _load_extra_ids(path: str | None) -> set[str]:
    if not path:
        return set()
    with open(path) as f:
        return {
            line.strip() for line in f
            if line.strip() and not line.strip().startswith("#")
        }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--pattern", default="*.csv",
                         help="Comma-separated glob pattern(s), relative to --input-dir. "
                              "E.g. 'kge_recommendations_*.csv' or 'indicated.csv,contraindicated.csv'")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--drug-col", default=None,
                         help="Column name to check against drug-side denylists (NON_DRUG_IDS). "
                              "Omit if the file has no drug column.")
    parser.add_argument("--disease-col", default=None,
                         help="Column name to check against disease-side denylists "
                              "(ROOT_TERMS, GENERIC_DISEASE_IDS). Omit if the file has no disease column.")
    parser.add_argument("--extra-drug-ids", default=None,
                         help="Path to a text file of additional drug ids to drop, one per line.")
    parser.add_argument("--extra-disease-ids", default=None,
                         help="Path to a text file of additional disease ids to drop, one per line.")
    parser.add_argument("--dry-run", action="store_true",
                         help="Report what would be removed without writing any output files.")
    args = parser.parse_args()
    if args.drug_col is None and args.disease_col is None:
        parser.error("At least one of --drug-col / --disease-col is required.")
    return args


def main() -> None:
    args = parse_args()

    drug_denylist = NON_DRUG_IDS | _load_extra_ids(args.extra_drug_ids)
    disease_denylist = ROOT_TERMS | GENERIC_DISEASE_IDS | _load_extra_ids(args.extra_disease_ids)

    patterns = [p.strip() for p in args.pattern.split(",")]
    input_files = sorted({
        f for pattern in patterns
        for f in glob.glob(os.path.join(args.input_dir, pattern))
    })
    if not input_files:
        print(f"No files matched {args.pattern!r} in {args.input_dir}")
        return

    if not args.dry_run:
        os.makedirs(args.output_dir, exist_ok=True)

    total_removed = 0
    for path in input_files:
        df = pd.read_csv(path)
        before = len(df)

        removed_by_reason: dict[str, int] = {}

        if args.drug_col:
            if args.drug_col not in df.columns:
                print(f"  {os.path.basename(path)}: WARNING -- column '{args.drug_col}' not found, skipping drug-side filter")
            else:
                mask = df[args.drug_col].astype(str).isin(drug_denylist)
                removed_by_reason["non-drug id"] = int(mask.sum())
                df = df[~mask]

        if args.disease_col:
            if args.disease_col not in df.columns:
                print(f"  {os.path.basename(path)}: WARNING -- column '{args.disease_col}' not found, skipping disease-side filter")
            else:
                mask = df[args.disease_col].astype(str).isin(disease_denylist)
                removed_by_reason["root/generic disease id"] = int(mask.sum())
                df = df[~mask]

        df = df.reset_index(drop=True)
        after = len(df)
        removed = before - after
        total_removed += removed

        reason_str = ", ".join(f"{v} {k}" for k, v in removed_by_reason.items() if v > 0)
        status = "[dry-run] would drop" if args.dry_run else "dropped"
        print(f"  {os.path.basename(path)}: {status} {removed}/{before} row(s)"
              + (f" ({reason_str})" if reason_str else ""))

        if not args.dry_run:
            out_path = os.path.join(args.output_dir, os.path.basename(path))
            df.to_csv(out_path, index=False)

    print(f"\nTotal rows removed across {len(input_files)} file(s): {total_removed}")
    if args.dry_run:
        print("(dry run -- no files were written; drop --dry-run to actually write cleaned files)")


if __name__ == "__main__":
    main()