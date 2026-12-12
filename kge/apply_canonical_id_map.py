###############################################################################
#                                                                             #
# @file: apply_canonical_id_map.py                                          #
# @description: Applies the canonical_id_map.csv produced by                 #
#               dedupe_drug_identities.py to indicated.csv/contraindicated.csv, #
#               checking whether the same duplicate-entity drugs (resolved   #
#               to both a ChEBI and a DrugBank ID for the same real          #
#               compound) also appear split across these files -- a bigger  #
#               problem than drug_similar.csv alone, since it means that     #
#               drug's actual clinical signal (indications/contraindications) #
#               is fragmented across two graph nodes instead of one.        #
#                                                                             #
# @output: writes cleaned copies of each input file, with any dropped ID     #
#          remapped to its canonical ID and resulting duplicate rows         #
#          removed. Prints exactly how many rows were affected per file, so  #
#          you can tell at a glance whether this was a real, consequential   #
#          issue here or a non-event.                                       #
#                                                                             #
# @usage:                                                                    #
#   python3 apply_canonical_id_map.py \                                    #
#     --canonical-id-map    /data/dataset/canonical_id_map.csv \           #
#     --indicated-csv       /data/dataset/indicated.csv \                  #
#     --contraindicated-csv /data/dataset/contraindicated.csv \            #
#     --output-dir          /data/dataset                                  #
#                                                                             #
###############################################################################

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def load_id_map(path: str) -> dict[str, str]:
    df = pd.read_csv(path)
    return dict(zip(df["old_id"], df["canonical_id"]))


def apply_map_to_pairs(path: str, id_map: dict[str, str]) -> tuple[pd.DataFrame, int, int]:
    """
    Returns (cleaned_df, n_rows_remapped, n_duplicate_rows_removed).
    Assumes a headerless two-column (drug, disease) CSV, matching the rest
    of this pipeline's convention.
    """
    df = pd.read_csv(path, header=None, names=["drug", "disease"], dtype=str)
    before = len(df)

    affected = df["drug"].isin(id_map)
    n_remapped = int(affected.sum())
    df["drug"] = df["drug"].replace(id_map)

    # after remapping, the same (drug, disease) pair might now appear twice
    # (once already under the canonical ID, once freshly remapped) -- drop
    # exact duplicates, keeping the first occurrence
    df = df.drop_duplicates(subset=["drug", "disease"], keep="first").reset_index(drop=True)
    n_dupes_removed = before - len(df)

    return df, n_remapped, n_dupes_removed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--canonical-id-map", required=True)
    parser.add_argument("--indicated-csv", required=True)
    parser.add_argument("--contraindicated-csv", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    id_map = load_id_map(args.canonical_id_map)
    print(f"Loaded {len(id_map)} canonical ID mapping(s) from {args.canonical_id_map}")
    print(f"  {dict(list(id_map.items())[:5])}{' ...' if len(id_map) > 5 else ''}\n")

    any_affected = False
    for label, path in [("indicated", args.indicated_csv), ("contraindicated", args.contraindicated_csv)]:
        cleaned, n_remapped, n_dupes_removed = apply_map_to_pairs(path, id_map)
        out_path = output_dir / f"{label}_deduped.csv"
        cleaned.to_csv(out_path, index=False, header=False)

        if n_remapped > 0:
            any_affected = True
            print(f"{label}.csv: {n_remapped} row(s) referenced a duplicate-entity drug ID "
                  f"and were remapped to the canonical ID; {n_dupes_removed} row(s) removed "
                  f"as exact duplicates after remapping.")
        else:
            print(f"{label}.csv: no rows referenced any of the {len(id_map)} duplicate-entity "
                  f"IDs -- this file was not affected by the issue.")
        print(f"  Wrote -> {out_path}")

    print()
    if any_affected:
        print("At least one file WAS affected -- this drug's clinical signal was split across "
              "two graph nodes before this fix. Worth a mention in the paper alongside the "
              "drug_similar.csv deduplication, since it changes actual indicated/contraindicated "
              "triple counts, not just the auxiliary relation.")
    else:
        print("Neither file was affected -- the duplicate-entity issue was confined to "
              "drug_similar.csv (i.e., only the auxiliary similarity computation encountered "
              "both IDs; the clinical extraction itself consistently used one or the other). "
              "No change to your reported indicated/contraindicated counts is needed.")


if __name__ == "__main__":
    main()