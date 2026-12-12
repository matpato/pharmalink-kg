###############################################################################
#                                                                             #
# @file: dedupe_drug_identities.py                                          #
# @description: Detects and fixes duplicate-entity drug IDs in                #
#               drug_similar.csv -- cases where the SAME real drug got        #
#               resolved to both a CHEBI ID and a DrugBank ID (the DrugBank   #
#               fallback fired even though a ChEBI resolution also exists     #
#               elsewhere in the data), rather than genuinely different but   #
#               chemically-similar drugs.                                    #
#                                                                             #
#               Detection criterion: a pair (drugsA, drugsB) counts as a      #
#               duplicate ONLY if ALL of the following hold --                #
#                 1. drugsA_label == drugsB_label (exact same display name)   #
#                 2. tanimoto == 1.0 AND morgan == 1.0 (perfect score)        #
#                 3. one ID starts with "CHEBI", the other does not           #
#                    (a genuine cross-resolution-system collision)           #
#               This is deliberately narrow: two DIFFERENT real drugs that    #
#               happen to score 1.0/1.0 (e.g. via the Jaccard-over-           #
#               indications fallback for biologics, a separate issue -- see   #
#               Appendix A.1) do NOT have matching names, so they are never   #
#               caught by this filter and are left untouched.                #
#                                                                             #
#               Fix: canonicalize every detected duplicate to its CHEBI ID    #
#               (matching the pipeline's own stated resolution priority --   #
#               ChEBI first, DrugBank only as fallback), remap every OTHER    #
#               row referencing the dropped ID, drop the now-redundant        #
#               self-pair row, and resolve any resulting post-remap          #
#               duplicate edges (same canonical pair appearing twice after    #
#               remapping) by keeping the higher-scoring row.                #
#                                                                             #
# @output: writes a cleaned drug_similar.csv, plus a canonical_id_map.csv     #
#          (old_id -> canonical_id) you can reuse to remap indicated.csv /    #
#          contraindicated.csv too, if the same duplicate drugs appear there  #
#          (worth checking -- this issue isn't necessarily specific to       #
#          drug_similar.csv).                                                #
#                                                                             #
# @usage:                                                                    #
#   python3 dedupe_drug_identities.py \                                    #
#     --drug-similar-csv /data/dataset/drug_similar.csv \                  #
#     --output-dir       /data/dataset                                     #
#                                                                             #
###############################################################################

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def find_duplicate_pairs(df: pd.DataFrame) -> pd.DataFrame:
    """Rows meeting all three duplicate criteria -- see module docstring."""
    same_name = df["drugsA_label"] == df["drugsB_label"]
    perfect_score = (df["tanimoto"] == 1.0) & (df["morgan"] == 1.0)
    a_is_chebi = df["drugsA"].str.startswith("CHEBI")
    b_is_chebi = df["drugsB"].str.startswith("CHEBI")
    cross_system = a_is_chebi != b_is_chebi  # exactly one of the two is CHEBI
    return df[same_name & perfect_score & cross_system]


def build_canonical_map(dupes: pd.DataFrame) -> dict[str, str]:
    """old_id (non-CHEBI) -> canonical_id (CHEBI), one entry per detected duplicate row."""
    id_map = {}
    for _, row in dupes.iterrows():
        if row["drugsA"].startswith("CHEBI"):
            canonical, dropped = row["drugsA"], row["drugsB"]
        else:
            canonical, dropped = row["drugsB"], row["drugsA"]
        if dropped in id_map and id_map[dropped] != canonical:
            print(f"  WARNING: {dropped!r} maps to more than one CHEBI id "
                  f"({id_map[dropped]!r} and {canonical!r}) -- keeping the first seen.")
            continue
        id_map[dropped] = canonical
    return id_map


def apply_map_and_dedupe(df: pd.DataFrame, id_map: dict[str, str]) -> pd.DataFrame:
    # 1. drop the self-pair rows that documented the duplicate itself
    dupe_pair_mask = (
        (df["drugsA"].isin(id_map) & (df["drugsB"] == df["drugsA"].map(id_map)))
        | (df["drugsB"].isin(id_map) & (df["drugsA"] == df["drugsB"].map(id_map)))
    )
    df = df[~dupe_pair_mask].copy()

    # 2. remap every remaining reference to a dropped ID -> its canonical ID
    df["drugsA"] = df["drugsA"].replace(id_map)
    df["drugsB"] = df["drugsB"].replace(id_map)

    # 3. resolve post-remap collisions: same canonical (unordered) pair now
    #    appearing more than once -- keep the higher-scoring row
    df["_pair_key"] = df.apply(lambda r: tuple(sorted((r["drugsA"], r["drugsB"]))), axis=1)
    df["_score"] = df[["tanimoto", "morgan"]].max(axis=1)
    df = df.sort_values("_score", ascending=False).drop_duplicates("_pair_key", keep="first")
    df = df.drop(columns=["_pair_key", "_score"]).reset_index(drop=True)
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drug-similar-csv", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.drug_similar_csv)
    print(f"Read {len(df)} rows from {args.drug_similar_csv}")

    dupes = find_duplicate_pairs(df)
    print(f"\nDetected {len(dupes)} duplicate-entity pair(s):")
    if len(dupes):
        print(dupes[["drugsA", "drugsB", "drugsA_label"]].to_string(index=False))
    else:
        print("  (none found -- nothing to fix)")

    id_map = build_canonical_map(dupes)

    cleaned = apply_map_and_dedupe(df, id_map)
    print(f"\nRows before: {len(df)}  |  after dedup: {len(cleaned)}  "
          f"(removed {len(df) - len(cleaned)}: {len(dupes)} self-pairs + "
          f"{len(df) - len(cleaned) - len(dupes)} post-remap collisions)")

    out_csv = output_dir / "drug_similar_deduped.csv"
    cleaned.to_csv(out_csv, index=False)
    print(f"\nWrote cleaned file -> {out_csv}")

    if id_map:
        map_df = pd.DataFrame(sorted(id_map.items()), columns=["old_id", "canonical_id"])
        map_path = output_dir / "canonical_id_map.csv"
        map_df.to_csv(map_path, index=False)
        print(f"Wrote canonical ID map -> {map_path}")
        print("\nThis same map can be applied to indicated.csv / contraindicated.csv if the "
              "same duplicate drugs appear there too -- worth checking, since this issue isn't "
              "necessarily specific to drug_similar.csv.")


if __name__ == "__main__":
    main()