###############################################################################
#                                                                             #
# @file: find_matching_doid_release.py                                      #
# @description: Reruns disease_similarity.py once per candidate dated DO    #
#               release (--obo-file), holding indicated.csv/contraindicated  #
#               .csv constant, to find which release the old run's          #
#               disease_similar.csv was actually built from.                #
#                                                                             #
#               Rationale: the old and new disease_similar.csv touch mostly #
#               disjoint disease sets (129 vs 444 diseases, only 42          #
#               overlapping) despite the SAME ~884-disease input vocabulary  #
#               and SAME 0.7 threshold -- ruled out ORDO (only 4.5% of the   #
#               newly-touched diseases) and degree drift (zero drift on the  #
#               42 shared diseases) as explanations. The remaining candidate #
#               is that OBO_URL points at a live, unpinned `main` branch, so #
#               two runs at different times computed ancestor sets from      #
#               different DO ontology snapshots.                            #
#                                                                             #
#               This script tests that directly: for each candidate release, #
#               rerun disease_similarity.py with the SAME new indicated/     #
#               contraindicated data and see which release's output most    #
#               closely reproduces the OLD run's touched-disease footprint. #
#                                                                             #
# @usage:                                                                    #
#   python3 find_matching_doid_release.py \                                #
#     --indicated-csv       /data/dataset/indicated.csv \                  #
#     --contraindicated-csv /data/dataset/contraindicated.csv \            #
#     --obo-release-dir     /data/doid_releases \                          #
#     --old-diagnostic-csv  /data/disease_similarity_diagnostic_old.csv \  #
#     --disease-similarity-script /opt/airflow/dags/similarities/disease_similarity.py \
#     --output-dir          /data/release_search                          #
#                                                                             #
###############################################################################

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import pandas as pd


def touched_diseases(disease_sim_csv: str) -> set[str]:
    df = pd.read_csv(disease_sim_csv)
    return set(df["diseaseA"].astype(str)) | set(df["diseaseB"].astype(str))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Find which dated DO release the old disease_similar.csv was built from"
    )
    parser.add_argument("--indicated-csv", required=True)
    parser.add_argument("--contraindicated-csv", required=True)
    parser.add_argument("--obo-release-dir", required=True,
                         help="Directory of doid_v*.obo candidate files")
    parser.add_argument("--old-diagnostic-csv", required=True,
                         help="disease_similarity_diagnostic_old.csv (has diseaseA/diseaseB columns)")
    parser.add_argument("--disease-similarity-script", required=True,
                         help="Path to disease_similarity.py in this environment")
    parser.add_argument("--threshold", type=float, default=0.7)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    old_diagnostic = pd.read_csv(args.old_diagnostic_csv)
    old_touched = set(old_diagnostic["diseaseA"].astype(str)) | set(old_diagnostic["diseaseB"].astype(str))
    print(f"OLD run touched {len(old_touched)} diseases (target to match)")

    obo_files = sorted(Path(args.obo_release_dir).glob("doid_v*.obo"))
    if not obo_files:
        sys.exit(f"No doid_v*.obo files found in {args.obo_release_dir}")

    results = []
    for obo_file in obo_files:
        tag = obo_file.stem.replace("doid_", "")
        candidate_csv = output_dir / f"disease_similar_{tag}.csv"
        print(f"\n--- Trying {tag} ---")

        cmd = [
            "python3", args.disease_similarity_script,
            "--indicated-csv", args.indicated_csv,
            "--contraindicated-csv", args.contraindicated_csv,
            "--obo-file", str(obo_file),
            "--threshold", str(args.threshold),
            "--output-dir", str(output_dir),
        ]
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            print(f"  FAILED: {result.stderr[-500:]}")
            continue

        # disease_similarity.py writes disease_similar.csv into --output-dir;
        # rename per-candidate so successive runs don't overwrite each other
        produced = output_dir / "disease_similar.csv"
        if not produced.exists():
            print(f"  FAILED: expected output not found at {produced}")
            continue
        produced.rename(candidate_csv)

        candidate_touched = touched_diseases(str(candidate_csv))
        overlap = old_touched & candidate_touched
        jaccard = len(overlap) / len(old_touched | candidate_touched) if (old_touched | candidate_touched) else 0.0

        print(f"  touched={len(candidate_touched)}  overlap_with_old={len(overlap)}  "
              f"jaccard_vs_old={jaccard:.3f}")
        results.append({
            "release": tag, "touched": len(candidate_touched),
            "overlap_with_old": len(overlap), "jaccard_vs_old": jaccard,
        })

    if not results:
        sys.exit("No candidate release produced usable output -- check disease_similarity.py errors above.")

    summary = pd.DataFrame(results).sort_values("jaccard_vs_old", ascending=False)
    print("\n" + "=" * 60)
    print("Ranked by similarity to the OLD run's touched-disease set:")
    print(summary.to_string(index=False))
    summary.to_csv(output_dir / "release_search_summary.csv", index=False)
    print(f"\nBest match: {summary.iloc[0]['release']} "
          f"(Jaccard={summary.iloc[0]['jaccard_vs_old']:.3f} vs. old run)")


if __name__ == "__main__":
    main()
