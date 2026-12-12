###############################################################################
#                                                                             #
# @file: diagnose_disease_similarity.py                                      #
# @description: Free, no-retraining diagnostic for the "No disease           #
#               similarity beats Full model" finding. Two stratifications,   #
#               computed purely from existing CSVs -- no model re-run:       #
#                                                                             #
#               1. By source ontology (DO vs ORDO). Disease-similarity       #
#                  edges are only ever computed within one ontology, never   #
#                  across (per Appendix A.2), so every edge is unambiguously #
#                  DO-DO or ORDO-ORDO. If the harmful effect is concentrated #
#                  in ORDO edges, that's direct support for "this is new     #
#                  since ORDO was added" rather than a property of disease   #
#                  similarity in general.                                    #
#                                                                             #
#               2. By clinical degree. The stated rationale for auxiliary    #
#                  similarity relations is densifying LOW-degree entities    #
#                  (§3.1/A.2). If similarity edges disproportionately touch  #
#                  already-HIGH-degree diseases instead, that's a direct     #
#                  mechanistic account for why they add noise rather than    #
#                  signal: well-constrained embeddings getting perturbed by  #
#                  edges they didn't need, rather than sparse ones getting   #
#                  the densification they were meant to receive.            #
#                                                                             #
# @output: prints a summary report; optionally writes per-edge and           #
#          per-disease CSVs with degree + ontology annotations for further   #
#          inspection.                                                       #
#                                                                             #
# @usage:                                                                    #
#   python3 diagnose_disease_similarity.py \                               #
#     --indicated-csv       /data/indicated.csv \                          #
#     --contraindicated-csv /data/contraindicated.csv \                    #
#     --disease-similar-csv /data/disease_similar.csv \                    #
#     [--output-dir /data/diagnostic]                                      #
#                                                                             #
###############################################################################

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def _read_pair_csv(path: str) -> pd.DataFrame:
    """Same headerless-with-autodetect convention as the rest of the pipeline."""
    df = pd.read_csv(path, header=None)
    first_cell = str(df.iloc[0, 0])
    if not any(c.isdigit() for c in first_cell):
        df = df.iloc[1:].reset_index(drop=True)
    df = df.iloc[:, :2]
    df.columns = ["drug_id", "disease_id"]
    return df.reset_index(drop=True)


def ontology_of(disease_id: str) -> str:
    """DO ids look like 'DOID:1234'; ORDO ids look like 'Orphanet_1234' / 'ORPHA:1234'."""
    d = str(disease_id).upper()
    if d.startswith("DOID"):
        return "DO"
    if d.startswith("ORPHANET") or d.startswith("ORPHA"):
        return "ORDO"
    return "UNKNOWN"


def compute_clinical_degree(indicated: pd.DataFrame, contraindicated: pd.DataFrame) -> pd.Series:
    """disease_id -> count of indicated + contraindicated edges touching it."""
    all_disease_mentions = pd.concat([indicated["disease_id"], contraindicated["disease_id"]])
    return all_disease_mentions.value_counts()


def stratify_by_ontology(disease_sim: pd.DataFrame, degree: pd.Series) -> pd.DataFrame:
    rows = []
    for _, r in disease_sim.iterrows():
        onto_a, onto_b = ontology_of(r["diseaseA"]), ontology_of(r["diseaseB"])
        # per Appendix A.2, edges are always same-ontology; flag if that's violated
        onto = onto_a if onto_a == onto_b else f"MIXED({onto_a}/{onto_b})"
        deg_a = degree.get(r["diseaseA"], 0)
        deg_b = degree.get(r["diseaseB"], 0)
        rows.append({
            "diseaseA": r["diseaseA"], "diseaseB": r["diseaseB"],
            "ontology": onto, "score": r.get("score", None),
            "degree_A": deg_a, "degree_B": deg_b,
            "min_degree": min(deg_a, deg_b), "max_degree": max(deg_a, deg_b),
        })
    return pd.DataFrame(rows)


def summarize(annotated: pd.DataFrame) -> None:
    print(f"\nTotal disease-similarity edges: {len(annotated)}")

    mixed = annotated[annotated["ontology"].str.startswith("MIXED")]
    if not mixed.empty:
        print(f"WARNING: {len(mixed)} edge(s) cross DO/ORDO -- violates the "
              f"same-ontology-only rule in Appendix A.2. Investigate separately.")

    print("\n--- By source ontology ---")
    for onto, grp in annotated.groupby("ontology"):
        if onto.startswith("MIXED"):
            continue
        print(f"\n{onto}: {len(grp)} edges")
        print(f"  score        mean={grp['score'].mean():.3f}  median={grp['score'].median():.3f}  "
              f"min={grp['score'].min():.3f}  max={grp['score'].max():.3f}")
        print(f"  min_degree   mean={grp['min_degree'].mean():.2f}  median={grp['min_degree'].median():.1f}")
        print(f"  max_degree   mean={grp['max_degree'].mean():.2f}  median={grp['max_degree'].median():.1f}")
        low_degree_edges = (grp["max_degree"] <= 2).sum()
        print(f"  edges where BOTH diseases have degree <= 2 (the stated densification "
              f"target): {low_degree_edges} ({100*low_degree_edges/len(grp):.1f}%)")
        high_degree_edges = (grp["min_degree"] >= 10).sum()
        print(f"  edges where BOTH diseases already have degree >= 10 (arguably "
              f"didn't need densifying): {high_degree_edges} ({100*high_degree_edges/len(grp):.1f}%)")

    print("\n--- By clinical degree (all ontologies combined) ---")
    print(f"  Mean max_degree across all edges: {annotated['max_degree'].mean():.2f}")
    print(f"  Mean min_degree across all edges: {annotated['min_degree'].mean():.2f}")
    print(f"  Edges touching at least one degree-0 disease (pure densification case): "
          f"{(annotated['min_degree'] == 0).sum()} "
          f"({100*(annotated['min_degree'] == 0).mean():.1f}%)")
    print(f"  Edges where BOTH diseases already have degree >= 10: "
          f"{(annotated['min_degree'] >= 10).sum()} "
          f"({100*(annotated['min_degree'] >= 10).mean():.1f}%)")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Diagnose why disease similarity underperforms Indication only / No disease sim"
    )
    parser.add_argument("--indicated-csv", required=True)
    parser.add_argument("--contraindicated-csv", required=True)
    parser.add_argument("--disease-similar-csv", required=True)
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args()

    indicated = _read_pair_csv(args.indicated_csv)
    contraindicated = _read_pair_csv(args.contraindicated_csv)
    disease_sim = pd.read_csv(args.disease_similar_csv)

    degree = compute_clinical_degree(indicated, contraindicated)
    annotated = stratify_by_ontology(disease_sim, degree)

    summarize(annotated)

    if args.output_dir:
        output_dir = Path(args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        out_path = output_dir / "disease_similarity_diagnostic.csv"
        annotated.to_csv(out_path, index=False)
        print(f"\nWrote per-edge diagnostic detail -> {out_path}")


if __name__ == "__main__":
    main()