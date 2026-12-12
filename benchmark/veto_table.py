"""
veto_table.py -- rank-then-veto statistics from saved recommendation files.

Reads every kge_recommendations_<Model>_<tag>.csv in a results folder (the
top-k list per drug that kge_recommender.py writes at the end of a run) and
counts how many of those candidate pairs were vetoed. This is how the veto
tables in Appendix D are built: candidate pairs = drugs x top-k.

No training: it only reads files the published runs already wrote.

Usage:
    python3 veto_table.py --results-dir /output/benchmark/medic --tag k5_dim64_ep1200
    python3 veto_table.py --results-dir /output/dataset        --tag k5_dim64_ep1200

Prints a summary, writes veto_summary_<tag>.csv next to the inputs (or to
--out-dir), and prints LaTeX rows for the table.


PHARMALINK=$(pwd)
sudo docker run --rm --entrypoint python3 \
    -v $PHARMALINK/standalone/output:/output \
    -v $PHARMALINK/benchmark:/opt/airflow/dags/benchmark:ro \
    pharmalink-kg:latest /opt/airflow/dags/benchmark/veto_table.py \
    --results-dir /output/benchmark/medic --tag k5_dim64_ep1200
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd

ORDER = ["RotatE", "TransE", "ComplEx", "DistMult", "RGCN"]   # row order of the paper's tables


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--results-dir", required=True, type=Path)
    ap.add_argument("--tag", default="k5_dim64_ep1200",
                    help="run tag in the file names, e.g. k5_dim64_ep1200")
    ap.add_argument("--out-dir", type=Path, default=None,
                    help="where to write the summary CSV (default: --results-dir)")
    args = ap.parse_args()

    pattern = re.compile(rf"^kge_recommendations_(.+)_{re.escape(args.tag)}\.csv$")
    files = sorted(f for f in args.results_dir.iterdir() if pattern.match(f.name))
    if not files:
        raise SystemExit(f"No kge_recommendations_*_{args.tag}.csv in {args.results_dir}")

    rows = []
    for f in files:
        model = pattern.match(f.name).group(1)
        df = pd.read_csv(f)
        if "vetoed" not in df.columns:
            raise SystemExit(f"{f.name}: no 'vetoed' column")
        vetoed = df["vetoed"].astype(str).str.lower().eq("true")
        n, v = len(df), int(vetoed.sum())
        per_drug = vetoed.groupby(df["drug"]).sum()
        rows.append({
            "model": model,
            "drugs": df["drug"].nunique(),
            "candidate_pairs": n,
            "vetoed": v,
            "vetoed_pct": round(100 * v / n, 2) if n else float("nan"),
            "drugs_with_any_veto": int((per_drug > 0).sum()),
            "max_vetoed_per_drug": int(per_drug.max()) if len(per_drug) else 0,
            "file": f.name,
        })

    out = pd.DataFrame(rows)
    out["order"] = out["model"].map({m: i for i, m in enumerate(ORDER)}).fillna(99)
    out = out.sort_values("order").drop(columns="order")

    print(out.drop(columns="file").to_string(index=False))
    out_dir = args.out_dir or args.results_dir
    out_path = out_dir / f"veto_summary_{args.tag}.csv"
    out.to_csv(out_path, index=False)
    print(f"\nSaved {out_path}")

    print("\nLaTeX rows (Model & Vetoed & Vetoed %):")
    for r in out.itertuples():
        print(f"{r.model:<8} & ${r.vetoed:,}$ & ${r.vetoed_pct:.2f}\\%$ \\\\".replace(",", "{,}"))
    pairs = out["candidate_pairs"].unique()
    print(f"\nCandidate pairs per model: {', '.join(f'{p:,}' for p in pairs)}"
          + ("" if len(pairs) == 1 else "  <-- differs between models: some drugs were skipped"))


if __name__ == "__main__":
    main()


"""
It prints, for each model:
    - candidate pairs
    - vetoed count and percentage
    - how many drugs had at least one veto
It also prints ready-made LaTeX rows for the table and saves veto_summary_k5_dim64_ep1200.csv in the same folder. Expect about 18,380 candidate pairs per model (1,838 drugs × 10).
As a consistency check, run it on PharmaLinkDB too, with --results-dir /output/dataset. The numbers should match your existing PharmaLinkDB veto table. If they do, the MeDIC numbers were produced the same way, and the two tables are comparable.


OUTPUT

   model  drugs  candidate_pairs  vetoed  vetoed_pct  drugs_with_any_veto  max_vetoed_per_drug
  RotatE   1838            18380       0        0.00                    0                    0
  TransE   1838            18380     104        0.57                   86                    5
 ComplEx   1838            18380      32        0.17                   32                    1
DistMult   1838            18380     298        1.62                  139                    7
    RGCN   1838            18380    1501        8.17                  556                    9

Saved /output/benchmark/medic/veto_summary_k5_dim64_ep1200.csv

LaTeX rows (Model & Vetoed & Vetoed %):
RotatE   & $0$ & $0.00\%$ \\
TransE   & $104$ & $0.57\%$ \\
ComplEx  & $32$ & $0.17\%$ \\
DistMult & $298$ & $1.62\%$ \\
RGCN     & $1{,}501$ & $8.17\%$ \\
"""