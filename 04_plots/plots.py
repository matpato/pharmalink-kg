###############################################################################
#                                                                             #
# @file: plots.py                                                             #
# @description: Plot KGE drug-disease recommendations as directed subgraphs,  #
# colour-coded by vetoed (red) / recommended (green).                         #
#                                                                             #
# Modes:
#   --plot-mode drug           one subgraph per drug -- all diseases for that drug
#   --plot-mode disease         one subgraph per disease -- all drugs linked to it
#   --plot-mode combined        single figure with given drugs + diseases together
#   --plot-mode disease-batch    auto-generate one plot per disease with >= N drugs
#   --plot-mode summary          write a compact CSV table (paper-friendly, no plots)
#
# Usage:
#     python3 plots.py --csv recs.csv --drug CHEBI:10023
#     python3 plots.py --csv recs.csv --plot-mode disease --disease DOID:3382
#     python3 plots.py --csv recs.csv --plot-mode combined --drug CHEBI:10023 --disease DOID:3382
#     python3 plots.py --csv recs.csv --plot-mode disease-batch --min-drugs 3 --max-plots 20
#     python3 plots.py --csv recs.csv --plot-mode summary --n-diseases 10 --n-drugs-per-disease 5
#     python3 plots.py --plot-mode agreement \
#       --csv /output/dataset/kge_recommendations_RotatE_dim64_ep1200.csv \
#             /output/dataset/kge_recommendations_TransE_dim64_ep1200.csv \
#           /output/dataset/kge_recommendations_DistMult_dim64_ep1200.csv \
#       --plot-models RotatE TransE DistMult \
#       --output-dir /output/plots
#   python3 plots.py --csv results_per_fold.csv --mode boxplot --output-dir /output/plots
#   python3 plots.py --mode veto-agreement \
#         --csv /output/dataset/kge_recommendations_RotatE_dim64_ep1200.csv \
#           /output/dataset/kge_recommendations_DistMult_dim64_ep1200.csv \
#       --model-names RotatE DistMult \
#       --output-dir /output/plots
#                                                                             #
# @date: July 2026                                                            #
# @version: 1.1                                                               #
#                                                                             #
# (author: Matilde Pato)                                                      #
#                                                                             #
###############################################################################


from __future__ import annotations

import argparse
from pathlib import Path

import warnings
warnings.filterwarnings("ignore", message="This figure includes Axes")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import pandas as pd
import numpy as np

from itertools import combinations
import re


def _infer_model_name(csv_path: str) -> str:
    """
    Derive a clean model name from a recommendations CSV filename, e.g.:
        kge_recommendations_RGCN_k3_dim64_ep1200.csv          -> RGCN
        kge_recommendations_ComplEx_dim64_ep200.csv           -> ComplEx
        dataset_kge_recommendations_RotatE_k5_dim64_ep800.csv -> RotatE

    Strips the known prefixes, then strips any trailing run of
    _k<digits> / _dim<digits> / _ep<digits> tokens (in any order/combination),
    so it stays correct whether or not the filename includes a fold count.
    Used only for automatic inference when --model-names isn't given --
    run_suffix (used to build output filenames) intentionally keeps the
    dim/epoch/k info and is untouched by this.
    """
    stem = (Path(csv_path).stem
            .replace("dataset_kge_recommendations_", "")
            .replace("kge_recommendations_", ""))
    return re.sub(r"(_k\d+|_dim\d+|_ep\d+)+$", "", stem)


def _draw(G, edge_labels, node_color, title, output_path, figsize=(10, 8)):
    pos = nx.spring_layout(G, seed=42, k=1.2)
    colors = [G[u][v]["color"] for u, v in G.edges()]

    plt.figure(figsize=figsize)
    nx.draw(G, pos, edge_color=colors, with_labels=True,
            node_size=800, font_size=7, arrows=True,
            node_color=node_color, arrowsize=14)
    nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_labels, font_size=6)

    plt.plot([], [], color="green", label="Recommended")
    plt.plot([], [], color="red", label="Vetoed (contraindicated)")
    plt.legend(loc="upper left", fontsize=8)

    plt.title(title)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    print(f"Saved -> {output_path}")


def plot_recommendations(rec_df, drug, output_path, top_n=None):
    """Subgraph for one drug -- all its candidate diseases."""
    sub = rec_df[rec_df["drug"] == drug].copy()
    if sub.empty:
        raise ValueError(f"No rows found for drug '{drug}'.")
    if top_n is not None:
        sub = sub.sort_values("indicated_score", ascending=False).head(top_n)

    G = nx.DiGraph()
    edge_labels = {}
    for _, row in sub.iterrows():
        color = "red" if row["vetoed"] else "green"
        G.add_edge(row["drug"], row["disease"], color=color)
        edge_labels[(row["drug"], row["disease"])] = f"{row['indicated_score']:.1f}"

    _draw(G, edge_labels, "lightblue", f"Recommendations for {drug}", output_path)


def plot_disease_subgraph(rec_df, disease, output_path, top_n=None):
    """Subgraph for one disease -- every drug linked to it."""
    sub = rec_df[rec_df["disease"] == disease].copy()
    if sub.empty:
        raise ValueError(f"No rows found for disease '{disease}'.")
    if top_n is not None:
        sub = sub.sort_values("indicated_score", ascending=False).head(top_n)

    G = nx.DiGraph()
    edge_labels = {}
    for _, row in sub.iterrows():
        color = "red" if row["vetoed"] else "green"
        G.add_edge(row["drug"], row["disease"], color=color)
        edge_labels[(row["drug"], row["disease"])] = f"{row['indicated_score']:.1f}"

    _draw(G, edge_labels, "lightyellow", f"Drugs linked to {disease}", output_path)


def plot_combined_subgraph(rec_df, drugs, diseases, output_path, top_n=None):
    """
    Combined subgraph: every edge touching any given drug OR disease.
    E.g. CHEBI:10023 + DOID:3382 shows CHEBI:10023's full neighbourhood
    AND every other drug also connected to DOID:3382, in one figure.
    """
    drugs = set(drugs or [])
    diseases = set(diseases or [])
    mask = pd.Series(False, index=rec_df.index)
    if drugs:
        mask |= rec_df["drug"].isin(drugs)
    if diseases:
        mask |= rec_df["disease"].isin(diseases)
    sub = rec_df[mask].copy()
    if sub.empty:
        raise ValueError("No matching rows for the given drugs/diseases.")
    if top_n is not None:
        sub = sub.sort_values("indicated_score", ascending=False).groupby("drug").head(top_n)

    G = nx.DiGraph()
    edge_labels = {}
    for _, row in sub.iterrows():
        color = "red" if row["vetoed"] else "green"
        G.add_edge(row["drug"], row["disease"], color=color)
        edge_labels[(row["drug"], row["disease"])] = f"{row['indicated_score']:.1f}"

    _draw(G, edge_labels, "lightblue", "Combined drug-disease subgraph",
          output_path, figsize=(12, 10))


def plot_disease_batch(rec_df, output_dir, min_drugs=2, top_n=None, max_plots=None):
    """
    Generate one combined plot per disease that has at least `min_drugs`
    connected drugs, so each figure directly compares which drugs are
    recommended vs vetoed for that disease, without specifying pairs by hand.
    """
    disease_counts = rec_df.groupby("disease")["drug"].nunique()
    qualifying = disease_counts[disease_counts >= min_drugs].sort_values(ascending=False)

    if max_plots is not None:
        qualifying = qualifying.head(max_plots)

    print(f"Diseases with >= {min_drugs} connected drugs: {len(qualifying)}")

    for disease, n_drugs in qualifying.items():
        safe = str(disease).replace(":", "_")
        output_path = Path(output_dir) / f"disease_{safe}.png"
        try:
            plot_disease_subgraph(rec_df, disease, str(output_path), top_n=top_n)
        except Exception as e:
            print(f"  skipped {disease}: {e}")


def summarize_top_recommendations(rec_df, n_diseases=10, n_drugs_per_disease=5):
    """
    Compact table: top N diseases by connected-drug count, with their top
    drugs and veto status. Paper-friendly alternative to a wall of plots.
    """
    disease_counts = rec_df.groupby("disease")["drug"].nunique().sort_values(ascending=False)
    top_diseases = disease_counts.head(n_diseases).index

    rows = []
    for disease in top_diseases:
        sub = rec_df[rec_df["disease"] == disease].sort_values(
            "indicated_score", ascending=False
        ).head(n_drugs_per_disease)
        for _, row in sub.iterrows():
            rows.append({
                "disease": disease,
                "drug": row["drug"],
                "indicated_score": round(row["indicated_score"], 2),
                "contraindicated_score": round(row["contraindicated_score"], 2),
                "status": "vetoed" if row["vetoed"] else "recommended",
            })
    return pd.DataFrame(rows)

def plot_agreement(dfs: dict[str, pd.DataFrame], output_path: str, top_n: int | None = None,
                    random_seed: int = 0) -> None:
    """
    Cross-model recommendation agreement: for each drug present in every
    model's dataframe, computes the Jaccard overlap between each pair of
    models' candidate disease sets (top_n per drug if given, else all rows
    present per drug in the input CSV), then plots the per-drug overlap
    distribution as a violin plot with jittered raw points, one violin per
    model pair. Requires >= ~15-20 common drugs per pair to be a legitimate
    density estimate; prints the actual n so this can be checked at a glance.

    dfs: {model_name: dataframe}, each with at least columns drug, disease,
         and indicated_score if top_n is used.
    """
    def candidate_sets(df: pd.DataFrame) -> pd.Series:
        if top_n is not None:
            df = (df.sort_values("indicated_score", ascending=False)
                    .groupby("drug").head(top_n))
        return df.groupby("drug")["disease"].apply(set)

    drug_sets = {model: candidate_sets(df) for model, df in dfs.items()}
    common_drugs = sorted(set.intersection(*(set(s.index) for s in drug_sets.values())))
    if not common_drugs:
        raise ValueError("No drugs common to all provided CSVs.")

    def jaccard(a: set, b: set) -> float:
        if not a and not b:
            return float("nan")
        return len(a & b) / len(a | b)

    pairwise: dict[tuple[str, str], list[float]] = {}
    for model_a, model_b in combinations(dfs.keys(), 2):
        scores = [jaccard(drug_sets[model_a][d], drug_sets[model_b][d]) for d in common_drugs]
        pairwise[(model_a, model_b)] = [s for s in scores if s == s]  # drop NaN

    labels = [f"{a} vs\n{b}" for (a, b) in pairwise]
    data = list(pairwise.values())

    fig, ax = plt.subplots(figsize=(max(7, 2.2 * len(data)), 5.5))
    parts = ax.violinplot(data, showmedians=True, widths=0.75)
    for pc in parts["bodies"]:
        pc.set_facecolor("#4c72b0")
        pc.set_alpha(0.6)
    for key in ["cmedians", "cbars", "cmins", "cmaxes"]:
        parts[key].set_color("#2a2a2a")

    rng = np.random.default_rng(random_seed)
    for i, scores in enumerate(data, start=1):
        x = i + rng.uniform(-0.08, 0.08, size=len(scores))
        ax.scatter(x, scores, s=6, color="#333333", alpha=0.25, zorder=3)

    ax.set_xticks(range(1, len(labels) + 1))
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylabel("Per-drug top-$k$ candidate Jaccard overlap", fontsize=10)
    ax.set_title(f"Cross-model recommendation agreement (n={len(common_drugs)} drugs)", fontsize=11)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_ylim(-0.05, 1.05)
    for i, scores in enumerate(data, start=1):
        ax.annotate(f"mean={np.mean(scores):.3f}", xy=(i, 1.0), ha="center",
                    fontsize=8.5, color="#555555")

    plt.tight_layout()
    plt.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"Saved -> {output_path}")
    for (a, b), scores in pairwise.items():
        print(f"  {a} vs {b}: mean={np.mean(scores):.3f}, median={np.median(scores):.3f}, n={len(scores)}")

def plot_mrr_ablation_boxplots(df: pd.DataFrame, out_dir: Path):
    """Boxplot of per-fold MRR across ablation experiments, one figure per (relation, k)."""
    EXPERIMENT_ORDER = [
        "Full model", "No drug similarity", "No disease similarity",
        "No contraindication", "No veto", "Indication only",
    ]
    MODEL_ORDER = ["RotatE", "DistMult", "TransE", "RGCN", "ALS", "BPR", "ComplEx"]

    for relation in df["relation"].dropna().unique():
        for k_val in sorted(df["k"].dropna().unique()):
            sub = df[(df["relation"] == relation) & (df["k"] == k_val)]
            experiments = [e for e in EXPERIMENT_ORDER if e in sub["experiment"].unique()]
            models = [m for m in MODEL_ORDER if m in sub["model"].unique()]
            if not experiments or not models:
                continue

            width = 0.8 / len(models)
            fig, ax = plt.subplots(figsize=(1.8 * len(experiments) + 2, 6))
            colors = plt.cm.tab10(np.linspace(0, 1, len(models)))

            for mi, model in enumerate(models):
                positions, box_data = [], []
                for ei, exp in enumerate(experiments):
                    cell = sub[(sub["experiment"] == exp) & (sub["model"] == model)]["MRR"]
                    if cell.empty:
                        continue
                    positions.append(ei + (mi - (len(models) - 1) / 2) * width)
                    box_data.append(cell.values)
                if not box_data:
                    continue
                bp = ax.boxplot(box_data, positions=positions, widths=width * 0.9,
                                 patch_artist=True, showfliers=False)
                for patch in bp["boxes"]:
                    patch.set_facecolor(colors[mi])
                    patch.set_alpha(0.7)
                for med in bp["medians"]:
                    med.set_color("black")
                ax.plot([], [], color=colors[mi], label=model, linewidth=8, alpha=0.7)

            ax.set_xticks(range(len(experiments)))
            ax.set_xticklabels(experiments, rotation=20, ha="right")
            ax.set_ylabel("Filtered MRR")
            ax.set_title(f"{relation} -- {int(k_val)}-fold CV")
            ax.legend(title="Model", bbox_to_anchor=(1.02, 1), loc="upper left")
            ax.grid(axis="y", alpha=0.3)
            fig.tight_layout()

            out_path = out_dir / f"boxplot_{relation}_k{int(k_val)}.png"
            fig.savefig(out_path, dpi=150, bbox_inches="tight")
            print(f"Saved -> {out_path}")
            plt.close(fig)

def cohens_kappa(a: pd.Series, b: pd.Series) -> float:
    """
    Chance-corrected agreement between two boolean veto-decision series.
    Preferred over raw agreement rate here because vetoes are typically the
    minority class -- two models that both mostly say 'recommended' show
    high raw agreement by construction, even with near-zero real
    concordance on which candidates they actually flag as contraindicated.
    """
    po = (a == b).mean()
    pa1, pb1 = a.mean(), b.mean()
    pe = pa1 * pb1 + (1 - pa1) * (1 - pb1)
    return (po - pe) / (1 - pe) if pe < 1 else float("nan")


def plot_veto_agreement(dfs: dict[str, pd.DataFrame], output_path: str, out_dir: Path) -> None:
    """
    Pairwise agreement on the binary vetoed/recommended decision, evaluated
    over the full (drug, disease) candidate space common to each model pair
    -- not just top-n overlap, which conflates ranking differences with veto
    differences. Requires each input CSV to already carry a boolean
    `vetoed` column (i.e. produced via recommend_for_drug / the standard
    kge_recommendations_*.csv schema).

    Saves one confusion-matrix-style figure (counts per pair) plus a
    per-drug agreement-rate CSV per pair, alongside printed kappa values.
    """
    required = {"drug", "disease", "vetoed"}
    for name, df in dfs.items():
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"[{name}] CSV is missing required column(s) for veto-agreement: {missing}")

    pairs = list(combinations(dfs.keys(), 2))
    n_pairs = len(pairs)
    fig, axes = plt.subplots(1, n_pairs, figsize=(6 * n_pairs, 5.5), squeeze=False)
    axes = axes[0]

    for ax, (m1, m2) in zip(axes, pairs):
        left = dfs[m1][["drug", "disease", "vetoed"]].rename(columns={"vetoed": f"vetoed_{m1}"})
        right = dfs[m2][["drug", "disease", "vetoed"]].rename(columns={"vetoed": f"vetoed_{m2}"})
        merged = left.merge(right, on=["drug", "disease"], how="inner")

        if merged.empty:
            print(f"  [{m1} vs {m2}] no common (drug, disease) pairs -- skipping")
            continue

        merged["both_recommend"] = ~merged[f"vetoed_{m1}"] & ~merged[f"vetoed_{m2}"]
        merged["both_veto"] = merged[f"vetoed_{m1}"] & merged[f"vetoed_{m2}"]
        merged[f"{m1}_only"] = merged[f"vetoed_{m1}"] & ~merged[f"vetoed_{m2}"]
        merged[f"{m2}_only"] = ~merged[f"vetoed_{m1}"] & merged[f"vetoed_{m2}"]

        kappa = cohens_kappa(merged[f"vetoed_{m1}"], merged[f"vetoed_{m2}"])
        print(f"  [{m1} vs {m2}] n={len(merged)}, kappa={kappa:.3f}, "
              f"vetoed_{m1}={merged[f'vetoed_{m1}'].mean():.1%}, "
              f"vetoed_{m2}={merged[f'vetoed_{m2}'].mean():.1%}")

        counts = np.array([
            [merged["both_recommend"].sum(), merged[f"{m2}_only"].sum()],
            [merged[f"{m1}_only"].sum(), merged["both_veto"].sum()],
        ])
        ax.imshow(counts, cmap="Blues")
        ax.set_xticks([0, 1]); ax.set_xticklabels([f"{m2}: recommend", f"{m2}: veto"], fontsize=8)
        ax.set_yticks([0, 1]); ax.set_yticklabels([f"{m1}: recommend", f"{m1}: veto"], fontsize=8)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{counts[i, j]:,}", ha="center", va="center",
                        color="white" if counts[i, j] > counts.max() / 2 else "black")
        ax.set_title(f"{m1} vs {m2}\n($\\kappa$ = {kappa:.3f}, n={len(merged)})", fontsize=10)

        per_drug = merged.groupby("drug").agg(
            n_candidates=("disease", "count"),
            both_recommend=("both_recommend", "sum"),
            both_veto=("both_veto", "sum"),
            **{f"{m1}_only": (f"{m1}_only", "sum")},
            **{f"{m2}_only": (f"{m2}_only", "sum")},
        ).reset_index()
        per_drug["agreement_rate"] = (per_drug["both_recommend"] + per_drug["both_veto"]) / per_drug["n_candidates"]
        per_drug_path = out_dir / f"veto_agreement_{m1}_vs_{m2}_per_drug.csv"
        per_drug.sort_values("agreement_rate").to_csv(per_drug_path, index=False)
        print(f"  Saved -> {per_drug_path}")

    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved -> {output_path}")

def _load(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    if df.columns[0] not in ("disease", "drug"):
        df = pd.read_csv(
            csv_path, header=None,
            names=["disease", "drug", "indicated_score", "contraindicated_score",
                   "vetoed", "recommended"],
        )
    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Plot/summarize KGE recommendations")
    parser.add_argument("--csv", required=True, nargs="+",
                         help="One CSV for most modes; multiple CSVs (one per model) for --mode agreement")
    parser.add_argument("--model-names", nargs="+", default=None,
                         help="(agreement) model names matching --csv order, e.g. RotatE DistMult TransE. "
                              "If omitted, inferred from each CSV filename.")
    parser.add_argument("--drug", nargs="+", default=None,
                         help="One or more drug IDs, e.g. CHEBI:10023")
    parser.add_argument("--disease", nargs="+", default=None,
                         help="One or more disease IDs, e.g. DOID:3382")
    parser.add_argument("--mode", choices=["drug", "disease", "combined", "disease-batch",
                                            "summary", "agreement", "boxplot", "veto-agreement"],
                         default="drug")
    parser.add_argument("--min-drugs", type=int, default=2,
                         help="(disease-batch) minimum drugs linked to a disease to plot it")
    parser.add_argument("--max-plots", type=int, default=None,
                         help="(disease-batch) cap on number of plots generated")
    parser.add_argument("--n-diseases", type=int, default=10,
                         help="(summary) number of top diseases to include")
    parser.add_argument("--n-drugs-per-disease", type=int, default=5,
                         help="(summary) number of top drugs per disease to include")
    parser.add_argument("--top-n", type=int, default=None)
    parser.add_argument("--output-dir", default="/output/plots")

    args = parser.parse_args()

    df_paths = args.csv  # already a list, given nargs="+"
    model_names = args.model_names or [_infer_model_name(p) for p in df_paths]

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    
    if args.mode == "boxplot":
        df = pd.read_csv(args.csv[0])
        plot_mrr_ablation_boxplots(df, out_dir)

    elif args.mode == "agreement":
        if len(args.csv) < 2:
            parser.error("--mode agreement requires at least 2 --csv files")
        model_names = args.model_names or [_infer_model_name(p) for p in args.csv]
        if len(model_names) != len(args.csv):
            parser.error("--model-names must match --csv in count and order")
        dfs = {name: _load(path) for name, path in zip(model_names, args.csv)}
        for name, df in dfs.items():
            print(f"[{name}] Rows: {len(df)}, unique drugs: {df['drug'].nunique()}, "
                  f"unique diseases: {df['disease'].nunique()}")
        plot_agreement(dfs, str(out_dir / "cross_model_agreement.png"), top_n=args.top_n)
    elif args.mode == "veto-agreement":
        if len(args.csv) < 2:
            parser.error("--mode veto-agreement requires at least 2 --csv files")
        model_names = args.model_names or [_infer_model_name(p) for p in args.csv]
        if len(model_names) != len(args.csv):
            parser.error("--model-names must match --csv in count and order")
        dfs = {name: _load(path) for name, path in zip(model_names, args.csv)}
        for name, df in dfs.items():
            print(f"[{name}] Rows: {len(df)}, unique drugs: {df['drug'].nunique()}, "
                  f"unique diseases: {df['disease'].nunique()}")
        plot_veto_agreement(dfs, str(out_dir / "veto_agreement.png"), out_dir)

    else:
        for csv_path, model_name in zip(df_paths, model_names):
            df = _load(csv_path)
            print(f"[{model_name}] Rows: {len(df)}, unique drugs: {df['drug'].nunique()}, "
                f"unique diseases: {df['disease'].nunique()}")

            # derive run_suffix from the actual filename, so it carries model + dim + epochs
            # e.g. kge_recommendations_ComplEx_dim64_ep200.csv -> "ComplEx_dim64_ep200"
            run_suffix = (Path(csv_path).stem
                        .replace("dataset_kge_recommendations_", "")
                        .replace("kge_recommendations_", ""))

            if args.mode == "drug":
                for drug in (args.drug or []):
                    safe = drug.replace(":", "_")
                    plot_recommendations(df, drug, str(out_dir / f"recs_{safe}_{run_suffix}.png"), top_n=args.top_n)

            elif args.mode == "disease":
                for disease in (args.disease or []):
                    safe = disease.replace(":", "_")
                    plot_disease_subgraph(df, disease, str(out_dir / f"disease_{safe}_{run_suffix}.png"), top_n=args.top_n)

            elif args.mode == "combined":
                names = "_".join((args.drug or []) + (args.disease or [])).replace(":", "_")[:80]
                plot_combined_subgraph(df, args.drug, args.disease,
                                        str(out_dir / f"combined_{names}_{run_suffix}.png"), top_n=args.top_n)

            elif args.mode == "disease-batch":
                plot_disease_batch(df, out_dir, min_drugs=args.min_drugs,
                                    top_n=args.top_n, max_plots=args.max_plots, run_suffix=run_suffix)

            elif args.mode == "summary":
                table = summarize_top_recommendations(
                    df, n_diseases=args.n_diseases, n_drugs_per_disease=args.n_drugs_per_disease
                )
                out_path = out_dir / f"summary_table_{run_suffix}.csv"
                table.to_csv(out_path, index=False)
                print(f"Saved -> {out_path}")
                print(table.to_string(index=False))