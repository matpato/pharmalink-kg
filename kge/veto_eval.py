"""
Held-out evaluation of the rank-then-veto rule (BiB case study, experiment 4;
promised in the KDD rebuttals: waar W3, W5N1 W2, NxWg W1).

For each CV fold, the fold's Full-model checkpoint (trained jointly on
is_indicated + is_contraindicated + similarity edges) scores every candidate
(drug, disease) pair of the drugs that have held-out clinical pairs. The veto
rule is Algorithm 1 of the paper:

    tau = percentile(S, p)        vetoed(d, e) = [s_c(d, e) >= tau]

with two calibrations of tau:

  * "train"   : S = scores of the fold's TRAINING contraindication triples
                (the published rule).
  * "heldout" : S = scores of HELD-OUT contraindications, cross-fitted: the
                fold's held-out contraindications are split at random into two
                halves; tau is fitted on one half and every metric is computed
                on the other, then the halves swap. The calibration half is
                removed from the candidate set, so no pair is used both to set
                tau and to score it.

Both calibrations are evaluated on exactly the same candidates and positives
within a half, so the two are directly comparable.

Metrics per (fold, model, calibration, p, half):
  veto_rate          vetoed candidates / candidates
  sensitivity        held-out contraindications vetoed / held-out contraindications
  false_veto_rate    held-out indications vetoed / held-out indications
  enrichment         sensitivity / veto_rate  (1 = no better than random)
  hypergeom_p        one-sided exact p-value that a random veto of the same size
                     catches at least as many held-out contraindications
  harm10_before/after  held-out contraindications in the per-drug top-10 by
                     indication score, without / with the veto (vetoed pairs are
                     removed and the list is backfilled from below)
  ind10_before/after held-out indications in the top-10 (the utility cost)
  rand_*             the same after a random veto of exactly n_vetoed pairs,
                     averaged over n_random draws (matched-rate baseline)

Candidate set: for each query drug d, every disease e such that (d, e) is not a
training pair of either clinical relation (the filtered setting used for MRR).
Query drugs: heads of the fold's held-out clinical triples.
"""
from __future__ import annotations

import re
from typing import Callable, Iterable, Optional

import numpy as np
import pandas as pd
from scipy.stats import hypergeom

DEFAULT_PERCENTILES = (5, 10, 25, 50)
IND_REL = "is_indicated"
CONTRA_REL = "is_contraindicated"


# ----------------------------------------------------------------------------
# Scoring
# ----------------------------------------------------------------------------
def make_pykeen_scorer(model, relation_to_id: dict, batch_size: int = 65536) -> Callable:
    """Return score_fn(head_ids, relation_label, tail_ids) -> np.ndarray for a
    trained PyKEEN model. Uses model.score_hrt in eval mode (RGCN caches its
    enriched representations in eval mode, so batching is cheap)."""
    import torch

    @torch.no_grad()
    def score_fn(h_ids: np.ndarray, rel: str, t_ids: np.ndarray) -> np.ndarray:
        model.eval()
        r_id = relation_to_id[rel]
        out = np.empty(len(h_ids), dtype=np.float64)
        for s in range(0, len(h_ids), batch_size):
            h = torch.as_tensor(h_ids[s:s + batch_size], dtype=torch.long)
            t = torch.as_tensor(t_ids[s:s + batch_size], dtype=torch.long)
            r = torch.full_like(h, r_id)
            hrt = torch.stack([h, r, t], dim=1).to(model.device)
            out[s:s + batch_size] = model.score_hrt(hrt).view(-1).double().cpu().numpy()
        return out

    return score_fn


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------
def _as_labels(triples) -> np.ndarray:
    """Accept a PyKEEN TriplesFactory (.triples) or an (n, 3) array/list of labels."""
    arr = triples.triples if hasattr(triples, "triples") else triples
    arr = np.asarray(arr, dtype=object)
    return arr.reshape(-1, 3) if arr.size else np.empty((0, 3), dtype=object)


def _pairs(labels: np.ndarray, rel: str) -> set:
    m = labels[:, 1] == rel
    return set(zip(labels[m, 0], labels[m, 2]))


class _TopK:
    """Per-drug top-k membership under arbitrary removals, in O(n) per call.
    The candidates are sorted once by (drug, -indication score)."""

    def __init__(self, drug: np.ndarray, s_ind: np.ndarray, k: int):
        self.k = k
        self.order = np.lexsort((-s_ind, drug))             # stable: ties keep input order
        sd = drug[self.order]
        starts = np.r_[True, sd[1:] != sd[:-1]]
        self.group = np.cumsum(starts) - 1                    # group id per sorted position

    def mask(self, keep: np.ndarray) -> np.ndarray:
        """Boolean (in candidate order): candidate is kept AND in its drug's top-k
        among kept candidates."""
        ks = keep[self.order].astype(np.int64)
        cs = np.cumsum(ks)
        before_group = np.zeros(self.group.max() + 1, dtype=np.int64)
        # cumulative count at the position before each group's first element
        first = np.r_[0, np.flatnonzero(np.diff(self.group)) + 1]
        before_group[self.group[first]] = cs[first] - ks[first]
        rank = cs - before_group[self.group] - 1              # 0-based rank among kept
        in_top = (ks == 1) & (rank < self.k)
        out = np.zeros_like(in_top)
        out[self.order] = in_top
        return out


# ----------------------------------------------------------------------------
# Main entry point (call once per fold, per model, on the Full-model checkpoint)
# ----------------------------------------------------------------------------
def evaluate_veto_fold(
    train_triples,
    test_triples,
    score_fn: Callable,
    entity_to_id: dict,
    *,
    ind_rel: str = IND_REL,
    contra_rel: str = CONTRA_REL,
    percentiles: Iterable[float] = DEFAULT_PERCENTILES,
    top_k: int = 10,
    n_random: int = 100,
    seed: int = 0,
    meta: Optional[dict] = None,
) -> list[dict]:
    """Return one row (dict) per calibration x percentile x half.

    train_triples / test_triples: the fold's training and held-out triples as
    labels (TriplesFactory or (n, 3) array). Returns [] when the graph has no
    contraindication relation (Hetionet, PharmacotherapyDB)."""
    meta = dict(meta or {})
    rng = np.random.default_rng(seed)
    train = _as_labels(train_triples)
    test = _as_labels(test_triples)
    if not (train[:, 1] == contra_rel).any():
        return []

    tr_ind, tr_con = _pairs(train, ind_rel), _pairs(train, contra_rel)
    te_ind, te_con = _pairs(test, ind_rel), _pairs(test, contra_rel)
    known = lambda p: p[0] in entity_to_id and p[1] in entity_to_id
    n_unknown = sum(not known(p) for p in te_ind | te_con)
    te_ind = {p for p in te_ind if known(p)}
    te_con = {p for p in te_con if known(p)}

    diseases = sorted({t for _, t in tr_ind | tr_con | te_ind | te_con if t in entity_to_id})
    drugs = sorted({h for h, _ in te_ind | te_con})
    train_known = tr_ind | tr_con

    # Candidate pairs ----------------------------------------------------------
    cand_d, cand_e = [], []
    for d in drugs:
        for e in diseases:
            if (d, e) not in train_known:
                cand_d.append(d)
                cand_e.append(e)
    n = len(cand_d)
    h_ids = np.fromiter((entity_to_id[x] for x in cand_d), dtype=np.int64, count=n)
    t_ids = np.fromiter((entity_to_id[x] for x in cand_e), dtype=np.int64, count=n)
    drug_idx = np.searchsorted(np.array(drugs, dtype=object), np.array(cand_d, dtype=object))

    s_ind = score_fn(h_ids, ind_rel, t_ids)
    s_con = score_fn(h_ids, contra_rel, t_ids)
    pair_index = {p: i for i, p in enumerate(zip(cand_d, cand_e))}
    is_con = np.zeros(n, bool)
    is_ind = np.zeros(n, bool)
    con_idx = np.array(sorted(pair_index[p] for p in te_con if p in pair_index), dtype=np.int64)
    is_con[con_idx] = True
    is_ind[[pair_index[p] for p in te_ind if p in pair_index]] = True

    # Training contraindication scores (published calibration)
    tc = train[train[:, 1] == contra_rel]
    tc = tc[[known((h, t)) for h, _, t in tc]]
    s_train_con = score_fn(
        np.array([entity_to_id[h] for h in tc[:, 0]], dtype=np.int64), contra_rel,
        np.array([entity_to_id[t] for t in tc[:, 2]], dtype=np.int64))

    topk = _TopK(drug_idx, s_ind, top_k)

    # Cross-fitting halves of the held-out contraindications -------------------
    half_of = rng.permutation(len(con_idx)) % 2
    rows = []
    for half in (0, 1):
        calib = con_idx[half_of != half]                  # fits tau_heldout
        evals = con_idx[half_of == half]                  # scored
        base = np.ones(n, bool)
        base[calib] = False                               # calibration pairs are not candidates
        pos_con = np.zeros(n, bool)
        pos_con[evals] = True
        pos_ind = is_ind & base
        n_cand, K_con, K_ind = int(base.sum()), int(pos_con.sum()), int(pos_ind.sum())

        top_before = topk.mask(base)
        harm_before = int((top_before & pos_con).sum())
        ind_before = int((top_before & pos_ind).sum())
        drugs_harm_before = len(np.unique(drug_idx[top_before & pos_con]))

        for calibration, S in (("train", s_train_con), ("heldout", s_con[calib])):
            for p in percentiles:
                if len(S) == 0:
                    continue
                tau = float(np.percentile(S, p))
                vetoed = (s_con >= tau) & base
                nv = int(vetoed.sum())
                x_con = int((vetoed & pos_con).sum())
                x_ind = int((vetoed & pos_ind).sum())
                top_after = topk.mask(base & ~vetoed)

                # Matched-rate random veto (exactly nv pairs among candidates)
                base_idx = np.flatnonzero(base)
                r_sens, r_fv, r_harm, r_ind = [], [], [], []
                for _ in range(n_random if nv > 0 else 0):
                    rv = np.zeros(n, bool)
                    rv[rng.choice(base_idx, size=nv, replace=False)] = True
                    rt = topk.mask(base & ~rv)
                    r_sens.append((rv & pos_con).sum() / K_con if K_con else np.nan)
                    r_fv.append((rv & pos_ind).sum() / K_ind if K_ind else np.nan)
                    r_harm.append((rt & pos_con).sum())
                    r_ind.append((rt & pos_ind).sum())
                rmean = lambda v, default: float(np.mean(v)) if v else default

                veto_rate = nv / n_cand if n_cand else np.nan
                sens = x_con / K_con if K_con else np.nan
                rows.append({
                    **meta,
                    "calibration": calibration, "percentile": p, "half": half, "tau": tau,
                    "n_query_drugs": len(drugs), "n_candidates": n_cand,
                    "n_heldout_contra": K_con, "n_heldout_ind": K_ind,
                    "n_calibration_pairs": len(S), "n_unknown_test_pairs": n_unknown,
                    "n_vetoed": nv, "veto_rate": veto_rate,
                    "contra_vetoed": x_con, "sensitivity": sens,
                    "ind_vetoed": x_ind, "false_veto_rate": x_ind / K_ind if K_ind else np.nan,
                    "enrichment": sens / veto_rate if veto_rate else np.nan,
                    "hypergeom_p": float(hypergeom.sf(x_con - 1, n_cand, K_con, nv)) if nv else 1.0,
                    f"harm{top_k}_before": harm_before,
                    f"harm{top_k}_after": int((top_after & pos_con).sum()),
                    f"drugs_with_harm{top_k}_before": drugs_harm_before,
                    f"drugs_with_harm{top_k}_after": len(np.unique(drug_idx[top_after & pos_con])),
                    f"ind{top_k}_before": ind_before,
                    f"ind{top_k}_after": int((top_after & pos_ind).sum()),
                    "rand_sensitivity": rmean(r_sens, 0.0),
                    "rand_false_veto_rate": rmean(r_fv, 0.0),
                    f"rand_harm{top_k}_after": rmean(r_harm, harm_before),
                    f"rand_ind{top_k}_after": rmean(r_ind, ind_before),
                })
    return rows


def append_rows(rows: list[dict], csv_path) -> None:
    """Append rows to an incremental CSV (header written once)."""
    if not rows:
        return
    import os
    df = pd.DataFrame(rows)
    df.to_csv(csv_path, mode="a", index=False, header=not os.path.exists(csv_path))


# ----------------------------------------------------------------------------
# Summary across folds (and seeds): python veto_eval.py summarise <csv> [...]
# ----------------------------------------------------------------------------
def summarise(paths: list[str], top_k: int = 10) -> pd.DataFrame:
    frames = []
    for p in paths:
        d = pd.read_csv(p)
        if "dataset" not in d.columns:          # infer from .../<dataset>[_seedN]/veto_eval_*.csv
            import os
            d["dataset"] = re.sub(r"_seed\d+$", "", os.path.basename(os.path.dirname(os.path.abspath(p))))
        frames.append(d)
    df = pd.concat(frames, ignore_index=True)
    # A restarted run appends the same fold again: keep the last copy of each row.
    ident = [c for c in ("dataset", "model", "seed", "fold", "calibration", "percentile", "half")
             if c in df.columns]
    n0 = len(df)
    df = df.drop_duplicates(subset=ident, keep="last")
    if len(df) < n0:
        print(f"note: dropped {n0 - len(df)} duplicate rows (re-run folds)")
    keys = [c for c in ("dataset", "model", "calibration", "percentile") if c in df.columns]
    # Pool the two halves within a fold (counts are additive), then average over folds/seeds.
    unit = [c for c in ("seed", "fold") if c in df.columns]
    cnt = [f"n_vetoed", "n_candidates", "contra_vetoed", "n_heldout_contra", "ind_vetoed",
           "n_heldout_ind", f"harm{top_k}_before", f"harm{top_k}_after",
           f"ind{top_k}_before", f"ind{top_k}_after",
           f"rand_harm{top_k}_after", f"rand_ind{top_k}_after"]
    pooled = df.groupby(keys + unit, as_index=False).agg(
        {**{c: "sum" for c in cnt},
         "rand_sensitivity": "mean", "rand_false_veto_rate": "mean", "tau": "mean"})
    pooled["veto_rate"] = pooled.n_vetoed / pooled.n_candidates
    pooled["sensitivity"] = pooled.contra_vetoed / pooled.n_heldout_contra
    pooled["false_veto_rate"] = pooled.ind_vetoed / pooled.n_heldout_ind
    pooled["enrichment"] = pooled.sensitivity / pooled.veto_rate
    # > 1 means the veto removes held-out INDICATIONS more often than a random veto would
    pooled["false_veto_enrichment"] = pooled.false_veto_rate / pooled.veto_rate
    metrics = ["veto_rate", "sensitivity", "rand_sensitivity", "enrichment", "false_veto_rate",
               "rand_false_veto_rate", "false_veto_enrichment", f"harm{top_k}_before", f"harm{top_k}_after",
               f"rand_harm{top_k}_after", f"ind{top_k}_before", f"ind{top_k}_after"]
    out = pooled.groupby(keys)[metrics].agg(["mean", "std"])
    out.columns = [f"{m}_{s}" for m, s in out.columns]
    out["n_units"] = pooled.groupby(keys).size()
    return out.reset_index()


if __name__ == "__main__":
    import sys
    if len(sys.argv) >= 3 and sys.argv[1] == "summarise":
        pd.set_option("display.width", 250)
        pd.set_option("display.max_columns", 40)
        res = summarise(sys.argv[2:])
        print(res.round(4).to_string(index=False))
        out = "veto_eval_summary.csv"
        res.to_csv(out, index=False)
        print(f"\nwritten {out}")
    else:
        print("usage: python veto_eval.py summarise <veto_eval_*.csv> [...]")