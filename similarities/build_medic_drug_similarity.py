"""
build_medic_drug_similarity.py  (version 2.0, 2026-12-09)
=========================================================
Drug-drug structural similarity for the MeDIC benchmark, computed offline from the SMILES in
MeDIC's own drug list. Uses exactly the same structure rule and fingerprints as
drugs_similarity.py 1.2 (PharmaLinkDB), imported from it so the two cannot drift apart:

  * parent molecule = largest carbon-containing fragment (counter-ions dropped);
  * no structural similarity for molecules with no carbon or fewer than MIN_HEAVY_ATOMS heavy
    atoms (their fingerprints are empty or nearly so: any two score Tanimoto 1.0);
  * pair kept if Tanimoto over RDKit fingerprints >= threshold (0.7); Dice over Morgan (r=2)
    count fingerprints reported, not used.

Changes from 1.0 (July 2026, 01_similarities/):
  * 1.0 used Tanimoto over Morgan bit vectors (not the PharmaLinkDB convention) and no
    fragment / size rule;
  * 1.0 matched a drug-list row to the clinical files only through its curie, the curie with
    "_" and its DrugBank ID; 2.0 also uses every alternate ID (e.g. CHEBI:...), in both the
    "PREFIX:" and "PREFIX_" forms, with a priority order and an ambiguity check;
  * combination products are excluded: the largest-fragment rule would otherwise make a
    combination identical to its largest ingredient. MeDIC merges several products into one row
    ("D-NORGESTREL; ETHINYLOESTRADIOL; ...", combination_therapy "True; False"), so a row counts
    as a combination if ANY combination_therapy value is TRUE or ANY ingredient list has >= 2
    ingredients (e.g. indacaterol + glycopyrronium, flagged "False; True");
  * a scores file and a meta file are written next to the KGE file;
  * --exclude-structure ID=REASON (repeatable): drugs whose SMILES in the MeDIC list is wrong get
    no structural similarity; ID and reason are recorded in the meta file (the MeDIC list itself
    is not changed). Used for v3: DB00103 agalsidase beta (an enzyme) carries the SMILES of
    eliglustat tartrate.

Only drugs that appear (first column) in the clinical files are compared. IDs are written
exactly as they appear there.

Outputs in --output-dir:
  medic_compound_sim.csv          KGE input, unchanged format: drugA,drugB; no header; both
                                  directions (one row per direction)
  medic_compound_sim_scores.csv   header; one row per unordered pair: drugA,drugB,tanimoto,morgan_dice
  medic_compound_sim.meta.json    counts, rule, excluded and unmatched drugs, input checksums

Usage:
    python3 build_medic_drug_similarity.py \
        --medic-drug-csv "MeDIC Drug List.csv" \
        --indicated-csv medic_indicated.csv --contraindicated-csv medic_contraindicated.csv \
        --output-dir /path/to/output --threshold 0.7
"""
import argparse
import ast
import csv
import hashlib
import itertools
import json
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdMolDescriptors

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from drugs_similarity import MIN_HEAVY_ATOMS, _parent_mol  # noqa: E402  (shared rule, v1.2)

RDLogger.DisableLog("rdApp.*")
VERSION = "2.0"


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_drug_ids_in_use(*paths):
    """Distinct first-column IDs of the clinical files; a header line (no digit in the first
    two cells) is skipped."""
    ids = set()
    for path in paths:
        with open(path, newline="", encoding="utf-8") as f:
            for i, row in enumerate(csv.reader(f)):
                if not row:
                    continue
                if i == 0 and not any(c.isdigit() for c in "".join(row[:2])):
                    continue
                ids.add(row[0].strip())
    return ids


def _forms(x):
    """An ID in the forms it may take in the clinical files."""
    x = x.strip()
    out = {x}
    if ":" in x:
        p, local = x.split(":", 1)
        out |= {f"{p}_{local}", f"{p.upper()}:{local}", f"{p.upper()}_{local}"}
        if p.upper() == "DRUGBANK":
            out.add(local)                      # DB01190
    elif "_" in x:
        p, local = x.split("_", 1)
        out |= {f"{p}:{local}", f"{p.upper()}:{local}"}
    return out


def _is_combination(row):
    """Any combination_therapy value TRUE, or any ingredient list with >= 2 ingredients."""
    flags = [v.strip().upper() for v in row.get("combination_therapy", "").split(";")]
    if "TRUE" in flags:
        return True
    for lst in re.findall(r"\[[^\[\]]*\]", row.get("ingredients_list", "")):
        if len(re.findall(r"'[^']*'|\"[^\"]*\"", lst)) >= 2:
            return True
    return False


def build_id_to_smiles(medic_drug_csv, in_use):
    """{clinical ID: (smiles, drug_name)} with priority curie (0) > DrugBank ID (1) > other
    alternate IDs (2). An ID reached at its best priority by rows with different SMILES is
    ambiguous and gets no structure."""
    df = pd.read_csv(medic_drug_csv, dtype=str, keep_default_na=False)
    best = {}                     # id -> (rank, smiles, name, row_curie)
    ambiguous = {}
    for _, row in df.iterrows():
        curie = row.get("curie", "").strip()
        smiles = row.get("smiles", "").strip()
        name = row.get("drug_name", "").strip()
        if not curie:
            continue
        try:
            alt = ast.literal_eval(row.get("alternate_ids", "").strip() or "[]")
            alt = [a for a in alt if isinstance(a, str)] if isinstance(alt, list) else []
        except (ValueError, SyntaxError):
            alt = []
        ranked = [(0, f) for f in _forms(curie)]
        for a in alt:
            r = 1 if a.upper().startswith("DRUGBANK:") else 2
            ranked += [(r, f) for f in _forms(a)]
        is_combo = _is_combination(row)
        for rank, cand in ranked:
            if cand not in in_use or not smiles:
                continue
            prev = best.get(cand)
            if prev is None or rank < prev[0]:
                best[cand] = (rank, smiles, name, curie, is_combo)
                ambiguous.pop(cand, None)
            elif rank == prev[0] and smiles != prev[1] and curie != prev[3]:
                ambiguous.setdefault(cand, {prev[3]}).add(curie)
    for cand in ambiguous:
        best.pop(cand, None)
    combination = {k for k, v in best.items() if v[4]}     # the row actually used for the ID
    return ({k: (v[1], v[2]) for k, v in best.items()},
            {k: sorted(v) for k, v in ambiguous.items()}, combination)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--medic-drug-csv", required=True)
    ap.add_argument("--indicated-csv", required=True)
    ap.add_argument("--contraindicated-csv", required=True)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--threshold", type=float, default=0.7, help="RDKit-fingerprint Tanimoto threshold (0.7)")
    ap.add_argument("--exclude-structure", action="append", default=[], metavar="ID=REASON",
                    help="no structural similarity for this drug ID (wrong SMILES in the source); repeatable")
    args = ap.parse_args()

    manual = {}
    for item in args.exclude_structure:
        k, _, why = item.partition("=")
        manual[k.strip()] = why.strip() or "excluded by option"
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    in_use = load_drug_ids_in_use(args.indicated_csv, args.contraindicated_csv)
    id_to_smiles, ambiguous, combination = build_id_to_smiles(args.medic_drug_csv, in_use)
    unmatched = sorted(in_use - set(id_to_smiles) - set(ambiguous))
    print(f"{len(in_use)} drug IDs in the clinical files; SMILES for {len(id_to_smiles)}; "
          f"no SMILES/no row {len(unmatched)}; ambiguous {len(ambiguous)}; combinations {len(combination)}")

    fps, excluded = {}, {}
    for d, (smi, _) in sorted(id_to_smiles.items()):
        if d in manual:
            excluded.setdefault("manual_exclusion", []).append(d)
            continue
        if d in combination:
            excluded.setdefault("combination_therapy", []).append(d)
            continue
        m, why = _parent_mol(smi)
        if m is None:
            excluded.setdefault(why, []).append(d)
            continue
        try:
            fps[d] = (Chem.RDKFingerprint(m), rdMolDescriptors.GetMorganFingerprint(m, 2))
        except Exception:
            excluded.setdefault("fingerprint_error", []).append(d)
    print(f"Structural similarity for {len(fps)} drugs; excluded "
          f"{ {k: len(v) for k, v in excluded.items()} }")

    pairs = []
    for a, b in itertools.combinations(sorted(fps), 2):
        t = round(DataStructs.TanimotoSimilarity(fps[a][0], fps[b][0]), 7)
        if t >= args.threshold:
            pairs.append((a, b, t, round(DataStructs.DiceSimilarity(fps[a][1], fps[b][1]), 7)))

    with open(out / "medic_compound_sim.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        for a, b, _, _ in pairs:
            w.writerow((a, b)); w.writerow((b, a))
    with open(out / "medic_compound_sim_scores.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(("drugA", "drugB", "tanimoto", "morgan_dice"))
        w.writerows(pairs)

    with_edge = {x for p in pairs for x in p[:2]}
    meta = {
        "script": "build_medic_drug_similarity.py", "version": VERSION,
        "date": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "threshold": args.threshold, "similarity": "Tanimoto over RDKit fingerprints (Chem.RDKFingerprint)",
        "reported": "Dice over Morgan count fingerprints, radius 2 (not used for the threshold)",
        "structure_rule": {"parent": "largest carbon-containing fragment",
                           "min_heavy_atoms": MIN_HEAVY_ATOMS, "requires_carbon": True,
                           "combination": "excluded (any combination_therapy value TRUE or any ingredient list with >= 2 ingredients)",
                           "shared_with": "drugs_similarity.py 1.2 (_parent_mol)"},
        "drugs_in_clinical_files": len(in_use), "drugs_with_smiles": len(id_to_smiles),
        "drugs_compared": len(fps), "drugs_with_edge": len(with_edge),
        "pairs": len(pairs), "rows_kge_file": 2 * len(pairs),
        "pairs_tanimoto_1": sum(p[2] >= 0.9999999 for p in pairs),
        "manual_exclusions": manual,
        "drugs_excluded_structure": excluded,
        "drugs_without_smiles": unmatched, "ambiguous_ids": ambiguous,
        "inputs_sha256": {Path(p).name: _sha256(p) for p in
                          (args.medic_drug_csv, args.indicated_csv, args.contraindicated_csv)},
        "rdkit": Chem.rdBase.rdkitVersion,
    }
    with open(out / "medic_compound_sim.meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"{len(pairs)} similar pairs (Tanimoto >= {args.threshold}), {2 * len(pairs)} rows; "
          f"{len(with_edge)} drugs with an edge; {meta['pairs_tanimoto_1']} pairs at 1.0")
    print(f"Wrote {out / 'medic_compound_sim.csv'} (+ _scores.csv, .meta.json)")


if __name__ == "__main__":
    main()