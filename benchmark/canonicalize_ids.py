"""
canonicalize_ids.py -- rewrite ontology IDs to the colon (CURIE) form.

    DOID_3312     -> DOID:3312
    MONDO_0005015 -> MONDO:0005015
    HP_0001681    -> HP:0001681

Only cells that are exactly an ID of these prefixes are changed. Labels,
scores, header names and drug IDs are never touched. Orphanet_ IDs are left
as they are on purpose: disease_similarity.py (normalise_ordo) and the
ROOT_TERMS sets expect the Orphanet_ form, so changing them would silently
drop every Orphanet disease from the similarity computation.

Never writes in place: converted copies go to --output-dir, keeping the
input file names. A file with nothing to convert is copied unchanged.

Usage:
    python3 canonicalize_ids.py --output-dir OUT FILE1.csv [FILE2.csv ...]
    python3 canonicalize_ids.py --output-dir OUT --root /data /data/dataset /data/benchmark

Arguments may be files or directories (all *.csv below them, recursively).
With --root, each output keeps its path relative to the root, so files with
the same name in different folders do not overwrite each other.

PHARMALINK=$(pwd)
sudo mkdir -p standalone/output/canonical
sudo chmod 777 standalone/output/canonical

sudo docker run --rm --entrypoint python3 \
    -v $PHARMALINK/standalone/input:/data:ro \
    -v $PHARMALINK/standalone/output/canonical:/out \
    -v $PHARMALINK/benchmark:/opt/airflow/dags/benchmark:ro \
    pharmalink-kg:latest /opt/airflow/dags/benchmark/canonicalize_ids.py \
    --output-dir /out --root /data \
    /data/dataset /data/benchmark
"""
from __future__ import annotations

import argparse
import csv
import re
import shutil
from collections import Counter
from pathlib import Path

ID_US = re.compile(r"^(DOID|MONDO|HP|CHEBI)_(\d+)$")   # CHEBI added 9 Dec 2026 (same form as PharmaLinkDB)


def convert_file(src: Path, dst: Path) -> Counter:
    counts = Counter()
    with open(src, newline="") as f:
        rows = list(csv.reader(f))
    out = []
    for row in rows:
        new = []
        for cell in row:
            m = ID_US.match(cell.strip())
            if m:
                counts[m.group(1)] += 1
                new.append(f"{m.group(1)}:{m.group(2)}")
            else:
                new.append(cell)
        out.append(new)
    if counts:
        with open(dst, "w", newline="") as f:
            csv.writer(f).writerows(out)
    else:
        shutil.copy2(src, dst)
    return counts


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--output-dir", required=True, type=Path)
    ap.add_argument("--root", type=Path, default=None,
                    help="keep output paths relative to this directory")
    ap.add_argument("paths", nargs="+", type=Path, help="CSV files or directories")
    args = ap.parse_args()

    files = []
    for p in args.paths:
        files.extend(sorted(p.rglob("*.csv")) if p.is_dir() else [p])
    names = [f.name for f in files]
    if args.root is None and len(names) != len(set(names)):
        raise SystemExit("Several files share a name; pass --root to keep folder structure")

    for src in files:
        rel = src.relative_to(args.root) if args.root else Path(src.name)
        dst = args.output_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.resolve() == src.resolve():
            raise SystemExit(f"Refusing to overwrite {src}; choose another --output-dir")
        counts = convert_file(src, dst)
        detail = ", ".join(f"{k}_ -> {k}: {v}" for k, v in sorted(counts.items())) or "nothing to convert"
        print(f"{rel}: {detail}")


if __name__ == "__main__":
    main()


"""
dataset/contraindicated.csv: DOID_ -> DOID: 1373
dataset/disease_similar.csv: DOID_ -> DOID: 1952
dataset/drug_similar.csv: nothing to convert
dataset/drugbank_vocabulary.csv: nothing to convert
dataset/indicated.csv: DOID_ -> DOID: 2582
dataset/v5.0/contraindicated_labeled.csv: DOID_ -> DOID: 1373
dataset/v5.0/indicated_labeled.csv: DOID_ -> DOID: 2582
dataset/v5.0/tau0.70/kg_full.csv: DOID_ -> DOID: 5675
dataset/v5.0/tau0.70/triples_contraindicated_labeled.csv: DOID_ -> DOID: 1313
dataset/v5.0/tau0.70/triples_indicated_labeled.csv: DOID_ -> DOID: 2410
dataset/v5.0/tau0.85/disease_similar.csv: DOID_ -> DOID: 216
dataset/v5.0/tau0.85/drug_similar.csv: nothing to convert
dataset/v5.0/tau0.85/kg_full.csv: DOID_ -> DOID: 4155
dataset/v5.0/tau0.85/triples_contraindicated_labeled.csv: DOID_ -> DOID: 1313
dataset/v5.0/tau0.85/triples_indicated_labeled.csv: DOID_ -> DOID: 2410
benchmark/hetionet/hetionet_compound_sim.csv: nothing to convert
benchmark/hetionet/hetionet_contraindicated.csv: DOID_ -> DOID: 390
benchmark/hetionet/hetionet_disease_sim.csv: DOID_ -> DOID: 2172
benchmark/hetionet/hetionet_indicated.csv: nothing to convert
benchmark/medic/Contraindications List.csv: nothing to convert
benchmark/medic/Diseases List.csv: nothing to convert
benchmark/medic/Indications List.csv: nothing to convert
benchmark/medic/MeDIC Drug List.csv: nothing to convert
benchmark/medic/kg_full.csv: DOID_ -> DOID: 6323, HP_ -> HP: 2384, MONDO_ -> MONDO: 18614
benchmark/medic/medic_compound_sim.csv: nothing to convert
benchmark/medic/medic_contraindicated.csv: DOID_ -> DOID: 959, HP_ -> HP: 340, MONDO_ -> MONDO: 1401
benchmark/medic/medic_contraindicated_labeled.csv: DOID_ -> DOID: 959, HP_ -> HP: 340, MONDO_ -> MONDO: 1401
benchmark/medic/medic_disease_sim.csv: DOID_ -> DOID: 1146, HP_ -> HP: 222, MONDO_ -> MONDO: 5086
benchmark/medic/medic_indicated.csv: DOID_ -> DOID: 3067, HP_ -> HP: 630, MONDO_ -> MONDO: 2820
benchmark/medic/medic_indicated_labeled.csv: DOID_ -> DOID: 3067, HP_ -> HP: 630, MONDO_ -> MONDO: 2820
benchmark/medic/triples_contraindicated_labeled.csv: DOID_ -> DOID: 959, HP_ -> HP: 680, MONDO_ -> MONDO: 2802
benchmark/medic/triples_indicated_labeled.csv: DOID_ -> DOID: 3072, HP_ -> HP: 1260, MONDO_ -> MONDO: 5640
benchmark/pharmacotherapydb/pharmacotherapydb_compound_sim.csv: nothing to convert
benchmark/pharmacotherapydb/pharmacotherapydb_disease_sim.csv: nothing to convert
benchmark/pharmacotherapydb/pharmacotherapydb_dm.csv: nothing to convert
benchmark/pharmacotherapydb/pharmacotherapydb_not.csv: nothing to convert
benchmark/pharmacotherapydb/pharmacotherapydb_sym.csv: nothing to convert
"""

"""
1. Back up the original inputs

sudo tar czf standalone/input_original_20261009.tar.gz -C standalone input/dataset input/benchmark
sudo tar tzf standalone/input_original_20261009.tar.gz | head     # check the archive lists your files
"""

"""
2. Check that the conversion matches the Hetionet source

C=standalone/output/canonical/benchmark/hetionet
R=standalone/output/hetionet_check
sudo cmp $C/hetionet_indicated.csv       $R/hetionet_CtD.csv          && echo "CtD identical"
sudo cmp $C/hetionet_contraindicated.csv $R/hetionet_CpD.csv          && echo "CpD identical"
sudo cmp $C/hetionet_compound_sim.csv    $R/hetionet_compound_sim.csv && echo "CrC identical"
sudo cmp $C/hetionet_disease_sim.csv     $R/hetionet_disease_sim.csv  && echo "DrD identical"
"""

"""
3. Copy the converted files into input

sudo cp -a standalone/output/canonical/. standalone/input/
"""

"""
4. Confirm and clean up -- TEH OUTPUT ARE IN diagnose_benchmark_graphs.py

sudo docker run --rm --entrypoint python3 \
    -v $(pwd)/standalone/input:/data:ro \
    -v $(pwd)/benchmark:/opt/airflow/dags/benchmark:ro \
    pharmalink-kg:latest -u /opt/airflow/dags/benchmark/diagnose_benchmark_graphs.py

sudo rm -rf standalone/output/canonical      # only after the check looks right
"""
