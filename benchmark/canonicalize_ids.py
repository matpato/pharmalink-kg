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

ID_US = re.compile(r"^(DOID|MONDO|HP)_(\d+)$")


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

