"""
build_hetionet_csv.py
=====================
Builds the Hetionet v1.0 benchmark files used by kg_recommender.py.

    hetionet_indicated.csv     CtD  Compound treats Disease          755 rows   -> is_indicated
    hetionet_symptomatic.csv   CpD  Compound palliates Disease       390 rows   -> is_symptomatic
    hetionet_compound_sim.csv  CrC  Compound resembles Compound    2 x 6,486 rows (both directions)
    hetionet_disease_sim.csv   DrD  Disease resembles Disease      2 x   543 rows (both directions)
    hetionet_manifest.json     provenance: source SHA-256, metaedge, row count and SHA-256 per file
    hetionet_id_to_name.json   identifier -> human-readable name (for reporting only)

Each CSV has two columns and no header: head, tail, as bare Hetionet
identifiers (DrugBank IDs such as DB00997; Disease Ontology IDs such as
DOID:363).

Relation semantics
------------------
Hetionet v1.0 has no contraindication metaedge. Its two compound-disease
relations are both therapeutic: CtD (treats) and CpD (palliates). This script
therefore produces no contraindication file. The Hetionet benchmark is used
for indication (CtD) and palliative (CpD) ranking only, and rank-then-veto is
not applied to it. CpD maps to is_symptomatic because Hetionet derived CtD and
CpD from PharmacotherapyDB's disease-modifying and symptomatic labels.

Earlier versions of this script wrote CpD to hetionet_contraindicated.csv as a
structural proxy for a second clinical relation. That file name described a
semantics the content does not have; it is now hetionet_symptomatic.csv.

Reproducibility
---------------
Inputs are pinned to the v1.0.0 release tag and the edge file is checked
against a known SHA-256. Rows are written in source order with the same CSV
writer as before, so rebuilding reproduces the files byte for byte.

Usage
-----
    python build_hetionet_csv.py --output-dir data/
    python build_hetionet_csv.py --output-dir data_new/ --verify-against data/
    python build_hetionet_csv.py --output-dir data_new/ --verify-against data/ \
        --pdb-sym data/pharmacotherapydb_sym.csv

Requires only the Python standard library.

sudo find standalone/input -name "hetionet_*.csv" | sort

PHARMALINK=$(pwd)
sudo docker run --rm --entrypoint python3 \
    -v $PHARMALINK/standalone/input:/data:ro \
    -v $PHARMALINK/standalone/output/hetionet_check:/check \
    -v $PHARMALINK/benchmark:/opt/airflow/dags/benchmark:ro \
    pharmalink-kg:latest /opt/airflow/dags/benchmark/build_hetionet_csv.py \
    --output-dir /check \
    --verify-against /data/benchmark/hetionet \
    --pdb-sym /data/benchmark/pharmacotherapydb/pharmacotherapydb_sym.csv
"""

from __future__ import annotations   # allows the type hints on Python 3.7+

import argparse
import csv
import gzip
import hashlib
import json
import urllib.request
from pathlib import Path

RELEASE = "v1.0.0"
BASE_URL = f"https://github.com/hetio/hetionet/raw/{RELEASE}/hetnet/tsv"
EDGES_FILE = "hetionet-v1.0-edges.sif.gz"
NODES_FILE = "hetionet-v1.0-nodes.tsv"
EDGES_SHA256 = "611f0411ac666be4e0270e54bbca67407e14720bfc3099311f0f5eec25c5a947"

# output file -> (metaedge, write both directions?, file name in earlier versions)
OUTPUTS = {
    "hetionet_indicated.csv":    ("CtD", False, "hetionet_indicated.csv"),
    "hetionet_symptomatic.csv":  ("CpD", False, "hetionet_contraindicated.csv"),
    "hetionet_compound_sim.csv": ("CrC", True,  "hetionet_compound_sim.csv"),
    "hetionet_disease_sim.csv":  ("DrD", True,  "hetionet_disease_sim.csv"),
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fetch(name: str, out_dir: Path) -> Path:
    """Download a release file once and cache it next to the outputs."""
    path = out_dir / name
    if not path.exists():
        print(f"Downloading {name} ({RELEASE}) ...")
        with urllib.request.urlopen(f"{BASE_URL}/{name}") as r:
            path.write_bytes(r.read())
    return path


def strip(node_id: str) -> str:
    return node_id.split("::", 1)[1]           # "Compound::DB00997" -> "DB00997"


def read_pairs(path: Path) -> set[tuple[str, str]]:
    with open(path, newline="") as f:
        return {(row[0].strip(), row[1].strip()) for row in csv.reader(f) if len(row) >= 2}


def build(out_dir: Path) -> None:
    edges_path = fetch(EDGES_FILE, out_dir)
    got = sha256(edges_path)
    if got != EDGES_SHA256:
        raise ValueError(f"{EDGES_FILE}: SHA-256 {got} does not match the "
                         f"{RELEASE} release ({EDGES_SHA256})")

    pairs: dict[str, list[tuple[str, str]]] = {name: [] for name in OUTPUTS}
    by_metaedge = {meta: name for name, (meta, _, _) in OUTPUTS.items()}
    with gzip.open(edges_path, "rt") as fh:
        reader = csv.reader(fh, delimiter="\t")
        next(reader)                            # header: source, metaedge, target
        for source, metaedge, target in reader:
            name = by_metaedge.get(metaedge)
            if name is None:
                continue
            h, t = strip(source), strip(target)
            pairs[name].append((h, t))
            if OUTPUTS[name][1]:                # undirected in Hetionet: add reverse
                pairs[name].append((t, h))

    manifest = {
        "source": f"{BASE_URL}/{EDGES_FILE}",
        "release": RELEASE,
        "source_sha256": EDGES_SHA256,
        "files": {},
    }
    for name, rows in pairs.items():
        path = out_dir / name
        with open(path, "w", newline="") as f:
            csv.writer(f).writerows(rows)       # same writer as earlier versions
        meta, both_dirs, _ = OUTPUTS[name]
        manifest["files"][name] = {
            "metaedge": meta,
            "rows": len(rows),
            "both_directions": both_dirs,
            "sha256": sha256(path),
        }
        print(f"  {meta}: {len(rows):>6} rows -> {path}")
    (out_dir / "hetionet_manifest.json").write_text(json.dumps(manifest, indent=2))

    # Name lookup, for human-readable reporting only; not used in training.
    nodes_path = fetch(NODES_FILE, out_dir)
    id_to_name = {}
    with open(nodes_path, newline="") as f:
        reader = csv.reader(f, delimiter="\t")
        next(reader)
        for row in reader:
            if len(row) >= 2:
                id_to_name[strip(row[0])] = row[1]
    (out_dir / "hetionet_id_to_name.json").write_text(json.dumps(id_to_name, indent=2))

    ctd = set(pairs["hetionet_indicated.csv"])
    cpd = set(pairs["hetionet_symptomatic.csv"])
    print(f"  CtD/CpD pairs in common: {len(ctd & cpd)}")


def verify(out_dir: Path, old_dir: Path, pdb_sym: Path | None) -> None:
    """Compare rebuilt files with the files used in the published runs."""
    print(f"\nVerifying against {old_dir}:")
    for name, (meta, _, old_name) in OUTPUTS.items():
        new, old = out_dir / name, old_dir / old_name
        if not old.exists():
            print(f"  {old_name}: not found, skipped")
            continue
        if sha256(new) == sha256(old):
            print(f"  {old_name} == {name} ({meta}): byte-identical")
        else:
            a, b = read_pairs(old), read_pairs(new)
            print(f"  {old_name} vs {name} ({meta}): bytes differ; "
                  f"{len(a & b)} shared pairs, {len(a - b)} only old, {len(b - a)} only new")

    if pdb_sym is not None:
        cpd = read_pairs(out_dir / "hetionet_symptomatic.csv")
        sym = read_pairs(pdb_sym)
        print(f"\nCpD pairs also in {pdb_sym.name}: {len(cpd & sym)} of {len(cpd)} "
              f"({len(sym)} symptomatic pairs in total)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--output-dir", default=".", type=Path)
    parser.add_argument("--verify-against", type=Path, default=None,
                        help="directory holding the files used in the published runs")
    parser.add_argument("--pdb-sym", type=Path, default=None,
                        help="PharmacotherapyDB symptomatic CSV, to measure its overlap with CpD")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    build(args.output_dir)
    if args.verify_against is not None:
        verify(args.output_dir, args.verify_against, args.pdb_sym)


if __name__ == "__main__":
    main()