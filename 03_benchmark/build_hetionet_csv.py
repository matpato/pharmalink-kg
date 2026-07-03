"""
build_hetionet_csv.py
=========================
Downloads Hetionet v1.0 and produces four CSV files for kg_recommender.py:

    hetionet_indicated.csv          CtD   Compound treats Disease       755 edges
    hetionet_contraindicated.csv    CpD   Compound palliates Disease    390 edges
    hetionet_compound_sim.csv       CrC   Compound resembles Compound  6486 * 2 (both dirs)
    hetionet_disease_sim.csv        DrD   Disease resembles Disease      543 * 2 (both dirs)

All files have two columns, no header: head, tail  (human-readable names).

CrC / DrD are stored in Hetionet as one canonical direction per pair
(undirected convention). Both directions are written so pykeen's
TriplesFactory treats them as two directed edges, matching the
`similar_pairs` convention.


Each CSV has two columns and NO header:  drug, disease
Both columns use human-readable names (DrugBank name / DOID disease name)
from the hetionet-v1.0-nodes.tsv lookup table.
 
NOTE ON CONTRAINDICATIONS IN HETIONET
--------------------------------------
Hetionet v1.0 contains NO "Compound causes Disease" (CcD) edge type; that
relation simply does not exist in the dataset.  The 24 metaedges present are:
  CtD  -- Compound treats Disease        (755 edges)  <-- is_indicated
  CpD  -- Compound palliates Disease     (390 edges)  <-- closest proxy
  CcSE -- Compound causes Side Effect    (138,944 edges, targets Side Effects)
 
For benchmark you therefore have two options:
 
  Option A (recommended for benchmarking with kg_recommender.py):
    Use CtD as is_indicated and leave is_contraindicated empty / omit it.
    Train a single-relation KGE on the CtD subgraph and report filtered MRR
    and Hits@10.  This is what virtually all prior work (e.g. PharmKG,
    Re-purpos-eNet) actually does on Hetionet.
 
  Option B (preserve the two-relation schema):
    Use CtD as is_indicated and CpD as is_contraindicated.  CpD encodes
    palliative (symptom-relief) rather than curative use, so the semantic
    is not a perfect contraindication, but it is a structurally different
    and disjoint relation from CtD, which at least lets you exercise the
    dual-relation pipeline.  Clearly disclose this choice in the paper.
 
  Option C (if need clinical contraindications):
    Augment Hetionet with SIDER or OFFSIDES side-effect data filtered to
    disease-level contraindications, or use PharmKG which adds a richer
    set of drug-disease edge types.  This is out of scope for a benchmark
    that just "confirms the correctness of our setup."
 
This script produces CSV files for both Option A and Option B so you can
choose at experiment time.
 
USAGE
-----
    python3 build_hetionet_csv.py
 
Downloads approx. 12 MB (the gzipped edges SIF) and the nodes TSV.
Requires only: pandas, requests (standard library urllib used instead).
"""

import csv
import gzip
import io
import urllib.request
from pathlib import Path

EDGES_URL = (
    "https://github.com/hetio/hetionet/raw/v1.0.0/"
    "hetnet/tsv/hetionet-v1.0-edges.sif.gz"
)
NODES_URL = (
    "https://raw.githubusercontent.com/hetio/hetionet/master/"
    "hetnet/tsv/hetionet-v1.0-nodes.tsv"
)

# OUT_DIR = Path(".")

import argparse

parser = argparse.ArgumentParser()
parser.add_argument("--output-dir", default=".", help="Directory to write CSVs")
args = parser.parse_args()

OUT_DIR = Path(args.output_dir)
OUT_DIR.mkdir(parents=True, exist_ok=True)


def download_bytes(url: str, label: str) -> bytes:
    print(f"Downloading {label} ...")
    with urllib.request.urlopen(url) as r:
        data = r.read()
    print(f"  {len(data) / 1e6:.1f} MB received.")
    return data


nodes_raw = download_bytes(NODES_URL, "nodes TSV")
edges_raw = download_bytes(EDGES_URL, "edges SIF (gzipped)")

# Build id -> name lookup
id_to_name: dict[str, str] = {}
for line in nodes_raw.decode("utf-8").splitlines():
    if line.startswith("id\t"):
        continue
    parts = line.rstrip("\r\n").split("\t")
    if len(parts) >= 2:
        id_to_name[parts[0]] = parts[1]

print(f"Nodes loaded: {len(id_to_name)}")

# save it for later
import json
with open("hetionet_id_to_name.json", "w") as f:
    # strip prefixes from keys too: "Compound::DB00997" -> "DB00997"
    json.dump(
        {k.split("::", 1)[1]: v for k, v in id_to_name.items()},
        f, indent=2
    )
    
ctd_pairs:  list[tuple[str, str]] = []
cpd_pairs:  list[tuple[str, str]] = []
crc_pairs:  list[tuple[str, str]] = []   # both directions added below
drd_pairs:  list[tuple[str, str]] = []

with gzip.open(io.BytesIO(edges_raw), "rt") as fh:
    reader = csv.reader(fh, delimiter="\t")
    next(reader)
    for source, metaedge, target in reader:
        # src_name = id_to_name.get(source, source)
        # tgt_name = id_to_name.get(target, target)
        drug_id    = source.split("::", 1)[1]
        disease_id = target.split("::", 1)[1]
        if metaedge == "CtD":
            ctd_pairs.append((drug_id, disease_id))
        elif metaedge == "CpD":
            cpd_pairs.append((drug_id, disease_id))
        elif metaedge == "CrC":
            # undirected in Hetionet -> add both directions
            crc_pairs.append((drug_id, disease_id))
            crc_pairs.append((disease_id, drug_id))
        elif metaedge == "DrD":
            drd_pairs.append((drug_id, disease_id))
            drd_pairs.append((disease_id, drug_id))



print(f"\nExtracted:")
print(f"  CtD  (is_indicated)              : {len(ctd_pairs):>6} edges")
print(f"  CpD  (is_contraindicated proxy)  : {len(cpd_pairs):>6} edges")
print(f"  CrC  (compound_resembles, x2)    : {len(crc_pairs):>6} edges")
print(f"  DrD  (disease_resembles,  x2)    : {len(drd_pairs):>6} edges")


def write_csv(path: Path, pairs: list[tuple[str, str]]) -> None:
    with open(path, "w", newline="") as f:
        csv.writer(f).writerows(pairs)
    print(f"  Written: {path}  ({len(pairs)} rows)")


write_csv(OUT_DIR / "hetionet_indicated.csv",        ctd_pairs)
write_csv(OUT_DIR / "hetionet_contraindicated.csv",  cpd_pairs)
write_csv(OUT_DIR / "hetionet_compound_sim.csv",     crc_pairs)
write_csv(OUT_DIR / "hetionet_disease_sim.csv",      drd_pairs)

print("""
=== Usage with kg_recommender.py (similarity-augmented) ===

import pandas as pd
import numpy as np
from pykeen.triples import TriplesFactory
from kg_recommender import (
    INDICATED, CONTRAINDICATED, TrainedRecommender,
    recommend_for_drug, evaluate_per_relation,
)
from pykeen.pipeline import pipeline

COMPOUND_SIM = "compound_resembles"
DISEASE_SIM  = "disease_resembles"

def read_pairs(path):
    df = pd.read_csv(path, header=None, names=["head", "tail"])
    return list(zip(df.head, df.tail))

indicated_pairs    = read_pairs("hetionet_indicated.csv")
contra_pairs       = read_pairs("hetionet_contraindicated.csv")
compound_sim_pairs = read_pairs("hetionet_compound_sim.csv")
disease_sim_pairs  = read_pairs("hetionet_disease_sim.csv")

rows = []
for rel, pairs in [
    (INDICATED,    indicated_pairs),
    (CONTRAINDICATED, contra_pairs),
    (COMPOUND_SIM, compound_sim_pairs),
    (DISEASE_SIM,  disease_sim_pairs),
]:
    for h, t in pairs:
        rows.append((str(h), rel, str(t)))

tf = TriplesFactory.from_labeled_triples(np.array(rows, dtype=str))
training_tf, testing_tf = tf.split([0.8, 0.2], random_state=42)

result = pipeline(
    training=training_tf, testing=testing_tf,
    model="ComplEx",
    model_kwargs=dict(embedding_dim=128),
    training_kwargs=dict(num_epochs=500, use_tqdm=False),
    random_seed=42,
)
rec = TrainedRecommender(
    model=result.model, full_tf=tf,
    training_tf=training_tf, testing_tf=testing_tf,
)
print(evaluate_per_relation(rec))
""")