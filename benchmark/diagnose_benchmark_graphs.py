"""
diagnose_benchmark_graphs.py  --  read-only diagnostic, writes nothing.

Rebuilds the Hetionet and PharmacotherapyDB training graphs exactly as
kge_recommender.py loads them, and reports:

  * rows read per file versus rows on disk (header handling),
  * disease-ID format per file ("DOID:" versus "DOID_"),
  * whether the clinical and similarity relations share disease nodes,
  * entity and triple counts, to compare with Table 1 of the paper,
  * duplicate triples and cross-relation pair overlap.

Run inside the pharmalink-kg image with python3 -u (see the command in the chat).

PHARMALINK=$(pwd)

# 1. Diagnostic, now with PharmaLinkDB and MeDIC
sudo docker run --rm --entrypoint python3 \
    -v $PHARMALINK/standalone/input:/data:ro \
    -v $PHARMALINK/benchmark:/opt/airflow/dags/benchmark:ro \
    pharmalink-kg:latest -u /opt/airflow/dags/benchmark/diagnose_benchmark_graphs.py

# 2. Do these files have a header row? (if not, they also lost their first pair)
sudo head -1 standalone/input/dataset/indicated.csv standalone/input/dataset/contraindicated.csv
sudo find standalone/input/benchmark -name "medic_*.csv" -exec sh -c 'echo "== $1"; head -1 "$1"' _ {} \;

# 3. Does PyKEEN remove duplicate triples? Prints 1 (yes) or 2 (no)
sudo docker run --rm --entrypoint python3 pharmalink-kg:latest -c \
  "import numpy as np; from pykeen.triples import TriplesFactory as T; print(T.from_labeled_triples(np.array([['a','r','b'],['a','r','b']])).num_triples)"

# After canonicalize_ids.py where we change _ by :

sudo docker run --rm --entrypoint python3 \
    -v $(pwd)/standalone/input:/data:ro \
    -v $(pwd)/benchmark:/opt/airflow/dags/benchmark:ro \
    pharmalink-kg:latest -u /opt/airflow/dags/benchmark/diagnose_benchmark_graphs.py

sudo rm -rf standalone/output/canonical      # only after the check looks right  
"""
import argparse
import csv
import re
import sys
from collections import Counter
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--hetionet-dir", default="/data/benchmark/hetionet")
parser.add_argument("--benchmark-dir", default="/data/benchmark")
parser.add_argument("--dataset-dir", default="/data/dataset")
args = parser.parse_args()

# ---------------------------------------------------------------------------
# Verbatim copies of the loader functions in kge/kge_recommender.py.
# Copied rather than imported: importing kge_recommender pulls in PyKEEN and
# torch and may run module-level code, which made the first version hang.
# ---------------------------------------------------------------------------
import pandas as pd

ROOT_TERMS = {"DOID:4", "DOID_4"}   # check this matches kge_recommender.py

def _read_drug_disease_csv(path: str) -> pd.DataFrame:
    """
    Read a drug-disease CSV regardless of whether it has a header or not,
    and regardless of whether a relation column is present.
    Returns a DataFrame with exactly two columns: drugs, disease.
    """
    df = pd.read_csv(path, header=0)

    if df.shape[1] == 3:
        df = df.iloc[:, [0, 2]]

    if df.shape[1] != 2:
        raise ValueError(
            f"{path}: expected 2 or 3 columns, got {df.shape[1]}. "
            "File must be (drug, disease) or (drug, relation, disease)."
        )

    df.columns = ["drugs", "disease"]

    before = len(df)
    df = df[~df["disease"].astype(str).isin({"DOID:4", "DOID_4"})].reset_index(drop=True)
    removed = before - len(df)
    if removed:
        print(f"{path}: removed {removed} row(s) referencing DO root term DOID:4")

    return df

def _read_similarity_csv(path: str) -> pd.DataFrame:
    """
    Read CSVs and return (indicated, contraindicated, similar, disease_similar) pairs.
    All similarity CSVs are expected to have a header row.
    Similarity pairs are deduplicated -- (A,B) and (B,A) are treated as the same.
    """
    peek = pd.read_csv(path, nrows=1, header=None)
    has_header = isinstance(peek.iloc[0, 0], str) and not peek.iloc[0, 0].replace("_","").replace(":","").isdigit()
    df = pd.read_csv(path, header=0 if has_header else None)

    # keep only first two columns — drops tanimoto/morgan if present
    df = df.iloc[:, :2]
    df.columns = ["drugsA", "drugsB"]
    return df

def _read_pairs(path: str) -> list[tuple[str, str]]:
    """Directed drug-disease pairs -- keep as-is."""
    df = _read_drug_disease_csv(path)
    return list(zip(df.iloc[:, 0], df.iloc[:, 1]))


def _read_pairs_deduped(path: str) -> list[tuple[str, str]]:
    """Undirected pairs -- keep only canonical (A,B) where A <= B."""
    df = _read_similarity_csv(path)
    seen  = set()
    pairs = []
    dropped = 0          
    for a, b in zip(df.iloc[:, 0], df.iloc[:, 1]):
        a, b = str(a), str(b)
        if a in ROOT_TERMS or b in ROOT_TERMS:
            dropped += 1
            continue
        key  = (min(a, b), max(a, b))
        if key not in seen:
            seen.add(key)
            pairs.append((a, b))
    if dropped:
        print(f"  {path}: dropped {dropped} row(s) referencing a root term (e.g. DOID:4)")
    return pairs

def load_symmetric_pairs(path: str) -> list[tuple[str, str]]:
    """
    Canonical undirected pairs from disk, expanded to both directions
    for KGE training -- TransE/RotatE need both (A,sim,B) and (B,sim,A)
    as explicit triples to represent an undirected relation; ComplEx/
    DistMult tolerate it redundantly. See rationale in disease_similar
    write-up.
    """
    canonical = _read_pairs_deduped(path)
    return canonical + [(b, a) for a, b in canonical]



print('Loader: verbatim copy of kge_recommender.py functions', flush=True)


def raw_rows(path: Path) -> int:
    with open(path, newline="") as f:
        return sum(1 for r in csv.reader(f) if r)


_PREFIX = re.compile(r"^([A-Za-z]+)([:_])")


def fmt(ids) -> str:
    """Count IDs per prefix and separator, e.g. DOID:=77, DOID_=50, DB=551."""
    c = Counter()
    for x in ids:
        m = _PREFIX.match(str(x))
        c[m.group(1) + m.group(2) if m else re.sub(r"[^A-Za-z].*", "", str(x)) or "other"] += 1
    return ", ".join(f"{k}={v}" for k, v in sorted(c.items()))


def canon(x) -> str:
    """DOID_3312 -> DOID:3312 (same for any PREFIX_ form)."""
    return _PREFIX.sub(lambda m: m.group(1) + ":", str(x), count=1)


def find(name: str) -> Path | None:
    hits = sorted(Path(args.benchmark_dir).rglob(name))
    return hits[0] if hits else None


def report(title, clinical, similarity, binary_symmetrize):
    print("=" * 72)
    print(title)
    print("=" * 72)
    rel = {}
    for label, path in clinical.items():
        if path is None or not path.exists():
            print(f"  {label:<18} MISSING")
            continue
        pairs = _read_pairs(str(path))
        rel[label] = pairs
        print(f"  {label:<18} {path.name:<38} on disk {raw_rows(path):>6} | "
              f"loaded {len(pairs):>6} | diseases: {fmt({d for _, d in pairs})}")
    for label, path in similarity.items():
        if path is None or not path.exists():
            print(f"  {label:<18} MISSING")
            rel[label] = []
            continue
        pairs = load_symmetric_pairs(str(path))
        if binary_symmetrize:                  # what load_pairs_from_csvs adds
            pairs = pairs + [(b, a) for a, b in pairs]
        rel[label] = pairs
        ents = {x for p in pairs for x in p}
        print(f"  {label:<18} {path.name:<38} on disk {raw_rows(path):>6} | "
              f"loaded {len(pairs):>6} | ids: {fmt(ents)}")

    clin = [r for r in clinical if r in rel]
    drugs = {a for r in clin for a, _ in rel[r]}
    dis = {b for r in clin for _, b in rel[r]}
    print(f"\n  Unique drugs (clinical): {len(drugs)}   Unique diseases (clinical): {len(dis)}")

    for r in clin:
        d_r = {b for _, b in rel[r]}
        for s in similarity:
            s_ents = {x for p in rel.get(s, []) for x in p}
            print(f"  diseases of {r:<16} also in {s:<16}: {len(d_r & s_ents):>4} of {len(d_r)}")
    for i, a in enumerate(clin):
        for b in clin[i + 1:]:
            print(f"  pairs shared by {a} and {b}: {len(set(rel[a]) & set(rel[b]))}")

    triples = [(h, r, t) for r, ps in rel.items() for h, t in ps]
    ents = {x for h, _, t in triples for x in (h, t)}
    split = len(ents) - len({canon(x) for x in ents})
    print(f"\n  Triples (with duplicates): {len(triples)} | unique: {len(set(triples))} "
          f"| entities: {len(ents)}")
    print(f"  SPLIT ENTITIES (same ID in both ':' and '_' form): {split}\n")


het = Path(args.hetionet_dir)
report(
    "HETIONET (as loaded by load_pairs_from_csvs, symmetrize_similarity=True)",
    {"is_indicated": het / "hetionet_indicated.csv",
     "is_contraindicated": het / "hetionet_contraindicated.csv"},
    {"drug_similar": het / "hetionet_compound_sim.csv",
     "disease_similar": het / "hetionet_disease_sim.csv"},
    binary_symmetrize=True,
)
report(
    "PHARMACOTHERAPYDB (as loaded by load_graded_pairs_from_csvs)",
    {"is_disease_modifying": find("pharmacotherapydb_dm.csv"),
     "is_symptomatic": find("pharmacotherapydb_sym.csv"),
     "is_contraindicated": het / "hetionet_contraindicated.csv"},
    {"drug_similar": find("pharmacotherapydb_compound_sim.csv"),
     "disease_similar": find("pharmacotherapydb_disease_sim.csv")},
    binary_symmetrize=False,
)
ds = Path(args.dataset_dir)
report(
    "PHARMALINKDB (as loaded by load_pairs_from_csvs, symmetrize_similarity=True)",
    {"is_indicated": ds / "indicated.csv",
     "is_contraindicated": ds / "contraindicated.csv"},
    {"drug_similar": ds / "drug_similar.csv",
     "disease_similar": ds / "disease_similar.csv"},
    binary_symmetrize=True,
)
report(
    "MEDIC (as loaded by load_pairs_from_csvs, symmetrize_similarity=True)",
    {"is_indicated": find("medic_indicated.csv"),
     "is_contraindicated": find("medic_contraindicated.csv")},
    {"drug_similar": find("medic_compound_sim.csv"),
     "disease_similar": find("medic_disease_sim.csv")},
    binary_symmetrize=True,
)
print("Note: PharmacotherapyDB's borrowed file is taken from", het,
      "-- if your config resolved it elsewhere, tell me.")




"""
OUTPUT:

Loader: verbatim copy of kge_recommender.py functions
========================================================================
HETIONET (as loaded by load_pairs_from_csvs, symmetrize_similarity=True)
========================================================================
  is_indicated       hetionet_indicated.csv                 on disk    755 | loaded    754 | diseases: DOID:=77
  is_contraindicated hetionet_contraindicated.csv           on disk    390 | loaded    389 | diseases: DOID:=50
  drug_similar       hetionet_compound_sim.csv              on disk  12972 | loaded  25944 | ids: DB=1281
  disease_similar    hetionet_disease_sim.csv               on disk   1086 | loaded   2172 | ids: DOID:=129

  Unique drugs (clinical): 551   Unique diseases (clinical): 91
  diseases of is_indicated     also in drug_similar    :    0 of 77
  diseases of is_indicated     also in disease_similar :   74 of 77
  diseases of is_contraindicated also in drug_similar    :    0 of 50
  diseases of is_contraindicated also in disease_similar :   49 of 50
  pairs shared by is_indicated and is_contraindicated: 0

  Triples (with duplicates): 29259 | unique: 15201 | entities: 1503
  SPLIT ENTITIES (same ID in both ':' and '_' form): 0

========================================================================
PHARMACOTHERAPYDB (as loaded by load_graded_pairs_from_csvs)
========================================================================
  is_disease_modifying pharmacotherapydb_dm.csv               on disk    755 | loaded    754 | diseases: DOID:=77
  is_symptomatic     pharmacotherapydb_sym.csv              on disk    390 | loaded    389 | diseases: DOID:=50
  is_contraindicated hetionet_contraindicated.csv           on disk    390 | loaded    389 | diseases: DOID:=50
  drug_similar       pharmacotherapydb_compound_sim.csv     on disk    439 | loaded    876 | ids: DB=280
  disease_similar    pharmacotherapydb_disease_sim.csv      on disk     12 | loaded     12 | ids: DOID:=12

  Unique drugs (clinical): 550   Unique diseases (clinical): 91
  diseases of is_disease_modifying also in drug_similar    :    0 of 77
  diseases of is_disease_modifying also in disease_similar :   11 of 77
  diseases of is_symptomatic   also in drug_similar    :    0 of 50
  diseases of is_symptomatic   also in disease_similar :    6 of 50
  diseases of is_contraindicated also in drug_similar    :    0 of 50
  diseases of is_contraindicated also in disease_similar :    6 of 50
  pairs shared by is_disease_modifying and is_symptomatic: 0
  pairs shared by is_disease_modifying and is_contraindicated: 0
  pairs shared by is_symptomatic and is_contraindicated: 388

  Triples (with duplicates): 2420 | unique: 2420 | entities: 641
  SPLIT ENTITIES (same ID in both ':' and '_' form): 0

========================================================================
PHARMALINKDB (as loaded by load_pairs_from_csvs, symmetrize_similarity=True)
========================================================================
/data/dataset/indicated.csv: removed 172 row(s) referencing DO root term DOID:4
  is_indicated       indicated.csv                          on disk   2722 | loaded   2549 | diseases: DOID:=583, Orphanet_=45
/data/dataset/contraindicated.csv: removed 60 row(s) referencing DO root term DOID:4
  is_contraindicated contraindicated.csv                    on disk   1441 | loaded   1380 | diseases: DOID:=211, Orphanet_=11
  drug_similar       drug_similar.csv                       on disk    369 | loaded   1472 | ids: DB=188
  disease_similar    disease_similar.csv                    on disk    979 | loaded   1956 | ids: DOID:=384, Orphanet_=2

  Unique drugs (clinical): 561   Unique diseases (clinical): 712
  diseases of is_indicated     also in drug_similar    :    0 of 628
  diseases of is_indicated     also in disease_similar :  329 of 628
  diseases of is_contraindicated also in drug_similar    :    0 of 222
  diseases of is_contraindicated also in disease_similar :  142 of 222
  pairs shared by is_indicated and is_contraindicated: 99

  Triples (with duplicates): 7357 | unique: 5643 | entities: 1273
  SPLIT ENTITIES (same ID in both ':' and '_' form): 0

========================================================================
MEDIC (as loaded by load_pairs_from_csvs, symmetrize_similarity=True)
========================================================================
  is_indicated       medic_indicated.csv                    on disk   6777 | loaded   6776 | diseases: DOID:=740, HP:=210, MONDO:=651, Orphanet_=138
  is_contraindicated medic_contraindicated.csv              on disk   2797 | loaded   2796 | diseases: DOID:=221, HP:=82, MONDO:=253, Orphanet_=25
  drug_similar       medic_compound_sim.csv                 on disk    302 | loaded    604 | ids: CHEBI_=7, DB=192, PUBCHEM=13, UNII_=3
  disease_similar    medic_disease_sim.csv                  on disk   3229 | loaded  12912 | ids: DOID:=453, HP:=120, MONDO:=658, Orphanet_=2

  Unique drugs (clinical): 1838   Unique diseases (clinical): 1989
  diseases of is_indicated     also in drug_similar    :    0 of 1739
  diseases of is_indicated     also in disease_similar : 1079 of 1739
  diseases of is_contraindicated also in drug_similar    :    0 of 581
  diseases of is_contraindicated also in disease_similar :  395 of 581
  pairs shared by is_indicated and is_contraindicated: 70

  Triples (with duplicates): 23088 | unique: 16330 | entities: 3827
  SPLIT ENTITIES (same ID in both ':' and '_' form): 0

Note: PharmacotherapyDB's borrowed file is taken from /data/benchmark/hetionet -- if your config resolved it elsewhere, tell me.
"""


"""
FROM ORIGINAL

Loader: verbatim copy of kge_recommender.py functions
========================================================================
HETIONET (as loaded by load_pairs_from_csvs, symmetrize_similarity=True)
========================================================================
  is_indicated       hetionet_indicated.csv                 on disk    755 | loaded    754 | diseases: DOID:=77
  is_contraindicated hetionet_contraindicated.csv           on disk    390 | loaded    389 | diseases: DOID_=50
  drug_similar       hetionet_compound_sim.csv              on disk  12972 | loaded  25944 | ids: DB=1281
  disease_similar    hetionet_disease_sim.csv               on disk   1086 | loaded   2172 | ids: DOID_=129

  Unique drugs (clinical): 551   Unique diseases (clinical): 127
  diseases of is_indicated     also in drug_similar    :    0 of 77
  diseases of is_indicated     also in disease_similar :    0 of 77
  diseases of is_contraindicated also in drug_similar    :    0 of 50
  diseases of is_contraindicated also in disease_similar :   49 of 50
  pairs shared by is_indicated and is_contraindicated: 0

  Triples (with duplicates): 29259 | unique: 15201 | entities: 1578
  SPLIT ENTITIES (same ID in both ':' and '_' form): 75

========================================================================
PHARMACOTHERAPYDB (as loaded by load_graded_pairs_from_csvs)
========================================================================
  is_disease_modifying pharmacotherapydb_dm.csv               on disk    755 | loaded    754 | diseases: DOID:=77
  is_symptomatic     pharmacotherapydb_sym.csv              on disk    390 | loaded    389 | diseases: DOID:=50
  is_contraindicated hetionet_contraindicated.csv           on disk    390 | loaded    389 | diseases: DOID_=50
  drug_similar       pharmacotherapydb_compound_sim.csv     on disk    439 | loaded    876 | ids: DB=280
  disease_similar    pharmacotherapydb_disease_sim.csv      on disk     12 | loaded     12 | ids: DOID:=12

  Unique drugs (clinical): 550   Unique diseases (clinical): 141
  diseases of is_disease_modifying also in drug_similar    :    0 of 77
  diseases of is_disease_modifying also in disease_similar :   11 of 77
  diseases of is_symptomatic   also in drug_similar    :    0 of 50
  diseases of is_symptomatic   also in disease_similar :    6 of 50
  diseases of is_contraindicated also in drug_similar    :    0 of 50
  diseases of is_contraindicated also in disease_similar :    0 of 50
  pairs shared by is_disease_modifying and is_symptomatic: 0
  pairs shared by is_disease_modifying and is_contraindicated: 0
  pairs shared by is_symptomatic and is_contraindicated: 0

  Triples (with duplicates): 2420 | unique: 2420 | entities: 691
  SPLIT ENTITIES (same ID in both ':' and '_' form): 50

========================================================================
PHARMALINKDB (as loaded by load_pairs_from_csvs, symmetrize_similarity=True)
========================================================================
/data/dataset/indicated.csv: removed 172 row(s) referencing DO root term DOID:4
  is_indicated       indicated.csv                          on disk   2722 | loaded   2549 | diseases: DOID_=583, Orphanet_=45
/data/dataset/contraindicated.csv: removed 60 row(s) referencing DO root term DOID:4
  is_contraindicated contraindicated.csv                    on disk   1441 | loaded   1380 | diseases: DOID_=211, Orphanet_=11
  drug_similar       drug_similar.csv                       on disk    369 | loaded   1472 | ids: DB=188
  disease_similar    disease_similar.csv                    on disk    979 | loaded   1956 | ids: DOID_=384, Orphanet_=2

  Unique drugs (clinical): 561   Unique diseases (clinical): 712
  diseases of is_indicated     also in drug_similar    :    0 of 628
  diseases of is_indicated     also in disease_similar :  329 of 628
  diseases of is_contraindicated also in drug_similar    :    0 of 222
  diseases of is_contraindicated also in disease_similar :  142 of 222
  pairs shared by is_indicated and is_contraindicated: 99

  Triples (with duplicates): 7357 | unique: 5643 | entities: 1273
  SPLIT ENTITIES (same ID in both ':' and '_' form): 0

========================================================================
MEDIC (as loaded by load_pairs_from_csvs, symmetrize_similarity=True)
========================================================================
  is_indicated       medic_indicated.csv                    on disk   6777 | loaded   6776 | diseases: DOID_=740, HP_=210, MONDO_=651, Orphanet_=138
  is_contraindicated medic_contraindicated.csv              on disk   2797 | loaded   2796 | diseases: DOID_=221, HP_=82, MONDO_=253, Orphanet_=25
  drug_similar       medic_compound_sim.csv                 on disk    302 | loaded    604 | ids: CHEBI_=7, DB=192, PUBCHEM=13, UNII_=3
  disease_similar    medic_disease_sim.csv                  on disk   3229 | loaded  12912 | ids: DOID_=453, HP_=120, MONDO_=658, Orphanet_=2

  Unique drugs (clinical): 1838   Unique diseases (clinical): 1989
  diseases of is_indicated     also in drug_similar    :    0 of 1739
  diseases of is_indicated     also in disease_similar : 1079 of 1739
  diseases of is_contraindicated also in drug_similar    :    0 of 581
  diseases of is_contraindicated also in disease_similar :  395 of 581
  pairs shared by is_indicated and is_contraindicated: 70

  Triples (with duplicates): 23088 | unique: 16330 | entities: 3827
  SPLIT ENTITIES (same ID in both ':' and '_' form): 0

Note: PharmacotherapyDB's borrowed file is taken from /data/benchmark/hetionet -- if your config resolved it elsewhere, tell me.

"""