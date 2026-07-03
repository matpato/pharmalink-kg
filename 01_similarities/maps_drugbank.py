import requests, time, csv

def drugbank_to_chebi(db_id: str):
    """Map a DrugBank ID to a ChEBI ID via PubChem cross-references."""
    try:
        # step 1: get PubChem CID from DrugBank ID
        url = f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/{db_id}/xrefs/RegistryID/JSON"
        resp = requests.get(url, timeout=15)
        if not resp.ok:
            return None
        data = resp.json()
        registry_ids = (data.get("InformationList", {})
                            .get("Information", [{}])[0]
                            .get("RegistryID", []))
        # find ChEBI xref
        for rid in registry_ids:
            if rid.startswith("CHEBI:"):
                return rid.replace("CHEBI:", "CHEBI:")
        return None
    except Exception as e:
        print(f"  Error mapping {db_id}: {e}")
        return None

def drugbank_to_chebi_unichem(db_id: str):
    """Fallback: map DrugBank ID to ChEBI via UniChem."""
    try:
        # UniChem source IDs: DrugBank=2, ChEBI=7
        url = f"https://www.ebi.ac.uk/unichem/rest/src_compound_id/{db_id}/2/7"
        resp = requests.get(url, timeout=15)
        if resp.ok:
            data = resp.json()
            if data and isinstance(data, list):
                return f"CHEBI:{data[0]['src_compound_id']}"
        return None
    except Exception:
        return None
    
# read DrugBank IDs
with open("/tmp/drugbank_ids.txt") as f:
    db_ids = [line.strip() for line in f if line.strip()]

print(f"Mapping {len(db_ids)} DrugBank IDs to ChEBI...")
mapping = {}
for i, db_id in enumerate(db_ids):
    # try PubChem first
    chebi = drugbank_to_chebi(db_id)
    if chebi:
        mapping[db_id] = chebi
        print(f"  {db_id} -> {chebi} (PubChem)")
    else:
        # fallback to UniChem
        chebi = drugbank_to_chebi_unichem(db_id)
        if chebi:
            mapping[db_id] = chebi
            print(f"  {db_id} -> {chebi} (UniChem)")
        else:
            print(f"  {db_id} -> no ChEBI found")
    time.sleep(0.2)  

print(f"\nMapped {len(mapping)} / {len(db_ids)} DrugBank IDs to ChEBI")

# save mapping
with open("/tmp/db_to_chebi.csv", "w") as f:
    writer = csv.writer(f)
    writer.writerow(["drugbank", "chebi"])
    for db_id, chebi in mapping.items():
        writer.writerow([db_id, chebi])


""" # 1. map DrugBank -> ChEBI via PubChem
>> python3 maps_drugbank.py

# 2. apply mapping to CSVs
python3 << 'EOF'
import pandas as pd

mapping = pd.read_csv("/tmp/db_to_chebi.csv").set_index("drugbank")["chebi"].to_dict()

for csv_file in ["indicated.csv", "contraindicated.csv"]:
    path = f"standalone/input/{csv_file}"
    df = pd.read_csv(path)
    before = df["drugs"].str.startswith("DB", na=False).sum()
    df["drugs"] = df["drugs"].map(lambda x: mapping.get(x, x))
    after = df["drugs"].str.startswith("DB", na=False).sum()
    print(f"{csv_file}: {before} DrugBank rows → {after} unmapped remaining")
    df.to_csv(path, index=False)
EOF


# 3. drop any remaining unmapped DrugBank rows
awk -F',' 'NR==1 || $1!~/^DB/' \
    standalone/input/indicated.csv > /tmp/ind.csv && \
    mv /tmp/ind.csv standalone/input/indicated.csv

awk -F',' 'NR==1 || $1!~/^DB/' \
    standalone/input/contraindicated.csv > /tmp/con.csv && \
    mv /tmp/con.csv standalone/input/contraindicated.csv

# 4. rerun structural similarity for the newly added ChEBI drugs
python3 structural_similarity.py --input-dir /data --output-dir /data
 """


""" 

-- output
Mapping 327 DrugBank IDs to ChEBI...
  DB00002 -> no ChEBI found
  DB00012 -> no ChEBI found
  DB00019 -> no ChEBI found
  DB00051 -> no ChEBI found
  DB00052 -> no ChEBI found
  DB00073 -> no ChEBI found
  DB00091 -> CHEBI:4031
  DB00099 -> no ChEBI found
  DB00112 -> no ChEBI found
  DB00115 -> no ChEBI found
  DB00123 -> CHEBI:18019
  DB00126 -> CHEBI:29073
  DB00162 -> CHEBI:17336
 """