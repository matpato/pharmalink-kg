# pharmalink-kg/tools

Scripts used to build, check and document a PharmaLinkDB release. They read the dataset, the MedJsonify export or the run outputs, and write reports or release files. None of them changes the pipeline's inputs.

## How to run them (server)

Every operation on the server runs inside Docker. Use the wrapper, from `~/pharmalink-kg`:

```bash
bash tools/run.sh <script.py> [arguments ...]
```

`run.sh` runs the script in the `pharmalink-kg` image so that `pronto` (ontology parsing) imports and the files it writes belong to you (no `chmod`/`chown` afterwards). It runs as your user when it can; when pronto is installed where your user cannot read it, it runs as root in the container and then gives you back every file it created or changed under the current folder, so keep outputs under the folder you run it from. Anything under your home folder is visible inside the container; relative paths are relative to the folder you run it from. To use another image: `PHARMALINK_IMAGE=pharmalink-kg:v3-20261206 bash tools/run.sh ...`.

Each script also has its own Docker command at the top of the file.

If a run stops with `PermissionError` on an output file, that file was created earlier by a container running as another user. Check that it holds nothing you need, then `sudo chown -R $(id -u):$(id -g) <folder>` and run again.

## Every release

| Script | What it does | Example |
|---|---|---|
| `make_changelog.py` | Adds a dated entry to `CHANGELOG.txt` (CORD-19 style, newest first): CHANGES from a text file, SUMMARY computed (entities and pairs new/removed, why pairs were removed, similarities, obsolete IDs), optional NOTES; writes `changes/v<old>_to_v<new>/` (pair lists, `id_map.csv`). DOID:4 dropped as in the published counts. Rerun with the same date replaces the entry. | see below |
| `verify_release.py` | Checks a release folder and prints PASS/FAIL with the numbers behind each CHANGES line: veto, provenance, drug/disease tables, similarity rules and meta, identifier forms, LF endings, splits, SHA256SUMS. Writes `verify_report.txt`. Exit 1 if a check fails. | `bash tools/run.sh verify_release.py release_v3` |
| `make_manifest.py` | Writes `manifest.json` (every file with size, rows, SHA-256; inputs; code commits; images; package versions) and `SHA256SUMS`. No git in the image: pass commits with `--commit`. | `bash tools/run.sh make_manifest.py --release-dir release_v3 --version 3 --medjsonify /home/mpato/MedJsonify --pharmalink /home/mpato/pharmalink-kg --commit medjsonify=<hash> --commit pharmalink=<hash>` |
| `results_table.py` | Reference results: mean ± std of MRR and Hits@10 per model and relation over seeds × folds; CSV and LaTeX rows. | `bash tools/run.sh results_table.py --output-root standalone/output --out release_notes/results_v3.csv` |
| `check_folds.py` | Exported CV folds: triples per relation in train/test, overlaps, partition, entities removed by the min-degree filter. | `bash tools/run.sh check_folds.py standalone/folds_work/out/splits standalone/input/dataset` |
| `audit_sample.py` | Manual label audit. `sample`: stratified sample (relation × vocabulary × support), one source label per pair with its section text, two blinded sheets and a key. `score`: precision with Wilson and stratum-weighted 95% intervals, qualifier loss, Cohen's kappa, items to adjudicate. Annotation rules: `AUDIT_GUIDE.md`. | `bash tools/run.sh audit_sample.py sample --export /home/mpato/MedJsonify/database/output --records /home/mpato/MedJsonify/jsonify/output/xml_files --per-relation 100 --double 50 --seed 20261210 --out release_notes/audit` then `bash tools/run.sh audit_sample.py score --dir release_notes/audit` |
| `medic_overlap_v3.py` | Overlap with MeDIC: exact shared pairs, comparable subset (drug and disease in both), opposite relations, our DrugBank drugs absent from MeDIC; optional MONDO→DO mapping. | `bash tools/run.sh medic_overlap_v3.py --ours standalone/input/dataset --medic standalone/input/benchmark/medic --out release_notes/medic_overlap_v3 --mondo-owl standalone/ontologies/mondo_v2026-06-02.owl` |

`make_changelog.py`, version 3 (the date is the publication date):

```bash
O=standalone/ontologies
bash tools/run.sh make_changelog.py --date YYYY-MM-DD --old-label 2 --new-label 3 \
    --old-indicated v2/triples_indicated.csv --old-contraindicated v2/triples_contraindicated.csv \
    --old-drug-sim v2/triples_drug_similar.csv --old-disease-sim v2/triples_disease_similar.csv \
    --new-dir standalone/input/dataset \
    --do $O/doid_v2026-06-30.owl --ordo $O/ORDO_en_4.9.owl --hp $O/hp_v2026-06-23.owl \
    --changes release_notes/changes_v3.txt --notes release_notes/notes_v3.txt \
    --pairs-dir release_v3/changes/v2_to_v3 --changelog release_v3/CHANGELOG.txt
```

Next version: `--old-label 3 --new-label 4`, the old files from `release_v3/`, the new ontology releases, `release_notes/changes_v4.txt`, `--pairs-dir release_v4/changes/v3_to_v4`, and `release_v4/CHANGELOG.txt` started as a copy of `release_v3/CHANGELOG.txt`. `changes_v<N>.txt` (one change per line) and `notes_v<N>.txt` are written by hand from the Git history (`git log --oneline v3.2.0..v3.3.0`) and the records; everything else is computed.

## Checks made for version 3 (kept as a record)

| Script | What it did | Example |
|---|---|---|
| `descriptor_counts.py` | Export breakdown 5 Dec → v3.2 (excluded terms, salt-form duplicates, veto after merge), approval-year coverage, DOID:1205 counts, counts of a benchmark's four files. | `bash tools/run.sh descriptor_counts.py --export /home/mpato/MedJsonify/database/output --export-old /home/mpato/MedJsonify/database/output_20261205 --benchmark medic --benchmark-dir standalone/input/benchmark/medic` |
| `descriptor_stats.py` | `similarity` (pairs at 1.0, degrees, HPO roots), `distmult` (runs below an MRR threshold), `v2sample` (sample of v2-only pairs with v3 label text). | `bash tools/run.sh descriptor_stats.py similarity --dataset standalone/input/dataset` |
| `check_specific.py` | For the v2-only sample: does v3 have the same drug with a more specific disease? | `bash tools/run.sh check_specific.py release_notes/v2_only_sample.csv /home/mpato/MedJsonify/database/output` |
| `count_spl_sections.py` | Which SPL sections (LOINC codes) the labels contain; PLR vs older Warnings/Precautions (for the future precaution relation). | `bash tools/run.sh count_spl_sections.py /home/mpato/MedJsonify/jsonify/input/xml_files --csv release_notes/spl_sections.csv` |
| `patch_fold_export.py` | Added the optional fold export to a copy of `kge_recommender.py` (now in the repository). | `bash tools/run.sh patch_fold_export.py standalone/folds_work/kge/kge_recommender.py` |
| `add_run_header.py` | Puts the Docker command at the top of every script here (run on the Mac). | `python3 tools/add_run_header.py tools` |

Related, in MedJsonify: `database/vetoed_pairs.py` (pairs removed by the contraindication veto, read from the Neo4j graph; run with `bash standalone/run_medjsonify.sh --network medjsonify-standalone --shell 'python3 /opt/airflow/dags/database/vetoed_pairs.py --out /opt/airflow/dags/database/output/veto --n 20'`).