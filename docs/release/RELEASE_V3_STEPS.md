# PharmaLinkDB v3 release and runs: steps, scripts and errors (12 Dec 2026)

Dec 12, 2026 · @MPato

## Overview and order of work

The release folder `release_v3/` now holds each file once, under the names of the descriptor's file table; the k = 3 runs for PharmacotherapyDB and Hetionet run first on GPU 0 (Tesla P4), and the epoch sweep follows after their `all done`.

All server commands run from `~/pharmalink-kg`. Every Python tool runs inside the `pharmalink-kg` image through `bash tools/run.sh <script.py> …`; seed queues run as root through `standalone/run_seeds.sh`. Commits are made on the Mac only (no `git` on the server); files reach the server with `scp`.

1. Zenodo record of MedJsonify 3.2.0: replace the one-line description (section below).
2. Clean the release folder: move the superseded 8 Dec files, put `v2_only_sample.csv` where the changelog points, give the pair files the release header.
3. Copy the remaining release files into `release_v3/` under their release names and build `unified_records.json.zip`.
4. Update `verify_release.py` and `make_manifest.py` on the server; run `make_manifest.py`, then `verify_release.py`.
5. Let the k = 3 queue (PharmacotherapyDB, Hetionet) finish on GPU 0.
6. Start the epoch sweep (PharmaLinkDB, k = 5, seed 1, 300 / 600 / 2,400 epochs) on GPU 0.

| Item | Value |
| --- | --- |
| MedJsonify commit (tag `v3.2.0`) | `d146220b89579602edd033442f9c420e4f3a89ab` |
| PharmaLink-KG commit | 40 characters from `git rev-parse HEAD` on the Mac, after committing the tools |
| Reference runs | k = 5, 1,200 epochs, dim 64, seeds 1–5, GPU 0 (Tesla P4) |
| Project copies of the tools | `claude/verify_release.py`, `claude/make_manifest.py`, `claude/make_changelog.py`, `claude/tools_run.sh`, `claude/run_seeds.sh` |

## Zenodo description of MedJsonify 3.2.0

The software record (Version v3.2.0, published 10 Dec 2026) had only the line "Pipeline version used to build PharmaLinkDB v3". The full replacement text, keywords and related works are in the project doc `claude/ZENODO_MEDJSONIFY_3.2.0_DESCRIPTION.md`.

1. On Zenodo, open the record and choose Edit → Description; paste the text. Editing metadata creates no new version and keeps the DOI.
2. Add keywords (DailyMed, Structured Product Labeling, drug indications, contraindications, knowledge graph, named-entity recognition, DrugBank, Disease Ontology).
3. Related works: "Is supplement to" the PharmaLinkDB v3 dataset DOI; the GitHub tag URL.
4. Next release: put the text in the GitHub release notes (Zenodo copies them) or in `.zenodo.json`.

Open question: the MedJsonify README gives `10.5281/zenodo.21691876` and the descriptor `10.5281/zenodo.21384487`; one of them may be the software record. Check which is the dataset before linking it.

## Release folder clean-up

The 8 Dec pair files from the old `changes_v2_v3.py` were duplicates of the 12 Dec `make_changelog.py` output, and one of them disagreed: `pairs_only_v2.csv` had 1,714 lines against 1,482 in `pairs_only_old.csv`. The 232 extra rows are the version 2 pairs with the root term DOID:4 (172 indicated, 60 contraindicated), which the published counts drop.

| File in `release_notes/` (8–11 Dec) | Current file in `release_v3/` | Lines (old / new) |
| --- | --- | --- |
| `pairs_only_v2.csv` | `changes/v2_to_v3/pairs_only_old.csv` | 1,714 / 1,482 |
| `pairs_only_v3.csv` | `changes/v2_to_v3/pairs_only_new.csv` | 4,669 / 4,669 |
| `pairs_both.csv` | `changes/v2_to_v3/pairs_both.csv` | 2,449 / 2,449 |
| `v2_to_v3_id_map.csv` | `changes/v2_to_v3/id_map.csv` | 20 / 20 |
| `CHANGES_v2_to_v3.txt`, `CHANGES_v2_to_v3_validation.txt` | SUMMARY section of `CHANGELOG.txt` | — |
| `v2_only_sample.csv` | `changes/v2_to_v3/v2_only_sample.csv` (path cited in `notes_v3.txt`) | missing before step 2 |

`changes_v3.txt` and `notes_v3.txt` stay in `release_notes/`: they are the hand-written input that `make_changelog.py` copies into `CHANGELOG.txt`, and they are not uploaded.

**Step 1: check (reads only).**

```bash
cd ~/pharmalink-kg
ls -R release_v3/changes
wc -l release_notes/pairs_*.csv release_notes/v2_to_v3_id_map.csv release_v3/changes/v2_to_v3/*.csv
grep -c '' release_v3/triples_*.csv standalone/input/dataset/{indicated,contraindicated}.csv
```

**Step 2: move the superseded files (nothing deleted).** Each step runs only if the previous one worked.

```bash
cd ~/pharmalink-kg
cp release_notes/v2_only_sample.csv release_v3/changes/v2_to_v3/ && \
mkdir -p release_notes/superseded_20261208 && \
mv release_notes/{pairs_both,pairs_only_v2,pairs_only_v3}.csv release_notes/v2_to_v3_id_map.csv \
   release_notes/CHANGES_v2_to_v3.txt release_notes/CHANGES_v2_to_v3_validation.txt \
   release_notes/v2_only_sample.csv release_notes/superseded_20261208/ && \
ls release_v3/changes/v2_to_v3 release_notes/superseded_20261208
```

Expected: 5 files in `changes/v2_to_v3/`, 7 in `superseded_20261208/`.

**Step 3: one pair file per relation, with the release header.** `release_v3/triples_*.csv` held the same pairs as the dataset files but the header `drug,disease`; the descriptor names the release files `triples_*.csv` with columns `drug:code`, `disease:code`.

```bash
cd ~/pharmalink-kg
for r in indicated contraindicated; do
  diff <(tail -n +2 release_v3/triples_$r.csv | tr -d '\r' | sort) \
       <(tail -n +2 standalone/input/dataset/$r.csv | tr -d '\r' | sort) > /dev/null \
    && echo "$r: same pairs" || echo "$r: pairs differ"
done
cp standalone/input/dataset/indicated.csv       release_v3/triples_indicated.csv
cp standalone/input/dataset/contraindicated.csv release_v3/triples_contraindicated.csv
head -1 release_v3/triples_*.csv     # both: drug:code,disease:code
```

Result on 12 Dec: same pairs for both relations; headers now `drug:code,disease:code`.

## Filling release\_v3

Each release file is copied once from its working copy and given the name in the descriptor's file table (Data Records) and in `NAMES` of `verify_release.py`.

| Release name in `release_v3/` | Source | Lines expected (with header) |
| --- | --- | --- |
| `triples_indicated.csv` | `standalone/input/dataset/indicated.csv` | 3,956 |
| `triples_contraindicated.csv` | `standalone/input/dataset/contraindicated.csv` | 3,162 |
| `provenance_indicated.csv` | `standalone/input/dataset/indicated_provenance.csv` | 25,487 |
| `provenance_contraindicated.csv` | `standalone/input/dataset/contraindicated_provenance.csv` | 17,894 |
| `drugs.csv` | `standalone/input/dataset/drugs.csv` | 998 |
| `diseases.csv` | `standalone/input/dataset/diseases.csv` | 1,147 |
| `triples_drug_similarity.csv` | `standalone/input/dataset/drug_similar.csv` | 2,051 |
| `triples_disease_similarity.csv` | `standalone/input/dataset/disease_similar.csv` | 801 |
| `drug_similar.meta.json`, `disease_similar.meta.json` | `standalone/input/dataset/` | — |
| `vetoed_pairs.csv` | `~/MedJsonify/database/output/veto/vetoed_pairs.csv` | 168 |
| `splits/seed_{1..5}/k5/` | `standalone/folds_work/out/splits/` | 50 files |
| `unified_records.json.zip` | `~/MedJsonify/jsonify/output/xml_files/` | 5,688 records |

Not uploaded: `drugbank_vocabulary.csv` (DrugBank licence forbids redistribution), `ontologies/`, `step1_run_info.txt`, the dataset folder's own `SHA256SUMS`, `vetoed_pairs_sample.csv` (audit material, copy in `release_notes/`).

**Step 1: the dataset copies must equal the MedJsonify export.**

```bash
cd ~/pharmalink-kg
for f in indicated.csv contraindicated.csv indicated_provenance.csv contraindicated_provenance.csv drugs.csv diseases.csv; do
  cmp -s ~/MedJsonify/database/output/$f standalone/input/dataset/$f && echo "$f: same" || echo "$f: DIFFERENT"
done
```

Any DIFFERENT: stop; the likely cause is an older `drugs.csv` or `diseases.csv` from before the 10 Dec name fix.

**Step 2: copy under the release names.**

```bash
cd ~/pharmalink-kg
D=standalone/input/dataset; M=~/MedJsonify/database/output; R=release_v3
cp $D/indicated_provenance.csv        $R/provenance_indicated.csv
cp $D/contraindicated_provenance.csv  $R/provenance_contraindicated.csv
cp $D/drugs.csv $D/diseases.csv       $R/
cp $D/drug_similar.csv                $R/triples_drug_similarity.csv
cp $D/disease_similar.csv             $R/triples_disease_similarity.csv
cp $D/drug_similar.meta.json $D/disease_similar.meta.json $R/
cp $M/veto/vetoed_pairs.csv           $R/
cp -r standalone/folds_work/out/splits $R/
wc -l $R/*.csv; ls $R/splits/seed_1/*
```

**Step 3: the JSON records of the 5,688 labels.**

```bash
ls ~/MedJsonify/jsonify/output/xml_files | wc -l        # expect 5,688
cd ~/MedJsonify/jsonify/output && python3 -m zipfile -c ~/pharmalink-kg/release_v3/unified_records.json.zip xml_files/ && cd ~/pharmalink-kg
```

A count other than 5,688 means the folder also holds other records: check before zipping.

Open question: the descriptor says "File names follow version 2", but version 2 named the similarity files `triples_drug_similar.csv` and `triples_disease_similar.csv`. Keep the new names and change that sentence, or rename the files and the table back.

## Release checks: verify\_release.py and make\_manifest.py

`make_manifest.py` runs first because it writes `SHA256SUMS`; `verify_release.py` then checks every file against it. Run both again after any change in `release_v3/`, in the same order.

`verify_release.py` (updated 12 Dec, project copy `claude/verify_release.py`) now fails when one content is present under two names (for example `triples_indicated.csv` + `indicated.csv`) or only under its working name (for example `indicated_provenance.csv` instead of `provenance_indicated.csv`). Before, it read the first name found and ignored the other copy, which `make_manifest.py` still listed and checksummed. Tested on three small folders: duplicate, not renamed, correct.

**Step 1: on the Mac, put the current tools on the server and commit them.**

```bash
# in the folder with the downloaded files
scp verify_release.py make_manifest.py mpato@<server>:~/pharmalink-kg/tools/

# in the pharmalink-kg repository on the Mac (copy the same two files into tools/ first)
git status --short
git add tools/verify_release.py tools/make_manifest.py      # plus any other tool listed by git status
git commit -m "tools: release checks (file names), manifest with --commit"
git push
git rev-parse HEAD | tee /dev/tty | wc -c                   # the hash, then 41 (40 characters + newline)
```

**Step 2: on the server, manifest then checks.** Replace `PASTE_40_CHARACTERS` with the hash from step 1, without `<` or `>`.

```bash
cd ~/pharmalink-kg
bash tools/run.sh make_manifest.py --release-dir release_v3 --version 3 \
    --medjsonify /home/mpato/MedJsonify --pharmalink /home/mpato/pharmalink-kg \
    --commit medjsonify=d146220b89579602edd033442f9c420e4f3a89ab \
    --commit pharmalink=PASTE_40_CHARACTERS
bash tools/run.sh verify_release.py release_v3
```

Expected: `ALL CHECKS PASSED`; the report is also in `release_v3/verify_report.txt`. That report is written after the manifest, so it is not in `SHA256SUMS`; the checksum check covers only listed files.

## Seed queues: k = 3 runs and stopping a queue safely

The k = 3 runs for PharmaLinkDB and MeDIC finished on 12 Dec at 14:33 (all 10 with `exit=0`). The queue then went on to PharmacotherapyDB, was stopped at 14:34, and the reference folder was restored. PharmacotherapyDB and Hetionet at k = 3 are rerun on GPU 0 next.

| Run (k = 3, 1,200 epochs) | Time per seed | Status (12 Dec 14:47) |
| --- | --- | --- |
| PharmaLinkDB, seeds 1–5 | 2 h 20 min – 2 h 25 min | done (11 Dec 08:41–20:31) |
| MeDIC, seeds 1–5 | 3 h 31 min – 3 h 36 min | done (11 Dec 20:31 – 12 Dec 14:33) |
| PharmacotherapyDB, seeds 1–5 | about 1 h 25 min | to run (about 7 h) |
| Hetionet, seeds 1–5 | about 2 h 50 min | to run (about 14 h; 3 seeds about 8.5 h) |

How `run_seeds.sh` protects the reference results: a run with a different k, number of epochs or `RUN_LABEL` moves the reference folder aside as `<folder>.hold`, writes into `<folder>`, then renames that to `<folder>_k<k>_ep<epochs>` and puts the reference back. At start-up it also "restores" any `.hold` it finds, assuming a dead queue left it. Consequences: never start a second `run_seeds.sh` while one runs, never edit `run_seeds.sh` while a queue reads it, and always set `DATASETS` (the default runs all four datasets).

**Check whether a queue runs and which settings it has.**

```bash
cd ~/pharmalink-kg
tail -3 logs/run_seeds.log
pgrep -af run_seeds.sh || echo "no queue"
sudo cat /proc/$(pgrep -of run_seeds.sh)/environ | tr '\0' '\n' | grep -E '^(DATASETS|CVK|EPOCHS|SEEDS)='
sudo docker ps --format '{{.ID}}  {{.Image}}  {{.Status}}'
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv
```

**Stop a queue (script first, then the container).** Killing the script first runs its restore step.

```bash
cd ~/pharmalink-kg
sudo pkill -f run_seeds.sh
sudo docker ps --format '{{.ID}}  {{.Image}}  {{.Names}}'
sudo docker stop <ID of the pharmalink-kg container>
tail -3 logs/run_seeds.log            # "restored standalone/output/..."
ls -d standalone/output/*.hold standalone/output/benchmark/*.hold 2>/dev/null || echo "no .hold folders"
```

The stopped run is kept as `<folder>_k3_ep1200.partial_<time>`; delete it after the rerun.

**Start the k = 3 queue for PharmacotherapyDB and Hetionet (GPU 0 is the default).**

```bash
cd ~/pharmalink-kg
sudo -v
sudo bash -c 'CVK=3 DATASETS="pharmacotherapydb hetionet" nohup bash standalone/run_seeds.sh >> logs/run_seeds.log 2>&1 &'
```

Shorter alternative (plan allows 2–3 Hetionet seeds): `CVK=3 SEEDS="1 2 3" DATASETS=hetionet` after the PharmacotherapyDB queue. A queue that dies can be started again with the same command: finished runs are skipped.

## Epoch sweep and GPU choice

The epoch sweep runs after the k = 3 queue writes `all done`, on GPU 0, with k = 5 and seed 1 only: PharmaLinkDB, all five models, 300, 600 and 2,400 epochs (1,200 is the reference). It is a sensitivity analysis of the training budget, not tuning: epochs were not chosen on a validation set, so 1,200 stays the budget for every model.

Why k = 5 and not the k with the best results: k is part of the evaluation protocol, and picking it by test scores is selection on the test set. With k = 5 the sweep is compared directly with the spread of the five k = 5 reference seeds and with the earlier Figure 7 sweep, which was also at k = 5. Add seeds only if the model ordering changes at some budget (`bib_case_study_plan.md`, decided 8 Dec).

**Start the sweep (one queue, three budgets in turn).**

```bash
cd ~/pharmalink-kg
tail -2 logs/run_seeds.log            # last line must be "all done"; no queue running
sudo -v
sudo bash -c 'nohup bash -c "for E in 300 600 2400; do SEEDS=1 EPOCHS=\$E DATASETS=pharmalinkdb bash standalone/run_seeds.sh; done" >> logs/run_seeds.log 2>&1 &'
```

Output folders: `standalone/output/dataset_seed1_k5_ep300/`, `…_ep600/`, `…_ep2400/`; the reference `dataset_seed1/` is untouched. Expected time about 1 h, 2 h and 7 h (about 10 h in all).

**GPU choice.** The server has one Tesla P4 (GPU 0) and eight Tesla M10 (GPUs 1–8). All reference and k = 3 runs used GPU 0, so the sweep and the remaining k = 3 runs stay on GPU 0. A run on an M10 would mix a GPU-model effect into the comparison, the M10 is much slower, and the image (PyTorch for CUDA 13.0) may not support it. Two queues side by side also need a copy of `run_seeds.sh` without the start-up `.hold` restore, which is not needed if everything runs in turn on GPU 0.

**Optional: check whether an M10 works with the image** (only for the environment check, plan 3c: seed 1, PharmaLinkDB, 1,200 epochs on an M10 against the P4 run, reported as its own condition).

```bash
sudo docker run --rm --gpus '"device=1"' --entrypoint python3 pharmalink-kg:latest -c \
  "import torch; print(torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0), torch.cuda.get_arch_list()); print(torch.ones(1).cuda() + 1)"
```

The M10 is usable only if the last line prints a tensor and capability `(5, 2)` is covered by the arch list.

## Errors found and how they were solved

Eleven problems came up on 12 Dec; all have a fix in place or a command above.

| # | Error or finding | Cause | Fix |
| --- | --- | --- | --- |
| 1 | Zenodo record of MedJsonify 3.2.0 described only as "Pipeline version used to build PharmaLinkDB v3" | GitHub release notes were one line | Full description in `claude/ZENODO_MEDJSONIFY_3.2.0_DESCRIPTION.md`; paste via Edit → Description |
| 2 | Same pair lists in `release_notes/` and `release_v3/changes/v2_to_v3/` | 8 Dec `changes_v2_v3.py` output kept after `make_changelog.py` replaced it | Moved to `release_notes/superseded_20261208/` |
| 3 | `pairs_only_v2.csv` 1,714 lines vs `pairs_only_old.csv` 1,482 | 8 Dec file kept the 232 version 2 pairs with DOID:4 | Only the `release_v3/` file is released |
| 4 | `v2_only_sample.csv` missing from `changes/v2_to_v3/`, though `notes_v3.txt` cites that path | Never copied | Copied into `release_v3/changes/v2_to_v3/` |
| 5 | `cmp`: `triples_*.csv` and dataset files "differ: byte 5, line 1" | Same pairs, header `drug,disease` vs `drug:code,disease:code` | Release files rewritten from the dataset files with the descriptor's header |
| 6 | `verify_release.py` passed a folder with one content under two names | `find()` took the first name found and ignored the other | New check: FAIL for duplicates and for working names; tested |
| 7 | `bash: syntax error near unexpected token 'newline'` | Placeholder `<hash from step 2>` pasted literally; bash reads `<` as a redirection | Paste the hash itself, no `<` or `>` |
| 8 | `make_manifest.py: error: unrecognized arguments: --commit …` | Server copy older than the 8 Dec version with `--commit` | Current `make_manifest.py` copied to the server with `scp` |
| 9 | PharmaLink-KG hash `9d57fc50e8255a1aa0164e373f2d25c3385b55c` | 39 characters: one lost when copying | Take it again with `git rev-parse HEAD \| tee /dev/tty \| wc -c` (expect 41) |
| 10 | k = 3 queue went on to PharmacotherapyDB after MeDIC | Queue started without a limiting `DATASETS` | Stopped script, then container; reference folder restored; rerun with `DATASETS` set |
| 11 | Plan to run the epoch sweep on another GPU in parallel | Second queue would restore the first queue's `.hold` folder; GPUs 1–8 are Tesla M10, not the P4 of the reference runs | All runs in turn on GPU 0; M10 only for an optional environment check |
