Then the code that actually ran is the server's files: the last commit you pulled, plus all the edits made directly on the server since then. That includes the drugs_similarity.py 1.2 patch, the ID-form lines, the new run script, and the MedJsonify export changes. None of these are in the repository yet. That's fine, as long as they get there once, and the paper refers to that exact version.

A workflow that keeps your rule (no commits on the server):

1. Now: record what ran. These commands only read; they change nothing:

```bash
cd /home/mpato/pharmalink-kg
git rev-parse HEAD                                   # the last commit the server has
git status --short                                   # which files changed on the server
git diff > /home/mpato/pharmalink_v3_server_changes.patch

cd /home/mpato/MedJsonify
git rev-parse HEAD; git status --short
git diff > /home/mpato/medjsonify_v3.2_server_changes.patch
```

logs/uncommitted_at_seed_launch.patch from 6 Dec is the same kind of file, so the seed runs are already documented this way.

2. Bring the changes to your Mac and commit them there. Copy the patch files, plus any new files (git diff doesn't include files that aren't tracked yet, such as tools/*.py; git status lists them with ??):

```bash
# on the Mac
scp mpato@scratchy:/home/mpato/pharmalink_v3_server_changes.patch .
cd pharmalink-kg && git apply --check ../pharmalink_v3_server_changes.patch && git apply ../pharmalink_v3_server_changes.patch
scp -r mpato@scratchy:/home/mpato/pharmalink-kg/tools .
git add -A && git commit -m "v3: …" && git push
```

Do the same for MedJsonify, and tag both (v3.0.0 / v3.2.0).

3. Only after the seed queue has finished, update the server to that commit (git pull). Before then, a pull would rewrite files the running queue reads, kge/ included. The server's files then match the commit exactly, and the hash goes into seed_runs_record.md, the manifest (--commit pharmalink=<hash>) and the descriptor's Code Availability.

Run the commands in step 1 today, before anything else changes on the server. Then, whatever happens later, you have an exact record of the code that produced v3 and its seed runs.