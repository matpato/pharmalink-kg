#!/usr/bin/env python3
# --- Run on the server (inside Docker, from ~/pharmalink-kg) ---
#   bash tools/run.sh patch_fold_export.py standalone/folds_work/kge/kge_recommender.py
#     (done for v3: the patch is now in kge/kge_recommender.py)
# (tools/run.sh runs the script in the pharmalink-kg image as your user; see tools/README.md)
# --- end ---
"""Add the fold export to a COPY of kge_recommender.py (9 Dec 2026).

The seed queue reads kge/ at the start of every run, so the repository file must not change
until `all done`. This patches a copy (standalone/folds_work/kge/kge_recommender.py) that is
mounted over the image's kge folder only for the 1-epoch fold runs.

  - inserts _export_folds just before `def cross_validate(` (skipped if already there);
  - removes the '#' from the commented call `# _export_folds(...)`;
  - refuses to touch <repo>/kge/kge_recommender.py.
The export is opt-in (PHARMALINK_SPLITS_DIR) and changes no result.

Usage: python3 patch_fold_export.py standalone/folds_work/kge/kge_recommender.py
"""
import re
import sys
from pathlib import Path

FUNC = '''def _export_folds(folds, tf, k, random_seed):
    """v3.1 (Dec 2026): write each fold as head,relation,tail CSV files with the original
    identifiers, only when PHARMALINK_SPLITS_DIR is set. Changes no result."""
    base = os.environ.get("PHARMALINK_SPLITS_DIR")
    if not base:
        return
    out = Path(base) / f"seed_{random_seed}" / f"k{k}"
    out.mkdir(parents=True, exist_ok=True)
    ent, rel = tf.entity_id_to_label, tf.relation_id_to_label
    for i, (train_tf, test_tf) in enumerate(folds):
        for name, part in (("train", train_tf), ("test", test_tf)):
            path = out / f"fold_{i}_{name}.csv"
            if path.exists():            # folds are shared by all models of a run: write once
                continue
            with open(path, "w", newline="", encoding="utf-8") as f:
                w = _csv.writer(f, lineterminator="\\n")
                w.writerow(["head", "relation", "tail"])
                w.writerows((ent[h], rel[r], ent[t]) for h, r, t in part.mapped_triples.tolist())
    print(f"Folds written to {out}")


'''

p = Path(sys.argv[1]).resolve()
if (p.parent.parent / "standalone").is_dir():
    sys.exit(f"STOP: {p} is the repository file read by the seed queue. Patch a copy.")
s = p.read_text(encoding="utf-8")

for need, pat in (("import csv as _csv", r"^import csv as _csv\b"), ("import os", r"^import os\b|^import .*\bos\b"),
                  ("Path", r"^from pathlib import .*\bPath\b")):
    if not re.search(pat, s, re.M):
        sys.exit(f"STOP: '{need}' not found at module level; the function needs it.")

if "def _export_folds(" not in s:
    if s.count("def cross_validate(") != 1:
        sys.exit(f"STOP: expected one 'def cross_validate(', found {s.count('def cross_validate(')}")
    s = s.replace("def cross_validate(", FUNC + "def cross_validate(", 1)
    print("inserted _export_folds before cross_validate")
else:
    print("_export_folds already defined")

calls = re.findall(r"^[ \t]*#[ \t]*_export_folds\(.*\)[ \t]*$", s, re.M)
active = re.findall(r"^[ \t]*_export_folds\(.*\)[ \t]*$", s, re.M)
if len(calls) == 1:
    s = re.sub(r"^([ \t]*)#[ \t]*(_export_folds\(.*\))[ \t]*$", r"\1\2", s, count=1, flags=re.M)
    print("uncommented:", calls[0].strip())
elif len(active) >= 1:
    print("call already active:", active[0].strip())
else:
    sys.exit(f"STOP: found {len(calls)} commented and {len(active)} active calls to _export_folds")

p.write_text(s, encoding="utf-8")
print("patched", p)