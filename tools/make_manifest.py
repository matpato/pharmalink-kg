#!/usr/bin/env python3
# --- Run on the server (inside Docker, from ~/pharmalink-kg) ---
#   bash tools/run.sh make_manifest.py --release-dir release_v3 --version 3 \
#       --medjsonify /home/mpato/MedJsonify --pharmalink /home/mpato/pharmalink-kg \
#       --commit medjsonify=d146220b89579602edd033442f9c420e4f3a89ab --commit pharmalink=<commit of the release tag>
#     (no git in the image: give the commits with --commit)
# (tools/run.sh runs the script in the pharmalink-kg image as your user; see tools/README.md)
# --- end ---
#!/usr/bin/env python3
"""Write manifest.json and SHA256SUMS for a PharmaLinkDB release folder.

The manifest records, in one file:
  - every file of the release (path, size, SHA-256, number of data rows);
  - the inputs: DailyMed updates and their retrieval dates (from MedJsonify's jsonify.ini),
    the checksums recorded at build time (e.g. ~/v3_input_checksums.txt), the ontology
    files used by NER (NER/ontologies/data/metadata.json) and by the similarities
    (*_similar.meta.json);
  - the code: Git commit of MedJsonify and PharmaLink (and whether there were uncommitted
    changes), Docker image IDs given with --image, and the package versions from the
    environment files given with --env.

Only the standard library is used; run it on the server with the host python3.

Example:
  python3 tools/make_manifest.py --release-dir release_v3 \
      --medjsonify /home/mpato/MedJsonify --pharmalink /home/mpato/pharmalink-kg \
      --checksums /home/mpato/v3_input_checksums.txt \
      --env pharmalink=standalone/input/dataset/pharmalink_env.txt \
      --env medjsonify=/home/mpato/MedJsonify/standalone/medjsonify_v3.2_env.txt \
      --image pharmalink-kg=sha256:... --image medjsonify-standalone=sha256:... \
      --version 3
"""
import argparse
import configparser
import datetime as dt
import hashlib
import json
import subprocess
from pathlib import Path


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def data_rows(path: Path):
    """Rows without the header for CSV/TSV files, else None."""
    if path.suffix.lower() not in (".csv", ".tsv", ".txt"):
        return None
    with open(path, "rb") as f:
        lines = [l for l in f.read().splitlines() if l.strip()]
    if not lines:
        return 0
    first = lines[0].decode("utf-8", "replace")
    has_header = not any(ch.isdigit() for ch in first.split(",")[0])
    return len(lines) - (1 if has_header else 0)


def git_info(repo: Path) -> dict:
    def run(*args):
        # safe.directory: inside Docker the repository belongs to another user
        try:
            r = subprocess.run(["git", "-c", "safe.directory=*", "-C", str(repo), *args],
                               capture_output=True, text=True)
        except FileNotFoundError:          # no git in the container: use --commit
            return None
        return r.stdout.strip() if r.returncode == 0 else None
    commit = run("rev-parse", "HEAD")
    if commit is None:
        return {"path": str(repo), "commit": None}
    return {"path": str(repo), "commit": commit, "describe": run("describe", "--tags", "--always"),
            "uncommitted_changes": bool(run("status", "--porcelain"))}


def env_summary(path: Path) -> dict:
    """First line (python version) and the pinned packages of a 'python --version; pip freeze' file."""
    lines = [l.strip() for l in path.read_text(encoding="utf-8", errors="replace").splitlines() if l.strip()]
    python = next((l for l in lines if l.lower().startswith("python ")), None)
    pkgs = dict(l.split("==", 1) for l in lines if "==" in l)
    keep = ("rdkit", "rdkit-pypi", "torch", "pykeen", "pronto", "pandas", "numpy", "jsonifyer",
            "neo4j", "apache-airflow")
    return {"python": python, "packages": {k: v for k, v in pkgs.items() if k.lower() in keep},
            "file": str(path), "sha256": sha256(path)}


def read_checksums(path: Path) -> list:
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.split(None, 1)
        if len(parts) == 2 and len(parts[0]) == 64:
            out.append({"file": parts[1].strip().lstrip("*"), "sha256": parts[0]})
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--release-dir", required=True, type=Path)
    ap.add_argument("--medjsonify", type=Path)
    ap.add_argument("--pharmalink", type=Path)
    ap.add_argument("--checksums", type=Path, action="append", default=[],
                    help="sha256sum output recorded at build time (repeatable)")
    ap.add_argument("--env", action="append", default=[], help="name=path of a 'python --version; pip freeze' file")
    ap.add_argument("--image", action="append", default=[], help="name=image ID (sudo docker image inspect NAME --format '{{.Id}}')")
    ap.add_argument("--commit", action="append", default=[],
                    help="name=hash, e.g. medjsonify=$(git -C ~/MedJsonify rev-parse HEAD); overrides git")
    ap.add_argument("--version", default="3")
    ap.add_argument("--out", type=Path, help="default: RELEASE_DIR/manifest.json")
    a = ap.parse_args()
    rel = a.release_dir
    out = a.out or rel / "manifest.json"

    manifest = {
        "dataset": "PharmaLinkDB",
        "version": a.version,
        "created_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "inputs": {},
        "code": {},
        "files": [],
    }

    # DailyMed updates and retrieval dates (MedJsonify jsonify.ini, [dailymed_updates])
    if a.medjsonify:
        ini = a.medjsonify / "jsonify" / "jsonify.ini"
        if ini.exists():
            cp = configparser.ConfigParser(inline_comment_prefixes=("#", ";"))
            cp.read(ini)
            if cp.has_section("dailymed_updates"):
                manifest["inputs"]["dailymed_updates"] = {k: v.strip() for k, v in cp["dailymed_updates"].items()}
        sel = a.medjsonify / "jsonify" / "input" / "xml_files" / "selected_labels.csv"
        if sel.exists():
            manifest["inputs"]["selected_labels"] = {"file": str(sel), "sha256": sha256(sel),
                                                     "labels": data_rows(sel)}
        meta = a.medjsonify / "NER" / "ontologies" / "data" / "metadata.json"
        if meta.exists():
            manifest["inputs"]["ner_ontologies"] = json.loads(meta.read_text(encoding="utf-8"))
        for v in sorted((a.medjsonify / "NER" / "ontologies" / "data").glob("*_version.txt")):
            fields = dict(l.split("\t", 1) for l in v.read_text().splitlines() if "\t" in l)
            manifest["inputs"].setdefault("ner_ontology_versions", {})[v.stem.replace("_version", "")] = fields
        manifest["code"]["medjsonify"] = git_info(a.medjsonify)

    for c in a.checksums:
        manifest["inputs"].setdefault("recorded_checksums", []).extend(read_checksums(c))

    # ontology files used by the similarities (from the release or the dataset folder)
    for m in sorted(rel.glob("*similar*.meta.json")):
        meta = json.loads(m.read_text(encoding="utf-8"))
        manifest["inputs"].setdefault("similarity", {})[m.name] = {
            k: meta[k] for k in ("threshold", "ontologies", "version", "structure_rule", "drugbank_vocabulary")
            if k in meta}

    if a.pharmalink:
        manifest["code"]["pharmalink"] = git_info(a.pharmalink)
    for c in a.commit:
        name, h = c.split("=", 1)
        manifest["code"].setdefault(name, {})["commit"] = h
    for e in a.env:
        name, path = e.split("=", 1)
        manifest["code"].setdefault("environments", {})[name] = env_summary(Path(path))
    for i in a.image:
        name, iid = i.split("=", 1)
        manifest["code"].setdefault("images", {})[name] = iid

    # every file of the release
    sums = []
    for p in sorted(x for x in rel.rglob("*") if x.is_file() and x.name not in ("manifest.json", "SHA256SUMS")):
        digest = sha256(p)
        relp = p.relative_to(rel).as_posix()
        manifest["files"].append({"path": relp, "bytes": p.stat().st_size, "sha256": digest, "rows": data_rows(p)})
        sums.append(f"{digest}  {relp}")

    out.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (rel / "SHA256SUMS").write_text("\n".join(sums) + "\n", encoding="utf-8")
    print(f"{len(manifest['files'])} files; manifest: {out}; checksums: {rel / 'SHA256SUMS'}")
    for k in ("medjsonify", "pharmalink"):
        g = manifest["code"].get(k)
        if g and g.get("uncommitted_changes"):
            print(f"WARNING: {k} has uncommitted changes: commit before the final manifest")


if __name__ == "__main__":
    main()