#!/usr/bin/env python3
# --- Run on the server (inside Docker, from ~/pharmalink-kg) ---
#   (runs on the Mac: python3 tools/add_run_header.py tools)
# (tools/run.sh runs the script in the pharmalink-kg image as your user; see tools/README.md)
# --- end ---
"""Put a 'how to run on the server' block at the top of every script in pharmalink-kg/tools/ (12 Dec 2026).

Run once on the Mac, in the repository (plain python3 is fine there):
    python3 tools/add_run_header.py tools
It inserts, right after the first line (#!/usr/bin/env python3), a comment block with the Docker command
(through tools/run.sh). Nothing else in the files changes. Running it again replaces the block (no duplicates).
Then: git diff tools/  ->  git add tools/*.py  ->  commit  ->  scp the files to the server.
"""
import sys
from pathlib import Path

START = "# --- Run on the server (inside Docker, from ~/pharmalink-kg) ---"
END = "# --- end ---"
EX = {
    "audit_sample.py": [
        "bash tools/run.sh audit_sample.py sample --export /home/mpato/MedJsonify/database/output \\",
        "    --records /home/mpato/MedJsonify/jsonify/output/xml_files --per-relation 100 --double 50 \\",
        "    --seed 20261210 --out release_notes/audit",
        "bash tools/run.sh audit_sample.py score --dir release_notes/audit"],
    "assemble_results.py": [
        "python3 tools/assemble_results.py                 # report only",
        "python3 tools/assemble_results.py --write"],
    "build_triples_all.py": [
        "python3 tools/build_triples_all.py --release release_v3 --report-only"],    
    "check_folds.py": [
        "bash tools/run.sh check_folds.py standalone/folds_work/out/splits standalone/input/dataset"],
    "check_specific.py": [
        "bash tools/run.sh check_specific.py release_notes/v2_only_sample.csv /home/mpato/MedJsonify/database/output"],
    "count_spl_sections.py": [
        "bash tools/run.sh count_spl_sections.py /home/mpato/MedJsonify/jsonify/input/xml_files \\",
        "    --csv release_notes/spl_sections.csv"],
    "descriptor_counts.py": [
        "bash tools/run.sh descriptor_counts.py --export /home/mpato/MedJsonify/database/output \\",
        "    --export-old /home/mpato/MedJsonify/database/output_20261205 \\",
        "    --benchmark medic --benchmark-dir standalone/input/benchmark/medic"],
    "descriptor_stats.py": [
        "bash tools/run.sh descriptor_stats.py similarity --dataset standalone/input/dataset",
        "bash tools/run.sh descriptor_stats.py distmult --output standalone/output --threshold 0.2",
        "bash tools/run.sh descriptor_stats.py v2sample --pairs release_notes/pairs_only_v2.csv \\",
        "    --export /home/mpato/MedJsonify/database/output \\",
        "    --records /home/mpato/MedJsonify/jsonify/output/xml_files --n 20 --out release_notes/v2_only_sample.csv"],
    "make_changelog.py": [
        "O=standalone/ontologies",
        "bash tools/run.sh make_changelog.py --date YYYY-MM-DD --old-label 2 --new-label 3 \\",
        "    --old-indicated v2/triples_indicated.csv --old-contraindicated v2/triples_contraindicated.csv \\",
        "    --old-drug-sim v2/triples_drug_similar.csv --old-disease-sim v2/triples_disease_similar.csv \\",
        "    --new-dir standalone/input/dataset \\",
        "    --do $O/doid_v2026-06-30.owl --ordo $O/ORDO_en_4.9.owl --hp $O/hp_v2026-06-23.owl \\",
        "    --changes release_notes/changes_v3.txt --notes release_notes/notes_v3.txt \\",
        "    --pairs-dir release_v3/changes/v2_to_v3 --changelog release_v3/CHANGELOG.txt"],
    "make_manifest.py": [
        "bash tools/run.sh make_manifest.py --release-dir release_v3 --version 3 \\",
        "    --medjsonify /home/mpato/MedJsonify --pharmalink /home/mpato/pharmalink-kg \\",
        "    --commit medjsonify=d146220b89579602edd033442f9c420e4f3a89ab --commit pharmalink=<commit of the release tag>",
        "  (no git in the image: give the commits with --commit)"],
    "medic_overlap_v3.py": [
        "bash tools/run.sh medic_overlap_v3.py --ours standalone/input/dataset \\",
        "    --medic standalone/input/benchmark/medic --out release_notes/medic_overlap_v3 \\",
        "    --mondo-owl standalone/ontologies/mondo_v2026-06-02.owl"],
    "patch_fold_export.py": [
        "bash tools/run.sh patch_fold_export.py standalone/folds_work/kge/kge_recommender.py",
        "  (done for v3: the patch is now in kge/kge_recommender.py)"],
    "results_table.py": [
        "bash tools/run.sh results_table.py --output-root standalone/output --out release_notes/results_v3.csv"],
    "verify_release.py": [
        "bash tools/run.sh verify_release.py release_v3"],
    "add_run_header.py": [
        "(runs on the Mac: python3 tools/add_run_header.py tools)"],
}


def block(name):
    lines = EX.get(name, [f"bash tools/run.sh {name} --help"])
    return "\n".join([START, *[f"#   {l}" for l in lines],
                      "# (tools/run.sh runs the script in the pharmalink-kg image as your user; see tools/README.md)",
                      END]) + "\n"


def main():
    folder = Path(sys.argv[1] if len(sys.argv) > 1 else "tools")
    for p in sorted(folder.glob("*.py")):
        lines = p.read_text(encoding="utf-8").splitlines(keepends=True)
        head = lines[:1] if lines and lines[0].startswith("#!") else []
        body = lines[len(head):]
        # an earlier block is recognised only as whole lines at the top of the file
        # (this script holds the same markers as strings, further down)
        if body and body[0].rstrip("\r\n") == START:
            ends = [i for i, l in enumerate(body) if l.rstrip("\r\n") == END]
            if ends:
                body = body[ends[0] + 1:]
        p.write_text("".join(head) + block(p.name) + "".join(body), encoding="utf-8")
        print("header:", p.name)


if __name__ == "__main__":
    main()