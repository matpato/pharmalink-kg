#!/usr/bin/env python3
# --- Run on the server (inside Docker, from ~/pharmalink-kg) ---
#   bash tools/run.sh count_spl_sections.py /home/mpato/MedJsonify/jsonify/input/xml_files \
#       --csv release_notes/spl_sections.csv
# (tools/run.sh runs the script in the pharmalink-kg image as your user; see tools/README.md)
# --- end ---
"""Count which SPL sections (LOINC codes) the labels contain (MedJsonify, Dec 2026). Reads only.

For the precaution relation (future_relations_plan.md §2): how many labels have the PLR section
Warnings and Precautions (43685-7) and how many only the older Warnings (34071-1) / Precautions (42232-9),
plus Boxed Warning (34066-1) and Use in Specific Populations (43684-0). A section counts only as a
top-level label section or as any nested section with that code (as conversion.py extracts it).

Usage: python3 count_spl_sections.py <folder with SPL XML files, searched recursively> [--csv out.csv]
   e.g. python3 count_spl_sections.py jsonify/input/xml_files          (the selected labels of a build)
"""
import argparse
import collections
import csv
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

NS = "{urn:hl7-org:v3}"
SECTIONS = {
    "34067-9": "Indications and Usage",
    "34070-3": "Contraindications",
    "43685-7": "Warnings and Precautions (PLR)",
    "34071-1": "Warnings (older format)",
    "42232-9": "Precautions (older format)",
    "34066-1": "Boxed Warning",
    "43684-0": "Use in Specific Populations (PLR)",
    "34084-4": "Adverse Reactions",
}


def codes_in(path):
    try:
        root = ET.parse(path).getroot()
    except ET.ParseError:
        return None
    found = set()
    for sec in root.iter(f"{NS}section"):
        c = sec.find(f"{NS}code")
        if c is not None and c.get("code") in SECTIONS:
            found.add(c.get("code"))
    return found


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path)
    ap.add_argument("--csv", type=Path, help="one row per label with the codes found")
    a = ap.parse_args()
    files = sorted(a.folder.rglob("*.xml"))
    if not files:
        sys.exit(f"no XML files under {a.folder}")
    count, fmt, rows, bad = collections.Counter(), collections.Counter(), [], 0
    for f in files:
        c = codes_in(f)
        if c is None:
            bad += 1
            continue
        count.update(c)
        plr, old = "43685-7" in c, bool(c & {"34071-1", "42232-9"})
        fmt["PLR only (43685-7)" if plr and not old else "older only (34071-1/42232-9)" if old and not plr
            else "both" if plr and old else "no warnings section"] += 1
        rows.append((str(f), *[int(k in c) for k in SECTIONS]))
    n = len(files) - bad
    print(f"{n} labels ({bad} not parsable)\n")
    for k, name in SECTIONS.items():
        print(f"  {k}  {name:38} {count[k]:6}  ({100 * count[k] / max(n, 1):.1f}%)")
    print("\nWarnings format:")
    for k, v in fmt.most_common():
        print(f"  {k:32} {v:6}  ({100 * v / max(n, 1):.1f}%)")
    if a.csv:
        with open(a.csv, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["file", *SECTIONS])
            w.writerows(rows)
        print(f"\nper-label table: {a.csv}")


if __name__ == "__main__":
    main()