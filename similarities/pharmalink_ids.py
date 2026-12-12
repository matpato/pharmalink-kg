"""Shared identifier and exclusion rules for PharmaLinkDB (version 3 onwards).

Used by prepare_v3_inputs.py, drugs_similarity.py, disease_similarity.py and
kge_recommender.py, so that every step applies the same rules.

Identifiers
    Every identifier is written as a CURIE with a colon:
        drugbank:DB00002   pubchem.compound:4091   CHEBI:15365
        DOID:9352          Orphanet:377788         HP:0001681   MONDO:0005015
    to_curie() converts the older forms (DB00002, PUBCHEM_4091, CHEBI_15365,
    DOID_9352, Orphanet_377788, ORPHA:377788, OBO/ORDO IRIs) and is idempotent.

Exclusion rules (need the pinned ontology files; see DiseaseRules)
    1. Ontology roots and their direct children are too generic to be a
       disease: DOID:4 and the classes directly below it (e.g. DOID:225
       'syndrome'); ORDO's 'clinical entity' class and the classes directly
       below it (e.g. Orphanet:377788 'Disease', Orphanet:557493 'Disorder').
    2. An Orphanet term is kept only if it descends from ORDO's
       'clinical entity' class; genes and other non-disease classes are
       removed (e.g. Orphanet:121311 'epidermal growth factor receptor').
    The rules are computed from the ontology files, so new generic terms or
    new genes in later versions are caught without editing any list.
"""
from __future__ import annotations

import re
from pathlib import Path

# --------------------------------------------------------------------------- #
# Identifiers
# --------------------------------------------------------------------------- #

_OBO_PREFIXES = {"DOID", "HPO", "MONDO", "CHEBI"}


def to_curie(x) -> str:
    """Return the canonical CURIE for an identifier; unknown forms unchanged."""
    s = str(x).strip()
    if not s:
        return s
    m = re.match(r"^https?://www\.orpha\.net/ORDO/Orphanet_(\d+)$", s)
    if m:
        return f"Orphanet:{m.group(1)}"
    m = re.match(r"^https?://purl\.obolibrary\.org/obo/([A-Za-z]+)_(\d+)$", s)
    if m and m.group(1).upper() in _OBO_PREFIXES:
        return f"{m.group(1).upper()}:{m.group(2)}"
    m = re.match(r"^(?:drugbank[:_])?(DB\d+)$", s, re.I)
    if m:
        return f"drugbank:{m.group(1).upper()}"
    m = re.match(r"^(?:pubchem\.compound|pubchem|CID)[:_](\d+)$", s, re.I)
    if m:
        return f"pubchem.compound:{m.group(1)}"
    m = re.match(r"^(?:Orphanet|ORPHA)[:_](\d+)$", s, re.I)
    if m:
        return f"Orphanet:{m.group(1)}"
    m = re.match(r"^([A-Za-z]+)[:_](\d+)$", s)
    if m and m.group(1).upper() in _OBO_PREFIXES:
        return f"{m.group(1).upper()}:{m.group(2)}"
    return s


def parse_drug(x) -> tuple[str | None, str]:
    """('drugbank', 'DB00002') | ('pubchem', '4091') | ('chebi', '15365') | (None, x)."""
    c = to_curie(x)
    if c.startswith("drugbank:"):
        return "drugbank", c.split(":", 1)[1]
    if c.startswith("pubchem.compound:"):
        return "pubchem", c.split(":", 1)[1]
    if c.startswith("CHEBI:"):
        return "chebi", c.split(":", 1)[1]
    return None, c


def prefix(x) -> str:
    c = to_curie(x)
    return c.split(":", 1)[0] if ":" in c else "(none)"


# --------------------------------------------------------------------------- #
# Static safety net for code that cannot open the ontologies (the KGE loader)
# --------------------------------------------------------------------------- #

# Known generic terms. The authoritative list for a release is written by
# prepare_v3_inputs.py to excluded_terms.tsv; load_excluded_terms() adds it.
STATIC_EXCLUDED = {
    "DOID:4", "DOID:225",
    "Orphanet:377788", "Orphanet:377789", "Orphanet:377790",
    "Orphanet:377791", "Orphanet:377792", "Orphanet:377793",
    "Orphanet:557493",
}


def load_excluded_terms(path: str | Path | None = None) -> set[str]:
    """STATIC_EXCLUDED plus the first column of excluded_terms.tsv, if given."""
    terms = set(STATIC_EXCLUDED)
    if path and Path(path).exists():
        for line in Path(path).read_text(encoding="utf-8").splitlines()[1:]:
            if line.strip():
                terms.add(to_curie(line.split("\t", 1)[0]))
    return terms


# --------------------------------------------------------------------------- #
# Ontology-based rules
# --------------------------------------------------------------------------- #

def _sha256(path) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_ontology(path: str | Path):
    """Load a pinned local ontology file. Never downloads."""
    import pronto
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(
            f"{p} not found. Download one ontology release, keep the file, and "
            "pass its path; live downloads are not allowed (see the audit).")
    return pronto.Ontology(str(p))


def ontology_metadata(onto, path) -> dict:
    md = onto.metadata
    return {
        "file": str(path),
        "sha256": _sha256(path),
        "data_version": getattr(md, "data_version", None),
        "ontology": getattr(md, "ontology", None),
    }


def ontology_key(onto, curie: str) -> str | None:
    """Key under which pronto stores the term (CURIE or IRI), or None."""
    c = to_curie(curie)
    cands = [c]
    if ":" in c:
        pfx, local = c.split(":", 1)
        if pfx == "Orphanet":
            cands += [f"http://www.orpha.net/ORDO/Orphanet_{local}", f"Orphanet_{local}"]
        else:
            cands += [f"http://purl.obolibrary.org/obo/{pfx}_{local}", f"{pfx}_{local}"]
    for k in cands:
        if k in onto:
            return k
    return None


def _find_by_name(onto, name: str) -> str | None:
    hits = [t.id for t in onto.terms() if (t.name or "").strip().lower() == name.lower()]
    return hits[0] if len(hits) == 1 else (sorted(hits)[0] if hits else None)


def _root_and_children(onto, root_key: str) -> set[str]:
    root = onto[root_key]
    return {root.id} | {t.id for t in root.subclasses(distance=1, with_self=False)}


class DiseaseRules:
    """Exclusion rules computed from pinned DO and ORDO files.

    status(curie) returns one of:
      'ok'            keep
      'generic'       root or direct child of a root (rule 1)
      'not_disease'   Orphanet term outside 'clinical entity' (rule 2)
      'not_found'     identifier absent from the given ontology release
      'no_ontology'   prefix whose ontology was not loaded (e.g. HP, MONDO)
    """

    def __init__(self, do_file=None, ordo_file=None, ordo_root=None, do_root="DOID:4"):
        self.meta = {}
        self.do = self.ordo = None
        self.do_generic: set[str] = set()
        self.ordo_generic: set[str] = set()
        self.ordo_root_key = None
        if do_file:
            self.do = load_ontology(do_file)
            self.meta["DO"] = ontology_metadata(self.do, do_file)
            k = ontology_key(self.do, do_root)
            if k is None:
                raise ValueError(f"DO root {do_root} not found in {do_file}")
            self.do_generic = _root_and_children(self.do, k)
        if ordo_file:
            self.ordo = load_ontology(ordo_file)
            self.meta["ORDO"] = ontology_metadata(self.ordo, ordo_file)
            if ordo_root:
                self.ordo_root_key = ontology_key(self.ordo, ordo_root) or (
                    ordo_root if ordo_root in self.ordo else None)
            else:
                self.ordo_root_key = _find_by_name(self.ordo, "clinical entity")
            if self.ordo_root_key is None:
                raise ValueError(
                    "Could not find ORDO's 'clinical entity' class. Look it up in the "
                    "ORDO file and pass it with --ordo-root.")
            self.ordo_generic = _root_and_children(self.ordo, self.ordo_root_key)
        self._cache: dict[str, str] = {}

    # keys (ontology form) to remove from ancestor sets in disease_similarity
    @property
    def generic_keys(self) -> set[str]:
        return self.do_generic | self.ordo_generic

    def generic_curies(self) -> list[tuple[str, str]]:
        out = []
        for onto, keys in ((self.do, self.do_generic), (self.ordo, self.ordo_generic)):
            for k in sorted(keys):
                out.append((to_curie(k), onto[k].name or ""))
        return out

    def status(self, curie: str) -> str:
        c = to_curie(curie)
        if c in self._cache:
            return self._cache[c]
        pfx = prefix(c)
        if pfx == "DOID" and self.do is not None:
            k = ontology_key(self.do, c)
            s = "not_found" if k is None else ("generic" if k in self.do_generic else "ok")
        elif pfx == "Orphanet" and self.ordo is not None:
            k = ontology_key(self.ordo, c)
            if k is None:
                s = "not_found"
            elif k in self.ordo_generic:
                s = "generic"
            else:
                anc = {t.id for t in self.ordo[k].superclasses(with_self=False)}
                s = "ok" if self.ordo_root_key in anc else "not_disease"
        else:
            s = "no_ontology"
        self._cache[c] = s
        return s

    def name(self, curie: str) -> str:
        c = to_curie(curie)
        for onto in (self.do, self.ordo):
            if onto is not None:
                k = ontology_key(onto, c)
                if k is not None:
                    return onto[k].name or ""
        return ""

# v3 (Dec 2026): write output IDs in the form used by the input clinical files, so every
# file of a release names a drug or disease the same way (DB00182 vs drugbank:DB00182,
# Orphanet_537 vs Orphanet:537, DOID_9352 vs DOID:9352).
def id_forms(*csv_paths) -> dict:
    """to_curie(id) -> the id as written in the given CSV files (first two columns)."""
    import csv
    forms = {}
    for p in csv_paths:
        if not p:
            continue
        with open(p, encoding="utf-8") as f:
            for row in csv.reader(f):
                for x in row[:2]:
                    x = x.strip()
                    if x:
                        forms.setdefault(to_curie(x), x)
    return forms


def in_input_form(x, forms: dict) -> str:
    """The id as written in the input files; unchanged if it does not occur there."""
    return forms.get(to_curie(x), x)