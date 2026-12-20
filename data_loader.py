"""
data_loader.py
==============
Loads and cleans the ESCO (European Skills, Competences, Qualifications and
Occupations) CSV dataset files and exposes structured Python objects used by
the rest of the SkillMatch AI pipeline.

ESCO files used
---------------
- occupations_en.csv   : occupation concepts with ISCO group codes
- skills_en.csv        : skill/competence concepts
- occupationSkillRelations_en.csv : which skills belong to which occupation
- skillSkillRelations_en.csv      : skill–skill hierarchy / broader–narrower
"""

import csv
import difflib
import os
import re
from typing import Dict, List, Optional, Tuple

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
_HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(_HERE, "data")

OCCUPATIONS_CSV = os.path.join(DATA_DIR, "occupations_en.csv")
SKILLS_CSV = os.path.join(DATA_DIR, "skills_en.csv")
OCC_SKILL_CSV = os.path.join(DATA_DIR, "occupationSkillRelations_en.csv")
SKILL_SKILL_CSV = os.path.join(DATA_DIR, "skillSkillRelations_en.csv")

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _clean(text: Optional[str]) -> str:
    """Strip whitespace and replace None / empty with empty string."""
    if not text:
        return ""
    return text.strip()


def _read_csv(path: str, encoding: str = "utf-8-sig") -> List[Dict[str, str]]:
    """Read a CSV file and return a list of row dicts."""
    rows: List[Dict[str, str]] = []
    with open(path, newline="", encoding=encoding, errors="replace") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            rows.append({k.strip(): _clean(v) for k, v in row.items()})
    return rows


def _isco_label(code: str) -> str:
    """Return a human-readable ISCO major group label for a 4-digit code."""
    if not code:
        return "Unknown"
    major = code[0] if code else "0"
    mapping = {
        "0": "Armed Forces",
        "1": "Managers",
        "2": "Professionals",
        "3": "Technicians & Associate Professionals",
        "4": "Clerical Support Workers",
        "5": "Services & Sales Workers",
        "6": "Agricultural Workers",
        "7": "Craft & Related Trades",
        "8": "Plant & Machine Operators",
        "9": "Elementary Occupations",
    }
    return mapping.get(major, f"Group {major}")


# ---------------------------------------------------------------------------
# Main loader
# ---------------------------------------------------------------------------

class ESCOData:
    """
    Container for all cleaned ESCO data with convenient lookup structures.

    Attributes
    ----------
    occupations : dict[uri -> dict]
        Occupation records with keys: uri, label, description, isco_group,
        isco_label, essential_skills, optional_skills.
    skills : dict[uri -> dict]
        Skill records with keys: uri, label, skill_type, reuse_level.
    occ_skills : dict[uri -> list[uri]]
        Maps occupation URI → list of all skill URIs (essential + optional).
    occ_essential : dict[uri -> list[uri]]
        Maps occupation URI → list of essential skill URIs only.
    skill_label_index : dict[lower_label -> uri]
        Reverse index: lowercase skill label → skill URI (for fast lookup).
    skill_relations : dict[uri -> list[uri]]
        Skill → related / broader / narrower skills.
    """

    def __init__(self) -> None:
        self.occupations: Dict[str, dict] = {}
        self.skills: Dict[str, dict] = {}
        self.occ_skills: Dict[str, List[str]] = {}
        self.occ_essential: Dict[str, List[str]] = {}
        self.skill_label_index: Dict[str, str] = {}
        self.skill_alias_index: Dict[str, str] = {}
        self._skill_alias_index_ready = False
        self.skill_relations: Dict[str, List[str]] = {}

    # ------------------------------------------------------------------
    # Loaders
    # ------------------------------------------------------------------

    def load(self) -> "ESCOData":
        """Load all CSV files and populate internal structures."""
        print("[data_loader] Loading ESCO data …")
        self._load_skills()
        self._load_occupations()
        self._load_occ_skill_relations()
        self._load_skill_skill_relations()
        print(
            f"[data_loader] Loaded {len(self.occupations)} occupations, "
            f"{len(self.skills)} skills, "
            f"{sum(len(v) for v in self.occ_skills.values())} occupation–skill links."
        )
        return self

    def _load_skills(self) -> None:
        rows = _read_csv(SKILLS_CSV)
        for row in rows:
            uri = row.get("conceptUri", "")
            label = row.get("preferredLabel", "")
            if not uri or not label:
                continue
            rec = {
                "uri": uri,
                "label": label,
                "skill_type": row.get("skillType", "skill/competence"),
                "reuse_level": row.get("reuseLevel", ""),
                "description": row.get("description", ""),
                "alt_labels": [
                    item.strip() for item in row.get("altLabels", "").splitlines()
                    if item.strip()
                ],
            }
            self.skills[uri] = rec
            self.skill_label_index[label.casefold()] = uri
        self._build_skill_alias_index(rows)

    def _build_skill_alias_index(self, rows: List[Dict[str, str]]) -> None:
        """Index only unique, label-like ESCO alternative labels."""
        candidates: Dict[str, set] = {}
        preferred = {skill.get("label", "").casefold() for skill in self.skills.values()}
        for row in rows:
            uri = row.get("conceptUri", "")
            for alias in row.get("altLabels", "").splitlines():
                alias = alias.strip()
                key = alias.casefold()
                if not alias or key in preferred or uri not in self.skills:
                    continue
                alias_tokens = set(re.findall(r"[a-z0-9]+", key))
                label = self.skills[uri]["label"].casefold()
                label_tokens = set(re.findall(r"[a-z0-9]+", label))
                # ESCO altLabels also contain descriptions and related phrases.
                # Require a shared content token or near-identical spelling.
                if not (alias_tokens & label_tokens) and difflib.SequenceMatcher(None, key, label).ratio() < 0.65:
                    continue
                candidates.setdefault(key, set()).add(uri)
        self.skill_alias_index = {
            alias: next(iter(uris)) for alias, uris in candidates.items()
            if len(uris) == 1
        }
        self._skill_alias_index_ready = True

    def _ensure_skill_alias_index(self) -> None:
        """Lazily upgrade older cached ESCOData objects without rebuilding models."""
        if getattr(self, "_skill_alias_index_ready", False):
            return
        if not hasattr(self, "skill_alias_index"):
            self.skill_alias_index = {}
        rows = _read_csv(SKILLS_CSV)
        for row in rows:
            uri = row.get("conceptUri", "")
            if uri in self.skills:
                self.skills[uri].setdefault(
                    "alt_labels",
                    [item.strip() for item in row.get("altLabels", "").splitlines() if item.strip()],
                )
        self._build_skill_alias_index(rows)
            # Index complete preferred labels only; partial words caused false
            # skill matches when CV text contained ordinary vocabulary.

    def _load_occupations(self) -> None:
        rows = _read_csv(OCCUPATIONS_CSV)
        for row in rows:
            uri = row.get("conceptUri", "")
            label = row.get("preferredLabel", "")
            if not uri or not label:
                continue
            isco = row.get("iscoGroup", "")
            rec = {
                "uri": uri,
                "label": label,
                "description": row.get("description", ""),
                "isco_group": isco,
                "isco_label": _isco_label(isco),
                "essential_skills": [],
                "optional_skills": [],
            }
            self.occupations[uri] = rec

    def _load_occ_skill_relations(self) -> None:
        rows = _read_csv(OCC_SKILL_CSV)
        for row in rows:
            occ_uri = row.get("occupationUri", "")
            skill_uri = row.get("skillUri", "")
            rel_type = row.get("relationType", "essential").lower()
            if not occ_uri or not skill_uri:
                continue
            if occ_uri not in self.occ_skills:
                self.occ_skills[occ_uri] = []
            if occ_uri not in self.occ_essential:
                self.occ_essential[occ_uri] = []
            if skill_uri not in self.occ_skills[occ_uri]:
                self.occ_skills[occ_uri].append(skill_uri)
            if rel_type == "essential":
                if skill_uri not in self.occ_essential[occ_uri]:
                    self.occ_essential[occ_uri].append(skill_uri)
            # Also populate occupation record lists
            if occ_uri in self.occupations:
                if rel_type == "essential":
                    if skill_uri not in self.occupations[occ_uri]["essential_skills"]:
                        self.occupations[occ_uri]["essential_skills"].append(skill_uri)
                else:
                    if skill_uri not in self.occupations[occ_uri]["optional_skills"]:
                        self.occupations[occ_uri]["optional_skills"].append(skill_uri)

    def _load_skill_skill_relations(self) -> None:
        if not os.path.exists(SKILL_SKILL_CSV):
            return
        rows = _read_csv(SKILL_SKILL_CSV)
        for row in rows:
            # column names vary; try common patterns
            skill_a = row.get("originalSkillUri", row.get("skillUri", ""))
            skill_b = row.get("relatedSkillUri", row.get("relatedUri", ""))
            if not skill_a or not skill_b:
                continue
            self.skill_relations.setdefault(skill_a, [])
            if skill_b not in self.skill_relations[skill_a]:
                self.skill_relations[skill_a].append(skill_b)

    # ------------------------------------------------------------------
    # Query helpers
    # ------------------------------------------------------------------

    def get_occupation(self, uri: str) -> Optional[dict]:
        return self.occupations.get(uri)

    def get_skill(self, uri: str) -> Optional[dict]:
        return self.skills.get(uri)

    def get_skills_for_occupation(
        self, occ_uri: str, essential_only: bool = False
    ) -> List[dict]:
        """Return skill records for an occupation."""
        uris = self.occ_essential.get(occ_uri, []) if essential_only else self.occ_skills.get(occ_uri, [])
        return [self.skills[u] for u in uris if u in self.skills]

    def find_skill_by_label(self, label: str) -> Optional[dict]:
        """Case-insensitive exact label lookup."""
        normalized = label.strip().casefold()
        uri = self.skill_label_index.get(normalized)
        if uri and uri in self.skills:
            skill = self.skills[uri]
            # Validate cached indexes too; older serialized data included
            # partial-word entries that are unsafe to treat as exact labels.
            if skill.get("label", "").strip().casefold() == normalized:
                return skill
        self._ensure_skill_alias_index()
        uri = self.skill_alias_index.get(normalized)
        if uri and uri in self.skills:
            return self.skills[uri]
        return None

    def occupation_list(self) -> List[dict]:
        """Sorted list of all occupation records."""
        return sorted(self.occupations.values(), key=lambda x: x["label"])

    def skill_list(self) -> List[dict]:
        """Sorted list of all skill records."""
        return sorted(self.skills.values(), key=lambda x: x["label"])

    def isco_groups(self) -> Dict[str, List[str]]:
        """Return dict mapping isco_label → list of occupation URIs."""
        groups: Dict[str, List[str]] = {}
        for uri, occ in self.occupations.items():
            lbl = occ["isco_label"]
            groups.setdefault(lbl, [])
            groups[lbl].append(uri)
        return groups

    def skill_frequency(self) -> List[Tuple[str, int]]:
        """
        Return list of (skill_label, frequency) sorted by frequency desc.
        Frequency = number of occupations that require the skill.
        """
        freq: Dict[str, int] = {}
        for uris in self.occ_skills.values():
            for u in uris:
                freq[u] = freq.get(u, 0) + 1
        result = []
        for uri, count in freq.items():
            label = self.skills[uri]["label"] if uri in self.skills else uri
            result.append((label, count))
        result.sort(key=lambda x: -x[1])
        return result

    def top_skills(self, n: int = 20) -> List[Tuple[str, int]]:
        """Top N most common skills across all occupations."""
        return self.skill_frequency()[:n]


# ---------------------------------------------------------------------------
# Module-level singleton (lazy-loaded)
# ---------------------------------------------------------------------------
_instance: Optional[ESCOData] = None


def get_data() -> ESCOData:
    """Return the module-level ESCOData singleton, loading it on first call."""
    global _instance
    if _instance is None:
        _instance = ESCOData().load()
    return _instance


if __name__ == "__main__":
    data = get_data()
    print("Occupations sample:")
    for occ in list(data.occupation_list())[:5]:
        print(f"  {occ['label']} ({occ['isco_label']}) — {len(occ['essential_skills'])} essential skills")
    print("\nTop 10 skills:")
    for label, freq in data.top_skills(10):
        print(f"  {label}: {freq}")
