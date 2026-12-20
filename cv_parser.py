"""
cv_parser.py
============
Extracts text from uploaded CV files (PDF or Word) then matches
the text against the ESCO skill database to identify the user's skills.

Supported formats
-----------------
- PDF  (.pdf)  â€” via PyMuPDF (fitz)
- Word (.docx) â€” via python-docx

Pipeline
--------
1. Read file bytes â†’ extract raw text
2. Clean and tokenise the text
3. Match complete ESCO skill labels with word boundaries and explicit aliases
4. Return unique skill matches with their evidence type
"""

import re
import os
from pathlib import Path
from typing import List, Dict, Optional, Tuple


# ---------------------------------------------------------------------------
# Text extraction
# ---------------------------------------------------------------------------

def extract_text_from_pdf(file_bytes: bytes) -> str:
    """Extract all text from a PDF file given its raw bytes."""
    try:
        import pymupdf as fitz  # PyMuPDF
        doc = fitz.open(stream=file_bytes, filetype="pdf")
        pages = []
        for page in doc:
            pages.append(page.get_text())
        doc.close()
        return "\n".join(pages)
    except Exception as e:
        raise RuntimeError(f"Failed to read PDF: {e}")


def extract_text_from_docx(file_bytes: bytes) -> str:
    """Extract all text from a Word (.docx) file given its raw bytes."""
    try:
        import io
        from docx import Document
        doc = Document(io.BytesIO(file_bytes))
        paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
        return "\n".join(paragraphs)
    except Exception as e:
        raise RuntimeError(f"Failed to read DOCX: {e}")


def extract_text(file_bytes: bytes, filename: str) -> str:
    """
    Detect file type from filename extension and extract text.
    Returns raw text string.
    """
    ext = Path(filename).suffix.lower()
    if ext == ".pdf":
        return extract_text_from_pdf(file_bytes)
    elif ext == ".docx":
        return extract_text_from_docx(file_bytes)
    elif ext == ".doc":
        raise RuntimeError("Legacy .doc files are not supported; save the CV as PDF or DOCX.")
    else:
        # Plain text fallback
        return file_bytes.decode("utf-8", errors="ignore")


# ---------------------------------------------------------------------------
# Text cleaning & tokenisation
# ---------------------------------------------------------------------------

def clean_text(text: str) -> str:
    """Remove special characters, extra whitespace, keep alphanumeric + spaces."""
    text = re.sub(r"[^\w\s\+\#\-\./]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def _ngrams(tokens: List[str], n: int) -> List[str]:
    """Generate n-grams from a token list as joined strings."""
    return [" ".join(tokens[i:i+n]) for i in range(len(tokens) - n + 1)]


def tokenise_cv(text: str) -> List[str]:
    """
    Tokenise CV text into single words and 2â€“4 word phrases.
    Returns a deduplicated list of candidate strings for skill matching.
    """
    cleaned = clean_text(text.lower())
    tokens  = cleaned.split()
    candidates = list(tokens)
    for n in (2, 3, 4):
        candidates.extend(_ngrams(tokens, n))
    return list(dict.fromkeys(candidates))  # deduplicate, preserve order


# ---------------------------------------------------------------------------
# Fuzzy matching helper
# ---------------------------------------------------------------------------

def _levenshtein(a: str, b: str) -> int:
    """Edit distance between two strings."""
    n, m = len(a), len(b)
    if n == 0: return m
    if m == 0: return n
    prev = list(range(m + 1))
    for i in range(1, n + 1):
        cur = [i] + [0] * m
        for j in range(1, m + 1):
            cost = 0 if a[i-1] == b[j-1] else 1
            cur[j] = min(prev[j-1] + cost, prev[j] + 1, cur[j-1] + 1)
        prev = cur
    return prev[m]


# ---------------------------------------------------------------------------
# CV Skill Extractor
# ---------------------------------------------------------------------------

class CVSkillExtractor:
    """
    Extracts complete ESCO skill labels and explicit aliases, without partial
    substring or fuzzy matching. Results include the evidence type, not a
    fabricated confidence estimate.
    """

    def __init__(self, data=None) -> None:
        """
        Parameters
        ----------
        data : ESCOData instance (loaded lazily if None)
        """
        self._data = data

    @property
    def data(self):
        if self._data is None:
            from data_loader import get_data
            self._data = get_data()
        return self._data

    def extract_from_text(self, text: str) -> List[Dict]:
        """
        Match CV text against ESCO skills.

        Returns list of dicts: {uri, label, skill_type, reuse_level, match_type}
        """
        candidates = tokenise_cv(text)
        candidate_set = set(candidates)

        matched: Dict[str, Dict] = {}  # uri â†’ best match

        # Build lookup structures
        skill_items = list(self.data.skills.items())  # [(uri, skill_dict)]

        for uri, skill in skill_items:
            label       = skill.get("label", "")
            label_lower = label.lower()

            # Exact phrase matching with word boundaries.
            # Prevent partial matches such as "ski" inside "skills".
            label_pattern = re.escape(label_lower.strip())
            label_pattern = label_pattern.replace(r"\ ", r"\s+")

            if re.search(
                rf"(?<![a-z0-9]){label_pattern}(?![a-z0-9])",
                text.lower()
            ):
                matched[uri] = {
                    "uri":         uri,
                    "label":       label,
                    "skill_type":  skill.get("skill_type", ""),
                    "reuse_level": skill.get("reuse_level", ""),
                    "match_type":  "exact",
                }


        # Explicit aliases for common CV wording.
        aliases = {
            "python": "Python (computer programming)",
            "data analysis": "perform data analysis",
        }

        skills_by_label = {
            skill.get("label", "").strip().lower(): (uri, skill)
            for uri, skill in skill_items
        }

        for alias, target_label in aliases.items():
            pattern = rf"(?<![a-z0-9]){re.escape(alias)}(?![a-z0-9])"
            if re.search(pattern, text.lower()):
                item = skills_by_label.get(target_label.lower())
                if item:
                    uri, skill = item
                    if uri not in matched:
                        matched[uri] = {
                            "uri": uri,
                            "label": skill.get("label", ""),
                            "skill_type": skill.get("skill_type", ""),
                            "reuse_level": skill.get("reuse_level", ""),
                            "match_type": "alias",
                        }

        # ESCO alternative labels are explicit source-data variants. Apply only
        # exact phrase matches from the loader's unique alias index.
        self.data._ensure_skill_alias_index()
        for candidate in candidate_set:
            uri = self.data.skill_alias_index.get(candidate.casefold())
            if uri and uri not in matched:
                skill = self.data.skills.get(uri, {})
                # Very short skill names (for example R or ski) are too
                # ambiguous to infer from a CV alias alone.
                if len(skill.get("label", "").strip()) <= 3:
                    continue
                matched[uri] = {
                    "uri": uri,
                    "label": skill.get("label", uri),
                    "skill_type": skill.get("skill_type", ""),
                    "reuse_level": skill.get("reuse_level", ""),
                    "match_type": "esco_alias",
                }

        # Exact preferred-label matches precede explicit alias matches.
        order = {"exact": 0, "alias": 1, "esco_alias": 2}
        results = sorted(matched.values(), key=lambda x: (order.get(x["match_type"], 3), -len(x["label"]), x["label"].casefold()))
        # Do not emit a shorter skill label already contained in a longer exact
        # phrase match (e.g. "computer programming" inside the Python label).
        labels = [item["label"].casefold() for item in results]
        results = [
            item for index, item in enumerate(results)
            if not any(
                len(other) > len(labels[index]) and labels[index] in other
                for other in labels
            )
        ]
        return results

    def extract_from_file(self, file_bytes: bytes, filename: str) -> Dict:
        """
        Full pipeline: file bytes â†’ text extraction â†’ skill matching.

        Returns dict with:
        - filename
        - raw_text_preview (first 500 chars)
        - matched_skills (list)
        - skill_count
        - top_skill_types (frequency breakdown)
        """
        # 1. Extract text
        raw_text = extract_text(file_bytes, filename)

        # 2. Match skills
        skills = self.extract_from_text(raw_text)

        # 3. Skill type breakdown
        type_freq: Dict[str, int] = {}
        for s in skills:
            t = s.get("skill_type", "other")
            type_freq[t] = type_freq.get(t, 0) + 1

        return {
            "filename":          filename,
            "raw_text_preview":  raw_text[:500].strip(),
            "matched_skills":    skills,
            "skill_count":       len(skills),
            "top_skill_types":   [
                {"type": k, "count": v}
                for k, v in sorted(type_freq.items(), key=lambda x: -x[1])
            ],
        }


# ---------------------------------------------------------------------------
# Module-level singleton
# ---------------------------------------------------------------------------
_extractor: Optional[CVSkillExtractor] = None


def get_cv_extractor() -> CVSkillExtractor:
    global _extractor
    if _extractor is None:
        _extractor = CVSkillExtractor()
    return _extractor


