"""
resume_parser.py
================
Extracts skills from raw CV / résumé text using:
1. Tokenisation and cleaning
2. Exact match against the ESCO skill label index
3. Fuzzy matching using a pure-Python Levenshtein distance (no external lib)
4. n-gram phrase matching for multi-word skill names

Returns a list of matched skill records and evidence types. Similarity values
are internal matching heuristics and are not exposed as confidence scores.
"""

import re
import os
from typing import Dict, List, Optional, Tuple

from data_loader import ESCOData, get_data


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Common stop words to skip during matching
_STOP_WORDS = {
    "a", "an", "the", "and", "or", "in", "on", "at", "to", "for",
    "of", "with", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "will", "would",
    "could", "should", "may", "might", "shall", "can", "i", "my",
    "me", "we", "our", "you", "your", "it", "its", "he", "she",
    "they", "them", "their", "this", "that", "these", "those",
    "as", "by", "from", "about", "into", "through", "during",
    "experience", "work", "worked", "working", "years", "year",
    "also", "other", "various", "using", "used", "use",
}

# Section headers to remove
_SECTION_HEADERS = re.compile(
    r"(education|experience|skills|certifications|projects|summary|objective"
    r"|work history|professional|languages|references|achievements|awards"
    r"|publications|interests|hobbies)",
    re.IGNORECASE,
)

# Levenshtein distance threshold (as fraction of string length)
_FUZZY_RATIO_THRESHOLD = 0.80  # 80% similarity required


# ---------------------------------------------------------------------------
# Levenshtein distance (pure Python)
# ---------------------------------------------------------------------------

def _levenshtein(s1: str, s2: str) -> int:
    """Compute Levenshtein edit distance between two strings."""
    if s1 == s2:
        return 0
    len1, len2 = len(s1), len(s2)
    if len1 == 0:
        return len2
    if len2 == 0:
        return len1
    # Use two rows to save memory
    prev = list(range(len2 + 1))
    curr = [0] * (len2 + 1)
    for i in range(1, len1 + 1):
        curr[0] = i
        for j in range(1, len2 + 1):
            cost = 0 if s1[i - 1] == s2[j - 1] else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev, curr = curr, prev
    return prev[len2]


def _similarity(s1: str, s2: str) -> float:
    """Return normalised similarity [0,1] where 1 = identical."""
    if not s1 or not s2:
        return 0.0
    dist = _levenshtein(s1, s2)
    return 1.0 - dist / max(len(s1), len(s2))


# ---------------------------------------------------------------------------
# Text preprocessing
# ---------------------------------------------------------------------------

def _clean_cv_text(text: str) -> str:
    """Remove section headers, special characters, and normalise whitespace."""
    # Remove email, URLs, phone numbers
    text = re.sub(r"\S+@\S+", " ", text)
    text = re.sub(r"https?://\S+", " ", text)
    text = re.sub(r"\+?\d[\d\s\-\(\)]{7,}", " ", text)
    # Remove section headers
    text = _SECTION_HEADERS.sub(" ", text)
    # Remove bullets, pipes, dashes used as separators
    text = re.sub(r"[•·\|▪▸►→\-–—]+", " ", text)
    # Normalise whitespace
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def _tokenise_cv(text: str) -> List[str]:
    """Return a list of lowercase cleaned tokens (no stop words, len > 1)."""
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s/\+\#\.]", " ", text)
    tokens = text.split()
    return [t for t in tokens if len(t) > 1 and t not in _STOP_WORDS]


def _make_ngrams(tokens: List[str], n: int) -> List[str]:
    """Return all n-grams joined by space."""
    return [" ".join(tokens[i: i + n]) for i in range(len(tokens) - n + 1)]


# ---------------------------------------------------------------------------
# Main parser
# ---------------------------------------------------------------------------

class ResumeParser:
    """
    Extracts ESCO skills from free-text CV / résumé input.

    Strategy
    --------
    1. Build a flattened skill label index from loaded ESCO data.
    2. For each n-gram (n=1,2,3,4) in the CV text:
       a. Try exact match in the skill label index.
       b. If not found, try fuzzy match against all skill labels whose
          first token matches (to avoid O(N²) comparison).
    3. De-duplicate by keeping the strongest internal string match per URI.
    """

    def __init__(self, data: Optional[ESCOData] = None) -> None:
        self.data = data or get_data()
        # Build lookup structures
        self._exact: Dict[str, str] = {}       # label_lower → uri
        self._aliases: Dict[str, str] = {}     # unique exact ESCO altLabel → uri
        self._first_token: Dict[str, List[Tuple[str, str]]] = {}  # first_word → [(label, uri)]
        self._build_index()

    def _build_index(self) -> None:
        self.data._ensure_skill_alias_index()
        self._aliases = dict(self.data.skill_alias_index)
        for uri, skill in self.data.skills.items():
            label = skill["label"]
            lower = label.lower()
            self._exact[lower] = uri
            # Also index special tokens like "C++" → "c++"
            tokens = lower.split()
            first = tokens[0] if tokens else lower
            self._first_token.setdefault(first, [])
            self._first_token[first].append((lower, uri))

    # ------------------------------------------------------------------
    def parse(self, cv_text: str, fuzzy: bool = True) -> List[Dict]:
        """
        Parse raw CV text and return matched skills.

        Parameters
        ----------
        cv_text : raw CV text
        fuzzy   : whether to attempt fuzzy matching for near-misses

        Returns
        -------
        List of dicts: {uri, label, skill_type, match_type}
        """
        cleaned = _clean_cv_text(cv_text)
        tokens = _tokenise_cv(cleaned)

        matches: Dict[str, Dict] = {}  # uri → best match record

        def _register(uri: str, confidence: float, match_type: str) -> None:
            existing = matches.get(uri, {}).get("confidence", 0.0)
            if confidence > existing:
                skill = self.data.skills.get(uri, {})
                matches[uri] = {
                    "uri": uri,
                    "label": skill.get("label", uri),
                    "skill_type": skill.get("skill_type", ""),
                    "reuse_level": skill.get("reuse_level", ""),
                    "confidence": round(confidence, 3),
                    "match_type": match_type,
                }

        # Try n-grams from largest to smallest so multi-word skills match first
        for n in [4, 3, 2, 1]:
            for ngram in _make_ngrams(tokens, n):
                # Exact match
                uri = self._exact.get(ngram)
                if uri:
                    _register(uri, 1.0, "exact")
                    continue
                uri = self._aliases.get(ngram)
                if uri:
                    _register(uri, 0.98, "esco_alias")
                    continue

                # Fuzzy match (only for n>=2 to avoid false positives on single words)
                if fuzzy and n >= 2:
                    first = ngram.split()[0]
                    candidates = self._first_token.get(first, [])
                    for cand_label, cand_uri in candidates:
                        if abs(len(cand_label) - len(ngram)) > 5:
                            continue
                        sim = _similarity(ngram, cand_label)
                        if sim >= _FUZZY_RATIO_THRESHOLD:
                            _register(cand_uri, sim, "fuzzy")

        # Also try original tokens (before stop word removal) for special terms
        raw_tokens = _tokenise_cv(cleaned)
        for tok in raw_tokens:
            # Handle "C++", "C#", ".NET" etc.
            tok_norm = tok.replace("+", "plus").replace("#", "sharp").replace(".", "dot")
            # The loader's skill_label_index also contains partial words from
            # labels. Using it here turns ordinary CV words into unrelated
            # skills, so accept only a complete ESCO label token.
            uri = self._exact.get(tok) or self._exact.get(tok_norm)
            if uri and uri in self.data.skills:
                _register(uri, 0.9, "token")

        result = sorted(matches.values(), key=lambda x: -x["confidence"])
        # Similarity values are internal matching heuristics, not calibrated
        # probabilities; return the evidence and match method without them.
        return [
            {key: value for key, value in match.items() if key != "confidence"}
            for match in result
        ]

    # ------------------------------------------------------------------
    def parse_to_uris(self, cv_text: str) -> List[str]:
        """Return just the list of matched skill URIs."""
        return [m["uri"] for m in self.parse(cv_text)]

    # ------------------------------------------------------------------
    @staticmethod
    def extract_sections(cv_text: str) -> Dict[str, str]:
        """
        Attempt to split CV text into named sections.
        Returns dict: section_name → content
        """
        sections: Dict[str, str] = {}
        # Pattern: uppercase header or header followed by colon
        pattern = re.compile(
            r"(EDUCATION|EXPERIENCE|SKILLS|CERTIFICATIONS|PROJECTS|SUMMARY"
            r"|WORK HISTORY|PROFESSIONAL|LANGUAGES|REFERENCES|ACHIEVEMENTS"
            r"|AWARDS|PUBLICATIONS|INTERESTS|HOBBIES|OBJECTIVE)"
            r"[\s:]+",
            re.IGNORECASE,
        )
        parts = pattern.split(cv_text)
        if len(parts) <= 1:
            return {"content": cv_text}
        # parts = [before, header1, content1, header2, content2, ...]
        i = 1
        while i < len(parts) - 1:
            header = parts[i].strip().lower()
            content = parts[i + 1] if i + 1 < len(parts) else ""
            sections[header] = content.strip()
            i += 2
        return sections


# ---------------------------------------------------------------------------
# Module-level singleton
# ---------------------------------------------------------------------------
_parser: Optional[ResumeParser] = None


def get_parser() -> ResumeParser:
    global _parser
    if _parser is None:
        _parser = ResumeParser()
    return _parser


if __name__ == "__main__":
    sample_cv = """
    John Smith
    john.smith@email.com | +1-555-0123

    SUMMARY
    Experienced software engineer with 5 years building data pipelines and
    machine learning models. Proficient in Python, SQL, and cloud platforms.

    SKILLS
    Python, R, SQL, TensorFlow, PyTorch, scikit-learn, data analysis,
    statistical modelling, project management, agile methodologies,
    communication, teamwork, problem solving, Microsoft Excel, Tableau

    EXPERIENCE
    Data Scientist — Acme Corp (2020–2024)
    - Built machine learning models for customer churn prediction
    - Performed data analysis and visualisation using Python and Tableau
    - Collaborated with cross-functional teams on product features

    EDUCATION
    BSc Computer Science — State University, 2019
    """

    parser = get_parser()
    skills = parser.parse(sample_cv)
    print(f"Extracted {len(skills)} skills:")
    for s in skills[:15]:
        print(f"  [{s['match_type']}] {s['label']}")
