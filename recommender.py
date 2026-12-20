"""
recommender.py
==============
Hybrid recommendation engine for SkillMatch AI.

Takes a user-provided skill list (URIs or labels), runs all three base models
in weighted combination, and returns rich recommendation objects including:
- Match percentage
- Missing skills and skill gap analysis
- Learning path (ordered skill acquisition list)
- Confidence score
- XAI explanation
- Similar occupations
- Salary band estimate
"""

import os
from typing import Dict, List, Optional, Tuple

from data_loader import ESCOData, get_data
from feature_engineering import FeatureStore, _tokenise
from models import ModelRegistry, XAIExplainer


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

class RecommendationResult:
    """Single job recommendation with all enrichment data."""

    def __init__(self) -> None:
        self.rank: int = 0
        self.occupation_uri: str = ""
        self.occupation_label: str = ""
        self.isco_group: str = ""
        self.career_family: str = ""
        self.match_pct: float = 0.0
        self.recommendation_strength: str = "relevant"
        self.skill_gap_pct: float = 0.0
        self.matching_skills: List[Dict] = []
        self.missing_essential: List[str] = []
        self.missing_optional: List[str] = []
        self.learning_path: List[Dict] = []
        self.similar_jobs: List[Dict] = []
        self.salary_band: Dict = {}
        self.xai_explanation: Dict = {}
        self.description: str = ""

    def to_dict(self) -> Dict:
        return {
            "rank": self.rank,
            "occupation_uri": self.occupation_uri,
            "occupation_label": self.occupation_label,
            "isco_group": self.isco_group,
            "career_family": self.career_family,
            "match_pct": round(self.match_pct, 1),
            "recommendation_strength": self.recommendation_strength,
            "skill_gap_pct": round(self.skill_gap_pct, 1),
            "matching_skills": self.matching_skills,
            "missing_essential": self.missing_essential,
            "missing_optional": self.missing_optional[:5],
            "learning_path": self.learning_path,
            "similar_jobs": self.similar_jobs,
            "salary_band": self.salary_band,
            "xai_explanation": self.xai_explanation,
            "description": self.description[:300] if self.description else "",
        }


# ---------------------------------------------------------------------------
# Learning Path builder
# ---------------------------------------------------------------------------

def _build_learning_path(
    missing_essential: List[str],
    missing_optional: List[str],
    data: ESCOData,
    rf_model,
    occ_uri: str,
    top_n: int = 8,
) -> List[Dict]:
    """
    Build an ordered learning path: essential skills first (by RF importance),
    then optional.

    Returns list of dicts: {skill_label, priority, type, reason}
    """
    importance_map = dict(rf_model.skill_importance_for_occ(occ_uri, top_n=50))

    def _score_skill(uri: str) -> float:
        skill = data.skills.get(uri, {})
        label = skill.get("label", "")
        return max((importance_map.get(t, 0.0) for t in _tokenise(label)), default=0.0)

    # Sort essential by importance desc
    sorted_essential = sorted(missing_essential, key=_score_skill, reverse=True)
    sorted_optional = sorted(missing_optional, key=_score_skill, reverse=True)

    path = []
    for i, uri in enumerate(sorted_essential[:top_n]):
        skill = data.skills.get(uri, {})
        path.append({
            "step": i + 1,
            "skill_label": skill.get("label", uri),
            "skill_uri": uri,
            "priority": "Essential",
            "skill_type": skill.get("skill_type", ""),
            "reuse_level": skill.get("reuse_level", ""),
            "reason": "Required by employer for this role",
        })

    remaining = top_n - len(path)
    for i, uri in enumerate(sorted_optional[:remaining]):
        skill = data.skills.get(uri, {})
        path.append({
            "step": len(path) + 1,
            "skill_label": skill.get("label", uri),
            "skill_uri": uri,
            "priority": "Optional",
            "skill_type": skill.get("skill_type", ""),
            "reuse_level": skill.get("reuse_level", ""),
            "reason": "Increases competitiveness for this role",
        })

    return path


# ---------------------------------------------------------------------------
# Similar occupations finder
# ---------------------------------------------------------------------------

def _find_similar_jobs(
    occ_uri: str,
    store: FeatureStore,
    registry: ModelRegistry,
    top_n: int = 5,
) -> List[Dict]:
    """
    Find occupations most similar to a target occupation using cosine similarity
    on the occupation feature matrix.
    """
    import numpy as np

    occ_idx = None
    for i, uid in enumerate(store.doc_ids):
        if uid == occ_uri:
            occ_idx = i
            break
    if occ_idx is None:
        return []

    occ_vec = store.occ_features.matrix[occ_idx]
    scores = store.occ_features.matrix @ occ_vec
    # Zero out the target occupation itself
    scores[occ_idx] = -1.0

    top_idx = scores.argsort()[::-1][:top_n]
    result = []
    for idx in top_idx:
        sim_uri = store.doc_ids[idx]
        occ = store.data.occupations.get(sim_uri, {})
        result.append({
            "uri": sim_uri,
            "label": occ.get("label", sim_uri),
            "career_family": occ.get("isco_label", ""),
            "similarity": round(float(scores[idx]), 4),
        })
    return result


# ---------------------------------------------------------------------------
# Main Recommender
# ---------------------------------------------------------------------------

class SkillMatchRecommender:
    """
    Main recommendation engine combining all models.

    Usage
    -----
    rec = SkillMatchRecommender(store, registry)
    results = rec.recommend(skill_uris=["uri1", "uri2"], top_k=10)
    """

    def __init__(self, store: FeatureStore, registry: ModelRegistry) -> None:
        self.store = store
        self.registry = registry
        self.data = store.data

    # ------------------------------------------------------------------
    # Synonym/alias map: common CV terms â†’ ESCO skill labels (or partial labels)
    # These are user-facing terms that differ from ESCO's official labels.
    _SKILL_SYNONYMS: Dict[str, List[str]] = {
        "python":           ["Python (computer programming)"],
        "javascript":       ["JavaScript"],
        "java":             ["Java (computer programming)"],
        "c++":              ["C++"],
        "c#":               ["C#"],
        "r":                ["R (computer programming)"],
        "sql":              ["SQL"],
        "mysql":            ["MySQL"],
        "postgresql":       ["PostgreSQL"],
        "mongodb":          ["MongoDB"],
        "data analysis":    ["perform data analysis"],
        "data analytics":   ["perform data analysis"],
        "data science":     ["data science"],
        "machine learning": ["machine learning"],
        "deep learning":    ["deep learning"],
        "ai":               ["artificial intelligence"],
        "artificial intelligence": ["artificial intelligence"],
        "statistics":       ["statistics"],
        "statistical analysis": ["statistical analysis"],
        "data visualisation": ["data visualisation", "visual presentation techniques",
                               "use data visualisation software"],
        "data visualization": ["data visualisation", "visual presentation techniques"],
        "excel":            ["Microsoft Excel"],
        "project management": ["project management"],
        "scrum":            ["Scrum"],
        "communication":    ["communication"],
        "teamwork":         ["work in teams"],
        "leadership":       ["demonstrate leadership"],
        "problem solving":  ["problem solving"],
        "azure":            ["Microsoft Azure"],
        "scikit-learn":     ["scikit-learn"],
        "nlp":              ["natural language processing"],
        "natural language processing": ["natural language processing"],
        "computer vision":  ["computer vision"],
        "rest api":         ["REST API"],
        "database":         ["databases"],
    }

    def _resolve_skills(self, skill_input: List[str]) -> List[str]:
        """Resolve skills using exact labels and one explicit alias."""
        resolved = []
        seen = set()

        def find_exact(label):
            return self.data.find_skill_by_label(label)

        def add(skill):
            if skill and skill["uri"] not in seen:
                resolved.append(skill["uri"])
                seen.add(skill["uri"])

        for item in skill_input:
            item = item.strip()
            if not item:
                continue

            if item.startswith("http") and item in self.data.skills:
                add(self.data.skills[item])
                continue

            match = find_exact(item)
            if match:
                add(match)
                continue

            for alias in self._SKILL_SYNONYMS.get(item.casefold(), []):
                match = find_exact(alias)
                if match:
                    add(match)
                    break

        return resolved

    def resolve_skill_inputs(self, skill_input: List[str]) -> Dict[str, List[str]]:
        """Resolve user inputs while preserving labels the ESCO set cannot map."""
        resolved = self._resolve_skills(skill_input)
        resolved_set = set(resolved)
        known, unknown = [], []
        for raw in skill_input:
            item = str(raw).strip()
            if not item:
                continue
            uri = item if item in self.data.skills else None
            if not uri:
                uri = next((u for u in resolved if self.data.skills[u]["label"].casefold() == item.casefold()), None)
            if not uri:
                matched_skill = self.data.find_skill_by_label(item)
                if matched_skill:
                    uri = matched_skill["uri"]
            if not uri:
                targets = self._SKILL_SYNONYMS.get(item.casefold(), [])
                uri = next((u for u in resolved if self.data.skills[u]["label"].casefold() in {t.casefold() for t in targets}), None)
            if uri in resolved_set:
                known.append(self.data.skills[uri]["label"])
            else:
                unknown.append(item)
        return {"known_skills": list(dict.fromkeys(known)), "unknown_skills": list(dict.fromkeys(unknown))}

    def _skill_match_score(
        self,
        occ_uri: str,
        user_set: set,
        skill_frequency: Optional[Dict[str, int]] = None,
        unresolved_count: int = 0,
    ) -> float:
        """Rarity-weighted profile coverage, essential coverage, and optional-only penalty."""
        frequency = skill_frequency
        if frequency is None:
            frequency = {}
            for skills in self.data.occ_skills.values():
                for uri in set(skills):
                    frequency[uri] = frequency.get(uri, 0) + 1
        weight = lambda uri: 1.0 / (1 + frequency.get(uri, 0)) ** 0.5
        matched = set(self.data.occ_skills.get(occ_uri, [])) & user_set
        user_total = sum(weight(uri) for uri in user_set)
        if unresolved_count:
            user_total += unresolved_count * (user_total / len(user_set) if user_set else 1.0)
        user_total = user_total or 1.0
        user_coverage = sum(weight(uri) for uri in matched) / user_total
        essential = set(self.data.occ_essential.get(occ_uri, []))
        essential_total = sum(weight(uri) for uri in essential) or 1.0
        essential_coverage = sum(weight(uri) for uri in essential & user_set) / essential_total
        score = 0.70 * user_coverage + 0.30 * essential_coverage
        if matched and not (essential & user_set):
            score *= 0.65
        return max(0.0, min(1.0, score))

    # ------------------------------------------------------------------
    def recommend(
        self,
        skill_input: List[str],
        top_k: int = 10,
        explain: bool = True,
    ) -> List[Dict]:
        """
        Main recommendation method.

        Parameters
        ----------
        skill_input : list of skill URIs or labels
        top_k       : number of results to return
        explain     : whether to generate XAI explanations (slower)

        Returns
        -------
        List of RecommendationResult.to_dict() objects
        """
        # 1. Resolve skills
        skill_uris = self._resolve_skills(skill_input)
        input_resolution = self.resolve_skill_inputs(skill_input)
        unresolved_count = len(input_resolution["unknown_skills"])
        # Build query tokens from skill labels
        query_tokens: List[str] = []
        for u in skill_uris:
            if u in self.data.skills:
                query_tokens += _tokenise(self.data.skills[u]["label"])

        if not skill_uris:
            # Fallback: treat input as raw text tokens
            for s in skill_input:
                query_tokens += _tokenise(s)
            if not query_tokens:
                return []

        # 2. Hybrid recommendation
        hybrid_results = self.registry.hybrid.recommend(skill_uris, query_tokens, k=len(self.data.occupations))

        # 3. Re-rank: primary = match_pct, secondary = matched_count, tertiary = hybrid
        user_set = set(skill_uris)
        skill_frequency = {}
        for occ_skills in self.data.occ_skills.values():
            for skill_uri in set(occ_skills):
                skill_frequency[skill_uri] = skill_frequency.get(skill_uri, 0) + 1

        # IDF-style weighting keeps generic skills from dominating rarer, more
        # discriminating skills. Apply the same weights to all skill scores.
        provided_count = len({str(skill).strip().casefold() for skill in skill_input if str(skill).strip()})
        min_matches = 2 if provided_count >= 3 else 1
        reranked = []
        for occ_uri, hybrid_score in hybrid_results:
            required_all       = set(self.data.occ_skills.get(occ_uri, []))
            required_essential = set(self.data.occ_essential.get(occ_uri, []))
            if not required_all:
                continue
            matched     = required_all & user_set
            n_matched   = len(matched)
            n_req       = len(required_all)
            # This is the displayed Skill Match Score and the primary rank key.
            # The semantic ensemble can only break close ties; it cannot create
            # a match when the ESCO occupation links share no user skills.
            match_pct = self._skill_match_score(
                occ_uri, user_set, skill_frequency, unresolved_count
            )
            sort_key = (match_pct, n_matched, hybrid_score)
            reranked.append((occ_uri, sort_key, match_pct, hybrid_score))

        reranked.sort(key=lambda x: x[1], reverse=True)

        # Require multiple direct links for multi-skill profiles. Low-scoring
        # direct matches remain available as explicitly weak suggestions.
        relevant = [
            item for item in reranked
            if len(set(self.data.occ_skills.get(item[0], [])) & user_set) >= min_matches
        ]
        top_results = relevant[:max(0, min(int(top_k), 10))]

        # 4. Enrich each result
        output: List[Dict] = []
        for rank, (occ_uri, sort_key, match_pct_ratio, hybrid_score) in enumerate(top_results, start=1):
            result = RecommendationResult()
            result.rank = rank
            result.occupation_uri = occ_uri

            occ = self.data.occupations.get(occ_uri, {})
            result.occupation_label = occ.get("label", occ_uri)
            result.isco_group = occ.get("isco_group", "")
            result.career_family = occ.get("isco_label", "")
            result.description = occ.get("description", "")

            # Skill overlap
            required_all = set(self.data.occ_skills.get(occ_uri, []))
            required_essential = set(self.data.occ_essential.get(occ_uri, []))

            matched = required_all & user_set
            matched_essential = required_essential & user_set
            missing_essential_uris = list(required_essential - user_set)
            missing_optional_uris = list((required_all - required_essential) - user_set)

            n_req = len(required_all) or 1
            n_ess = len(required_essential) or 1

            essential_coverage = len(matched_essential) / n_ess
            overall_coverage = len(matched) / n_req
            match_pct = match_pct_ratio * 100
            # Skill gap: based on essential only
            gap_pct = (len(missing_essential_uris) / n_ess) * 100

            result.match_pct = match_pct
            result.recommendation_strength = "weak" if match_pct < 35 else "relevant"
            result.skill_gap_pct = gap_pct

            # Matched skills with labels
            result.matching_skills = [
                {"uri": u, "label": self.data.skills.get(u, {}).get("label", u)}
                for u in list(matched)[:15]
            ]

            # Missing essentials
            result.missing_essential = [
                self.data.skills.get(u, {}).get("label", u)
                for u in missing_essential_uris[:10]
            ]

            # Missing optional
            result.missing_optional = [
                self.data.skills.get(u, {}).get("label", u)
                for u in missing_optional_uris[:5]
            ]

            # Learning path
            result.learning_path = _build_learning_path(
                missing_essential_uris,
                missing_optional_uris,
                self.data,
                self.registry.rf_model,
                occ_uri,
            )

            # Similar jobs
            result.similar_jobs = _find_similar_jobs(occ_uri, self.store, self.registry)

            # Salary band
            result.salary_band = self.registry.lr_model.predict_salary(skill_uris)

            # XAI explanation
            if explain:
                result.xai_explanation = self.registry.xai.explain(
                    occ_uri, skill_uris, match_pct_ratio
                )

            output.append(result.to_dict())

        return output

    # ------------------------------------------------------------------
    def skill_gap_for_occupation(self, occ_uri: str, user_skill_uris: List[str]) -> Dict:
        """
        Detailed skill gap analysis for a specific occupation.

        Returns dict with:
        - essential_missing, optional_missing
        - match_pct, gap_pct
        - learning_path
        - xai explanation
        """
        required_all = set(self.data.occ_skills.get(occ_uri, []))
        required_essential = set(self.data.occ_essential.get(occ_uri, []))
        user_set = set(user_skill_uris)

        matched = required_all & user_set
        missing_ess = list(required_essential - user_set)
        missing_opt = list((required_all - required_essential) - user_set)

        n_req = len(required_all) or 1
        n_ess = len(required_essential) or 1

        occ = self.data.occupations.get(occ_uri, {})

        return {
            "occupation_uri": occ_uri,
            "occupation_label": occ.get("label", occ_uri),
            "career_family": occ.get("isco_label", ""),
            "match_pct": round(self._skill_match_score(occ_uri, user_set) * 100, 1),
            "gap_pct": round(len(missing_ess) / n_ess * 100, 1),
            "matched_count": len(matched),
            "total_required": len(required_all),
            "essential_missing": [
                {"uri": u, "label": self.data.skills.get(u, {}).get("label", u)}
                for u in missing_ess[:20]
            ],
            "optional_missing": [
                {"uri": u, "label": self.data.skills.get(u, {}).get("label", u)}
                for u in missing_opt[:10]
            ],
            "learning_path": _build_learning_path(
                missing_ess, missing_opt, self.data, self.registry.rf_model, occ_uri
            ),
        }

    # ------------------------------------------------------------------
    def career_path(self, user_skill_uris: List[str], target_occ_uri: str) -> Dict:
        """
        Build a visual Career Path from the user's current skills to a target job.

        Returns a dict with:
        - stages     : ordered list of stages (each stage = group of skills to learn)
        - progress   : current completion percentage
        - milestones : key achievements along the path
        - summary    : human-readable description
        """
        required_all      = set(self.data.occ_skills.get(target_occ_uri, []))
        required_essential = set(self.data.occ_essential.get(target_occ_uri, []))
        user_set          = set(user_skill_uris)

        matched     = required_all & user_set
        missing_ess = list(required_essential - user_set)
        missing_opt = list((required_all - required_essential) - user_set)
        n_total     = len(required_all) or 1

        occ   = self.data.occupations.get(target_occ_uri, {})
        label = occ.get("label", target_occ_uri)

        # Get skill importance from Random Forest
        importance_map = dict(self.registry.rf_model.skill_importance_for_occ(target_occ_uri, top_n=100))

        def _imp(uri: str) -> float:
            skill_label = self.data.skills.get(uri, {}).get("label", "")
            from feature_engineering import _tokenise
            return max((importance_map.get(t, 0.0) for t in _tokenise(skill_label)), default=0.0)

        # Sort missing essentials by importance
        sorted_ess = sorted(missing_ess, key=_imp, reverse=True)
        sorted_opt = sorted(missing_opt, key=_imp, reverse=True)

        # Divide into 3 stages
        n_ess = len(sorted_ess)
        s1_end = max(1, n_ess // 3)
        s2_end = max(s1_end + 1, 2 * n_ess // 3)

        def _skill_info(uris: List[str]) -> List[Dict]:
            return [
                {
                    "uri":         u,
                    "label":       self.data.skills.get(u, {}).get("label", u),
                    "type":        self.data.skills.get(u, {}).get("skill_type", ""),
                    "reuse_level": self.data.skills.get(u, {}).get("reuse_level", ""),
                    "importance":  round(_imp(u), 4),
                }
                for u in uris
            ]

        stages = [
            {
                "stage":       1,
                "title":       "Foundation â€” Core Essential Skills",
                "description": "Start with the most critical skills required by employers",
                "skills":      _skill_info(sorted_ess[:s1_end]),
                "completed":   False,
            },
            {
                "stage":       2,
                "title":       "Intermediate â€” Remaining Essential Skills",
                "description": "Build on your foundation with the remaining required skills",
                "skills":      _skill_info(sorted_ess[s1_end:s2_end]),
                "completed":   False,
            },
            {
                "stage":       3,
                "title":       "Advanced â€” Optional & Competitive Skills",
                "description": "Stand out from other candidates with these bonus skills",
                "skills":      _skill_info(sorted_ess[s2_end:] + sorted_opt[:5]),
                "completed":   False,
            },
        ]

        # Already-completed stage (skills user already has)
        already_have = _skill_info(list(matched)[:10])

        progress = round(len(matched) / n_total * 100, 1)

        milestones = [
            {
                "pct":   0,
                "label": "Start your journey",
                "done":  True,
            },
            {
                "pct":   round(len(matched) / n_total * 100, 1),
                "label": f"Current level â€” {len(matched)} / {n_total} skills",
                "done":  True,
            },
            {
                "pct":   round((len(matched) + len(sorted_ess[:s1_end])) / n_total * 100, 1),
                "label": "Foundation complete",
                "done":  False,
            },
            {
                "pct":   round((len(matched) + len(sorted_ess)) / n_total * 100, 1),
                "label": "All essential skills acquired",
                "done":  False,
            },
            {
                "pct":   100,
                "label": f"Ready for: {label}",
                "done":  False,
            },
        ]

        return {
            "target_occupation": label,
            "target_uri":        target_occ_uri,
            "career_family":     occ.get("isco_label", ""),
            "progress_pct":      progress,
            "skills_have":       len(matched),
            "skills_needed":     len(missing_ess) + len(missing_opt),
            "skills_total":      n_total,
            "already_have":      already_have,
            "stages":            stages,
            "milestones":        milestones,
            "summary": (
                f"You have {len(matched)} of {n_total} required skills for '{label}'. "
                f"Focus on {len(sorted_ess[:s1_end])} foundation skills to reach "
                f"the first milestone, then {len(sorted_ess[s1_end:s2_end])} "
                f"intermediate skills to become fully qualified."
            ),
        }

    # ------------------------------------------------------------------
    def market_insights(self) -> Dict:
        """
        Return market-wide insights:
        - Top 20 most demanded skills
        - Occupation cluster summary
        - Career family distribution
        """
        top_skills = self.data.top_skills(20)

        # Cluster summary
        clusters = self.registry.kmeans_model.cluster_occupations()
        cluster_summary = []
        for cid, uris in clusters.items():
            label = self.registry.kmeans_model.cluster_label(cid)
            cluster_summary.append({
                "cluster_id": cid,
                "label": label,
                "size": len(uris),
                "sample_jobs": [
                    self.data.occupations.get(u, {}).get("label", u) for u in uris[:3]
                ],
            })

        # Career family distribution
        family_dist = {}
        for occ in self.data.occupations.values():
            fam = occ.get("isco_label", "Unknown")
            family_dist[fam] = family_dist.get(fam, 0) + 1

        return {
            "top_skills": [{"label": lbl, "frequency": freq} for lbl, freq in top_skills],
            "clusters": cluster_summary,
            "career_families": [
                {"family": k, "count": v}
                for k, v in sorted(family_dist.items(), key=lambda x: -x[1])
            ],
            "total_occupations": len(self.data.occupations),
            "total_skills": len(self.data.skills),
        }


# ---------------------------------------------------------------------------
# Module-level singleton
# ---------------------------------------------------------------------------
_recommender: Optional[SkillMatchRecommender] = None


def get_recommender() -> SkillMatchRecommender:
    """Return the module-level recommender singleton, training on first call."""
    global _recommender
    if _recommender is None:
        store = FeatureStore.load_or_build()
        store.data._ensure_skill_alias_index()
        registry = ModelRegistry.load_or_train(store)
        _recommender = SkillMatchRecommender(store, registry)
    return _recommender


if __name__ == "__main__":
    rec = get_recommender()
    sample_skills = ["python", "machine learning", "data analysis", "sql"]
    results = rec.recommend(sample_skills, top_k=5)
    for r in results:
        print(f"{r['rank']}. {r['occupation_label']} â€” {r['match_pct']}% match")
        print(f"   Missing: {r['missing_essential'][:3]}")
        print(f"   Explanation: {r['xai_explanation'].get('explanation_text', '')[:120]}")








