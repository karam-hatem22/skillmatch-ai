# SkillMatch AI

A local career recommendation system that matches a skill profile to ESCO occupations, explains why each occupation was suggested, and builds a learning path for the gap between the two.

Everything runs on your machine: a stdlib HTTP server, a single-page bilingual (Arabic / English) UI, and a set of models trained from the ESCO catalogue on first start. No API keys, no cloud calls, no data leaves the process.

![Skill Match](docs/skill-match.png)

## What it does

| Tab | What it gives you |
| --- | --- |
| **Skill Match** | Type skills, get ranked occupations with a skill match score, matched and missing skills, a learning path, similar jobs, a synthetic salary band, and an explanation of the score |
| **Skill Gap** | Pick a target occupation, see essential and optional skills you are missing, ordered by priority |
| **Resume Parser** | Paste CV text, extract ESCO skills with exact, alternative-label and fuzzy matches |
| **Upload CV** | Upload a PDF, DOCX or TXT CV, extract skills and get recommendations in one step |
| **Market Insights** | Most in-demand skills across the catalogue, career family distribution, K-Means occupation clusters |
| **Career Path** | Staged roadmap from your current skills to a target occupation |

The interface is bilingual Arabic / English with RTL / LTR switching, and the whole thing is one HTML file served by the Python process.

## Screenshots

Market insights, computed from the loaded catalogue:

![Market insights](docs/market-insights.png)

CV skill extraction with the match type reported for each skill:

![Resume parser](docs/resume-parser.png)

## Architecture

| File | Role |
| --- | --- |
| `run.py` | Entry point. Checks dependencies and data files, then starts the server |
| `server.py` | `ThreadingHTTPServer` on port 8091. Routing, JSON responses, multipart CV upload, static files, lazy model loading |
| `data_loader.py` | Reads the four ESCO CSVs into `ESCOData`: occupations, skills, occupation-skill relations, skill-skill relations, plus label and alias indexes |
| `feature_engineering.py` | TF-IDF vectorizer (from scratch), Word2Vec CBOW (from scratch, numpy), occupation feature matrix, `FeatureStore` cache |
| `models.py` | All models, the hybrid recommender and the XAI explainer, plus `ModelRegistry` which trains, benchmarks, saves and loads them |
| `recommender.py` | `SkillMatchRecommender`: resolves free-text skills to ESCO concepts, runs the ensemble, re-ranks on direct skill links, builds gaps, learning paths, career paths and market insights |
| `cv_parser.py` | PDF (PyMuPDF), DOCX (python-docx) and TXT text extraction, then ESCO skill matching |
| `resume_parser.py` | CV text parsing with n-gram and fuzzy (Levenshtein) matching, section detection |
| `deep_mlp_demo.py` | Standalone script that trains the numpy network on a small synthetic example, useful for reading the backprop code in isolation |
| `static/index.html` | The single-page UI |
| `tests/test_system_quality.py` | Reproducible quality checks (see below) |
| `cache/` | Pickled feature store and model registry, rebuilt automatically when missing |

Request flow for a recommendation:

```
skills (text or URIs)
  -> recommender._resolve_skills      exact label, then unique ESCO alternative label
  -> ModelRegistry.hybrid             Cosine + KNN + sklearn MLP + numpy MLP + Word2Vec, fused with RRF
  -> recommender.recommend            re-rank by direct ESCO occupation-skill links
  -> RecommendationResult             gap, learning path, similar jobs, salary band, XAI explanation
```

The ensemble can only reorder occupations that already share skills with the profile. It cannot invent a match: an occupation with no direct ESCO skill link to the input never reaches the top of the list, which is why the score stays honest for profiles that ESCO does not cover.

## Models

| Model | Type | Role |
| --- | --- | --- |
| TF-IDF cosine | Retrieval | Term similarity between the profile and occupation documents (4000 features, min document frequency 2) |
| Word2Vec (CBOW) | Embedding | 50-dimensional skill embeddings trained from scratch on occupation skill sentences |
| Cosine similarity | Retrieval | Similarity on the occupation feature matrix (binary skill presence + TF-IDF) |
| KNN | Classification | Nearest occupations and career family |
| K-Means | Clustering | 10 occupation clusters used by Market Insights |
| Random Forest | Classification | ISCO category prediction and skill importance weights for the learning path |
| Linear Regression | Regression | Salary band prediction from occupation codes and skill counts (synthetic target, see limitations) |
| MLP (scikit-learn) | Classification | Neural job-category classifier |
| Deep MLP (numpy) | Classification | Hand-written network, 256-128-64, ReLU, dropout, momentum SGD, early stopping, explicit backprop |
| Hybrid recommender | Ensemble | Weighted Reciprocal Rank Fusion (k = 60) over the base rankings, blended with skill overlap |
| XAI explainer | Explainability | Decomposes a recommendation into matched skills, missing skills, skill importance and family |

### Evaluation as measured on this dataset

`GET /api/benchmark` returns the numbers below on the current ESCO release. Retrieval rows use 50 reproducible skill subsets sampled from ESCO occupations (70% of an occupation's essential skills as the query, the occupation as the target), not independent user profiles:

| Model | Metric | Value |
| --- | --- | --- |
| Cosine similarity | hit rate @ 5 | 1.00 |
| KNN | hit rate @ 5 | 1.00 |
| Hybrid recommender | hit rate @ 5 | 0.94 |
| Random Forest | accuracy | 0.77 |
| MLP (scikit-learn) | accuracy | 0.73 |
| Deep MLP (numpy) | accuracy | 0.74 |
| K-Means | inertia (10 clusters) | 4321.51 |
| Linear Regression | R² | 0.98 |

Read these as retrieval-against-the-catalogue checks, not as market performance, and not as salary accuracy: the regression target is generated from occupation codes, so its R² says nothing about real pay.

## API

| Method | Path | Body / query | Returns |
| --- | --- | --- | --- |
| GET | `/` | | The single-page UI |
| GET | `/api/health` | | `{"status": "ok"}` |
| GET | `/api/skills` | `q`, `limit`, `offset` | Paginated skill list, searchable by label and alternative label |
| GET | `/api/occupations` | `q`, `limit` | Occupations with ISCO group and career family |
| GET | `/api/insights` | | Top skills, career families, clusters, totals |
| GET | `/api/benchmark` | | Model metrics (cached after the first call) |
| GET | `/api/gap` | `occ` (occupation URI), `skills` (comma separated URIs or labels) | Gap percentages, missing essential and optional skills, learning path |
| POST | `/api/recommend` | `{"skills": [...], "top_k": 10, "explain": true}` | Ranked occupations with matches, gaps, paths, salary band, explanation |
| POST | `/api/resume` | `{"text": "CV text"}` | Extracted skills, count, sections found |
| POST | `/api/cv_upload` | multipart form data, field `cv` (PDF, DOCX, TXT, max 10 MB) | Extracted skills plus recommendations |
| POST | `/api/career_path` | `{"skills": [...], "occupation_uri": "..."}` | Staged roadmap to the target occupation |

Example:

```bash
curl -X POST http://localhost:8091/api/recommend \
  -H 'Content-Type: application/json' \
  -d '{"skills": ["Python (computer programming)", "SQL", "machine learning"], "top_k": 5}'
```

## Getting started

Requirements: Python 3.10 or newer.

```bash
git clone https://github.com/karam-hatem22/skillmatch-ai.git
cd skillmatch-ai
pip install -r requirements.txt
```

Put the four ESCO CSV files in `data/` (see [Data](#data)), then:

```bash
python run.py
```

Open <http://localhost:8091/>. On Windows you can double-click `START.bat`, which does the same thing and keeps the window open if something fails.

The first start trains everything and takes a few minutes on one CPU; the feature store and the models are then cached in `cache/`, and later starts load them in seconds. Delete `cache/` to force a retrain.

## Data

The repository does not include the ESCO catalogue. Four files are needed in `data/`:

| File | Used for |
| --- | --- |
| `occupations_en.csv` | Occupations, ISCO groups, descriptions |
| `skills_en.csv` | Skills, types, alternative labels |
| `occupationSkillRelations_en.csv` | Essential and optional skills per occupation |
| `skillSkillRelations_en.csv` | Skill to skill relations |

Get them from [karam-hatem22/esco-dataset](https://github.com/karam-hatem22/esco-dataset) (a mirror of the English CSV release) or from the official ESCO download page, [https://esco.ec.europa.eu/en/use-esco/download](https://esco.ec.europa.eu/en/use-esco/download). The current release loads as 3,039 occupations, 13,939 skills and 126,051 occupation-skill links.

## Tests

```bash
python -m unittest discover -s tests -v
```

12 tests, all passing on this dataset:

- recommendation quality: direct-link ranking, score caps, weak-match labelling, score ordering, unknown skills staying unknown and counting against the score
- skill resolution: only unambiguous ESCO alternative labels resolve, so common technology names that ESCO does not carry (HTML, React, Node.js, Linux, Cryptography) are reported as unmatched instead of being mapped to something else
- skill gap: consistent with the recommendation score, essential and optional split, learning path priorities
- CV parsing: exact and alternative-label matching, no substring false positives, PDF extraction, invalid PDF error
- API smoke test: health, skills, occupations, insights, benchmark, recommend, gap, resume, career path and a real multipart PDF upload, all against a live `ThreadingHTTPServer`

## Known limitations

1. **The skill match score is a rarity-weighted coverage score**, computed from direct ESCO occupation-skill links plus essential-skill coverage, with optional-only matches discounted. Unknown inputs are not counted as matches and they lower the score. It is not a probability of getting a job.
2. **Salary predictions are synthetic.** The regression uses ISCO group codes as a proxy for a salary band. No salary survey data is included.
3. **ESCO coverage is incomplete for common technology names.** The catalogue has no exact HTML, React, Node.js, Linux or Cryptography skill labels, so those inputs come back as unmatched rather than being silently mapped to a different concept.
4. **Benchmark metrics are catalogue retrieval checks**, built from 50 reproducible skill subsets sampled from ESCO occupations, not from independent user profiles. The regression targets are generated from occupation codes and skill counts.
5. **CV parsing needs text-based files.** Scanned PDFs and legacy binary DOC need OCR or conversion first. The upload endpoint accepts PDF, DOCX and TXT up to 10 MB.
6. **The numpy MLP trains on CPU only** and adds 20 to 60 seconds to the first run; the result is cached in `cache/`.
7. **The server is single-process, unauthenticated and intended for local use.** It binds `0.0.0.0:8091` and sends permissive CORS headers, which is fine on a laptop and not fine on a public host.

## Attribution

This publication uses the ESCO classification of the European Commission.

ESCO is published by the European Commission, Directorate-General for Employment, Social Affairs and Inclusion. Concept URIs in the data resolve under `http://data.europa.eu/esco/`.
