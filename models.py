"""
models.py
=========
All AI models for SkillMatch AI.  Every model exposes:
  - train(store)         — fit on feature store data
  - predict/recommend()  — produce predictions
  - evaluate()           — return metrics dict

Models implemented
------------------
2.  Word2VecModel       — Word2Vec sentence-embedding cosine similarity
3.  CosineSimilarityModel — direct cosine similarity on occupation vectors
4.  KNNModel            — K-Nearest Neighbours occupation classifier
5.  KMeansModel         — K-Means occupation clustering
7.  RandomForestModel   — Random forest with skill importance ranking
9.  LinearRegressionModel — Skill-count → salary-band regression (synthetic)
10. MLPModel            — Multi-layer perceptron skill-to-job matcher
11. HybridRecommender   — Weighted ensemble of Cosine + KNN + MLP
12. XAIExplainer        — Feature importance explanation for any recommendation
"""

import os
import pickle
from typing import Dict, List, Optional, Tuple

import numpy as np
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score, accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LinearRegression as SKLinearRegression

from feature_engineering import FeatureStore, _tokenise

_HERE = os.path.dirname(os.path.abspath(__file__))
CACHE_DIR = os.path.join(_HERE, "cache")
CACHE_PATH = os.path.join(CACHE_DIR, "skillmatch_v1.pkl")

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity between two 1-D vectors."""
    na = np.linalg.norm(a)
    nb = np.linalg.norm(b)
    if na == 0 or nb == 0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))

def _top_k(scores: np.ndarray, occ_uris: List[str], k: int = 10) -> List[Tuple[str, float]]:
    """Return top-k (uri, score) pairs from a score array."""
    idx = np.argsort(scores)[::-1][:k]
    return [(occ_uris[i], float(scores[i])) for i in idx]

# ---------------------------------------------------------------------------
# 1. TF-IDF Cosine Similarity Model
# ---------------------------------------------------------------------------

class Word2VecModel:
    """
    Builds occupation embedding as the mean W2V vector of its skill tokens,
    then uses cosine similarity for retrieval.
    """

    def __init__(self) -> None:
        self.store: Optional[FeatureStore] = None
        self.occ_vecs: Optional[np.ndarray] = None
        self.name = "Word2Vec Cosine"

    def train(self, store: FeatureStore) -> "Word2VecModel":
        self.store = store
        w2v = store.w2v
        vecs = []
        for occ_uri in store.doc_ids:
            tokens = []
            for su in store.data.occ_skills.get(occ_uri, []):
                if su in store.data.skills:
                    tokens += _tokenise(store.data.skills[su]["label"])
            vecs.append(w2v.sentence_vector(tokens))
        self.occ_vecs = np.array(vecs, dtype=np.float32)
        # Normalise
        norms = np.linalg.norm(self.occ_vecs, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        self.occ_vecs /= norms
        return self

    def recommend(self, skill_uris: List[str], query_tokens: List[str], k: int = 10) -> List[Tuple[str, float]]:
        q_vec = self.store.w2v.sentence_vector(query_tokens)
        norm = np.linalg.norm(q_vec)
        if norm > 0:
            q_vec = q_vec / norm
        scores = self.occ_vecs @ q_vec
        return _top_k(scores, self.store.doc_ids, k)

    def evaluate(self, test_pairs: List[Tuple[List[str], str]], k: int = 5) -> Dict:
        hits = 0
        for skill_uris, true_uri in test_pairs:
            tokens: List[str] = []
            for u in skill_uris:
                if u in self.store.data.skills:
                    tokens += _tokenise(self.store.data.skills[u]["label"])
            top = [uri for uri, _ in self.recommend(skill_uris, tokens, k)]
            if true_uri in top:
                hits += 1
        p_at_k = hits / max(len(test_pairs) * k, 1)
        hit_rate = hits / max(len(test_pairs), 1)
        return {"model": self.name, "precision_at_k": round(p_at_k, 4), "hit_rate_at_k": round(hit_rate, 4), "k": k}

# ---------------------------------------------------------------------------
# 3. Cosine Similarity Model (on full occupation feature vectors)
# ---------------------------------------------------------------------------

class CosineSimilarityModel:
    """
    Pure cosine similarity on the full occupation feature matrix
    (binary skill presence + TF-IDF), used as a strong retrieval baseline.
    """

    def __init__(self) -> None:
        self.store: Optional[FeatureStore] = None
        self.name = "Cosine Similarity"

    def train(self, store: FeatureStore) -> "CosineSimilarityModel":
        self.store = store
        return self

    def recommend(self, skill_uris: List[str], query_tokens: List[str], k: int = 10) -> List[Tuple[str, float]]:
        q_vec = self.store.occ_features.query_vector(skill_uris, query_tokens)
        scores = self.store.occ_features.matrix @ q_vec
        return _top_k(scores, self.store.doc_ids, k)

    def evaluate(self, test_pairs: List[Tuple[List[str], str]], k: int = 5) -> Dict:
        hits = 0
        for skill_uris, true_uri in test_pairs:
            tokens: List[str] = []
            for u in skill_uris:
                if u in self.store.data.skills:
                    tokens += _tokenise(self.store.data.skills[u]["label"])
            top = [uri for uri, _ in self.recommend(skill_uris, tokens, k)]
            if true_uri in top:
                hits += 1
        p_at_k = hits / max(len(test_pairs) * k, 1)
        hit_rate = hits / max(len(test_pairs), 1)
        return {"model": self.name, "precision_at_k": round(p_at_k, 4), "hit_rate_at_k": round(hit_rate, 4), "k": k}

# ---------------------------------------------------------------------------
# 4. KNN Classifier
# ---------------------------------------------------------------------------

class KNNModel:
    """
    K-Nearest Neighbours: each occupation is a data point in feature space.
    A user's skill vector is the query; the K closest occupations are returned.

    Internally uses sklearn KNeighborsClassifier trained on ISCO group labels
    so that it can also classify into career families.
    """

    def __init__(self, n_neighbors: int = 10) -> None:
        self.n_neighbors = n_neighbors
        self.store: Optional[FeatureStore] = None
        self.clf: Optional[KNeighborsClassifier] = None
        self.le: Optional[LabelEncoder] = None
        self.X: Optional[np.ndarray] = None
        self.name = "KNN"

    def train(self, store: FeatureStore) -> "KNNModel":
        self.store = store
        matrix = store.occ_features.matrix
        labels = [
            store.data.occupations.get(u, {}).get("isco_label", "Unknown")
            for u in store.doc_ids
        ]
        self.le = LabelEncoder()
        y = self.le.fit_transform(labels)
        self.X = matrix
        self.clf = KNeighborsClassifier(
            n_neighbors=min(self.n_neighbors, len(y)),
            metric="cosine",
            algorithm="brute",
        )
        self.clf.fit(matrix, y)
        return self

    def recommend(self, skill_uris: List[str], query_tokens: List[str], k: int = 10) -> List[Tuple[str, float]]:
        """Return top-k occupation URIs based on KNN distances."""
        q_vec = self.store.occ_features.query_vector(skill_uris, query_tokens)
        q_vec = q_vec.reshape(1, -1)
        n_neighbors = min(k, self.X.shape[0])
        dists, indices = self.clf.kneighbors(q_vec, n_neighbors=n_neighbors)
        result = []
        for idx, dist in zip(indices[0], dists[0]):
            uri = self.store.doc_ids[idx]
            # Convert distance to similarity score (cosine distance = 1 - sim)
            score = max(0.0, 1.0 - float(dist))
            result.append((uri, score))
        return result

    def classify(self, skill_uris: List[str], query_tokens: List[str]) -> str:
        """Return predicted ISCO career family label."""
        q_vec = self.store.occ_features.query_vector(skill_uris, query_tokens).reshape(1, -1)
        pred = self.clf.predict(q_vec)
        return self.le.inverse_transform(pred)[0]

    def evaluate(self, test_pairs: List[Tuple[List[str], str]], k: int = 5) -> Dict:
        hits = 0
        for skill_uris, true_uri in test_pairs:
            tokens: List[str] = []
            for u in skill_uris:
                if u in self.store.data.skills:
                    tokens += _tokenise(self.store.data.skills[u]["label"])
            top = [uri for uri, _ in self.recommend(skill_uris, tokens, k)]
            if true_uri in top:
                hits += 1
        p_at_k = hits / max(len(test_pairs) * k, 1)
        hit_rate = hits / max(len(test_pairs), 1)
        return {"model": self.name, "precision_at_k": round(p_at_k, 4), "hit_rate_at_k": round(hit_rate, 4), "k": k}

# ---------------------------------------------------------------------------
# 5. K-Means Clustering
# ---------------------------------------------------------------------------

class KMeansModel:
    """
    Clusters occupations into career families using K-Means on occupation
    feature vectors.  The cluster ID can be used to surface related careers.
    """

    def __init__(self, n_clusters: int = 10) -> None:
        self.n_clusters = n_clusters
        self.store: Optional[FeatureStore] = None
        self.km: Optional[KMeans] = None
        self.labels_: Optional[np.ndarray] = None
        self.name = "K-Means Clustering"

    def train(self, store: FeatureStore) -> "KMeansModel":
        self.store = store
        matrix = store.occ_features.matrix
        actual_clusters = min(self.n_clusters, matrix.shape[0])
        self.km = KMeans(
            n_clusters=actual_clusters,
            random_state=42,
            n_init=5,
            max_iter=100,
        )
        self.km.fit(matrix)
        self.labels_ = self.km.labels_
        return self

    def predict_cluster(self, skill_uris: List[str], query_tokens: List[str]) -> int:
        q_vec = self.store.occ_features.query_vector(skill_uris, query_tokens).reshape(1, -1)
        return int(self.km.predict(q_vec)[0])

    def cluster_occupations(self) -> Dict[int, List[str]]:
        """Return dict mapping cluster_id → list of occupation URIs."""
        clusters: Dict[int, List[str]] = {}
        for i, lbl in enumerate(self.labels_):
            clusters.setdefault(int(lbl), [])
            clusters[int(lbl)].append(self.store.doc_ids[i])
        return clusters

    def cluster_label(self, cluster_id: int) -> str:
        """Return the most common ISCO label in a cluster as its name."""
        from collections import Counter
        occ_uris = self.cluster_occupations().get(cluster_id, [])
        labels = [
            self.store.data.occupations.get(u, {}).get("isco_label", "")
            for u in occ_uris
        ]
        if not labels:
            return f"Cluster {cluster_id}"
        return Counter(labels).most_common(1)[0][0]

    def evaluate(self, _test_pairs=None, _k=None) -> Dict:
        """Return inertia as a clustering quality proxy."""
        return {
            "model": self.name,
            "n_clusters": self.n_clusters,
            "inertia": round(float(self.km.inertia_), 2) if self.km else 0,
        }

# ---------------------------------------------------------------------------
# 6. Random Forest
# ---------------------------------------------------------------------------

class RandomForestModel:
    """
    Random forest trained to predict ISCO category from TF-IDF features.
    Feature importances reveal which skill tokens most strongly predict
    each career family, enabling skill importance ranking per occupation.
    """

    def __init__(self, n_estimators: int = 300, max_depth: Optional[int] = None) -> None:
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.store: Optional[FeatureStore] = None
        self.clf: Optional[RandomForestClassifier] = None
        self.le: Optional[LabelEncoder] = None
        self.name = "Random Forest"
        self._metrics: Dict = {}
        self._feature_importances_cache: Optional[np.ndarray] = None

    def _feature_importances(self) -> np.ndarray:
        """Compute and cache the RF mean tree importance without joblib workers."""
        cached = getattr(self, "_feature_importances_cache", None)
        if cached is not None:
            return cached
        if self.clf is None:
            return np.array([], dtype=np.float64)
        tree_importances = [
            tree.feature_importances_
            for tree in self.clf.estimators_
            if tree.tree_.node_count > 1
        ]
        if not tree_importances:
            cached = np.zeros(self.clf.n_features_in_, dtype=np.float64)
        else:
            cached = np.mean(tree_importances, axis=0, dtype=np.float64)
            total = float(cached.sum())
            if total > 0:
                cached /= total
        self._feature_importances_cache = cached
        return cached

    def train(self, store: FeatureStore) -> "RandomForestModel":
        self.store = store
        X = store.tfidf_matrix
        labels = [
            store.data.occupations.get(u, {}).get("isco_label", "Unknown")
            for u in store.doc_ids
        ]
        self.le = LabelEncoder()
        y = self.le.fit_transform(labels)

        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
        self.clf = RandomForestClassifier(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            min_samples_leaf=2,
            class_weight='balanced_subsample',
            max_features='sqrt',
            random_state=42,
            n_jobs=-1,
        )
        self.clf.fit(X_train, y_train)

        y_pred = self.clf.predict(X_test)
        self._metrics = {
            "model": self.name,
            "accuracy": round(accuracy_score(y_test, y_pred), 4),
            "f1_macro": round(f1_score(y_test, y_pred, average="macro", zero_division=0), 4),
            "precision_macro": round(precision_score(y_test, y_pred, average="macro", zero_division=0), 4),
            "recall_macro": round(recall_score(y_test, y_pred, average="macro", zero_division=0), 4),
        }
        return self

    def skill_importance(self, top_n: int = 20) -> List[Tuple[str, float]]:
        """Return top-N (term, importance) pairs from RF feature importances."""
        importances = self._feature_importances()
        terms = self.store.tfidf.feature_names
        pairs = sorted(zip(terms, importances), key=lambda x: -x[1])
        return pairs[:top_n]

    def skill_importance_for_occ(self, occ_uri: str, top_n: int = 10) -> List[Tuple[str, float]]:
        """
        Return top-N skill tokens relevant to a specific occupation,
        weighted by both RF importances and that occupation's TF-IDF values.
        """
        occ_row = None
        for i, uid in enumerate(self.store.doc_ids):
            if uid == occ_uri:
                occ_row = self.store.tfidf_matrix[i]
                break
        if occ_row is None:
            return self.skill_importance(top_n)
        combined = occ_row * self._feature_importances()
        terms = self.store.tfidf.feature_names
        pairs = sorted(zip(terms, combined), key=lambda x: -x[1])
        return [(t, round(float(w), 6)) for t, w in pairs[:top_n]]

    def predict(self, skill_uris: List[str], query_tokens: List[str]) -> str:
        q_vec = self.store.tfidf.transform_query(query_tokens)
        pred = self.clf.predict(q_vec)
        return self.le.inverse_transform(pred)[0]

    def evaluate(self, _=None, _k=None) -> Dict:
        return self._metrics

# ---------------------------------------------------------------------------
# 7. Linear Regression
# ---------------------------------------------------------------------------

class LinearRegressionModel:
    """
    Predicts an approximate salary band index (0–4) from skill-count features.

    Since the ESCO dataset does not include salary data, we generate a
    synthetic label that correlates with:
    - Number of essential skills (more skills → higher band)
    - ISCO major group (Managers/Professionals → higher band)
    - Skill reuse level (sector-specific → higher band)

    This demonstrates the regression pipeline; in production the model
    would be retrained on real salary survey data.
    """

    SALARY_BANDS = [
        "Entry (<$30k)",
        "Junior ($30k–$50k)",
        "Mid ($50k–$80k)",
        "Senior ($80k–$120k)",
        "Expert (>$120k)",
    ]
    ISCO_BAND = {
        "Managers": 3,
        "Professionals": 3,
        "Technicians & Associate Professionals": 2,
        "Clerical Support Workers": 1,
        "Services & Sales Workers": 1,
        "Agricultural Workers": 0,
        "Craft & Related Trades": 1,
        "Plant & Machine Operators": 1,
        "Elementary Occupations": 0,
        "Armed Forces": 2,
        "Unknown": 1,
    }

    def __init__(self) -> None:
        self.store: Optional[FeatureStore] = None
        self.reg: Optional[SKLinearRegression] = None
        self.name = "Linear Regression"
        self._metrics: Dict = {}

    def _make_features(self, store: FeatureStore) -> Tuple[np.ndarray, np.ndarray]:
        rows = []
        targets = []
        for occ_uri in store.doc_ids:
            occ = store.data.occupations.get(occ_uri, {})
            n_essential = len(occ.get("essential_skills", []))
            n_optional = len(occ.get("optional_skills", []))
            isco_band = self.ISCO_BAND.get(occ.get("isco_label", "Unknown"), 1)
            # Synthetic salary band: base on isco_band + skill count scaled
            skill_score = min((n_essential + n_optional * 0.5) / 20.0, 1.5)
            raw = isco_band + skill_score
            rows.append([n_essential, n_optional, isco_band, skill_score])
            targets.append(min(raw, 4.0))
        return np.array(rows, dtype=np.float32), np.array(targets, dtype=np.float32)

    def train(self, store: FeatureStore) -> "LinearRegressionModel":
        self.store = store
        X, y = self._make_features(store)
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        self.reg = SKLinearRegression()
        self.reg.fit(X_train, y_train)
        y_pred = self.reg.predict(X_test)
        from sklearn.metrics import r2_score, mean_absolute_error
        self._metrics = {
            "model": self.name,
            "r2": round(float(r2_score(y_test, y_pred)), 4),
            "mae": round(float(mean_absolute_error(y_test, y_pred)), 4),
        }
        return self

    def predict_salary(self, skill_uris: List[str]) -> Dict:
        """Return predicted salary band for a set of skill URIs."""
        n_essential = sum(
            1 for u in skill_uris
            if u in self.store.data.skills and
            self.store.data.skills[u].get("reuse_level", "") in ("sector-specific", "occupation-specific")
        )
        n_optional = len(skill_uris) - n_essential
        isco_band = 2  # default mid
        skill_score = min((n_essential + n_optional * 0.5) / 20.0, 1.5)
        X = np.array([[n_essential, n_optional, isco_band, skill_score]], dtype=np.float32)
        raw = float(self.reg.predict(X)[0])
        band_idx = max(0, min(4, round(raw)))
        return {
            "band_index": band_idx,
            "band_label": self.SALARY_BANDS[band_idx],
            "raw_score": round(raw, 2),
        }

    def evaluate(self, _=None, _k=None) -> Dict:
        return self._metrics

# ---------------------------------------------------------------------------
# 10. MLP Neural Network
# ---------------------------------------------------------------------------

class MLPModel:
    """
    Multi-layer perceptron (sklearn MLPClassifier) trained to predict ISCO
    career category from TF-IDF occupation features.

    Architecture: 256 → 128 → n_classes  with ReLU activations.
    Also supports recommendation by computing class probabilities and mapping
    back to occupations in those classes.
    """

    def __init__(self) -> None:
        self.store: Optional[FeatureStore] = None
        self.clf: Optional[MLPClassifier] = None
        self.le: Optional[LabelEncoder] = None
        self.name = "MLP Neural Network"
        self._metrics: Dict = {}
        # Occupation→class proba cached after training
        self._occ_scores: Optional[np.ndarray] = None

    def train(self, store: FeatureStore) -> "MLPModel":
        self.store = store
        X = store.tfidf_matrix
        labels = [
            store.data.occupations.get(u, {}).get("isco_label", "Unknown")
            for u in store.doc_ids
        ]
        self.le = LabelEncoder()
        y = self.le.fit_transform(labels)

        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        self.clf = MLPClassifier(
            hidden_layer_sizes=(256, 128),
            activation="relu",
            max_iter=100,
            random_state=42,
            early_stopping=True,
            validation_fraction=0.1,
            n_iter_no_change=10,
        )
        self.clf.fit(X_train, y_train)

        y_pred = self.clf.predict(X_test)
        self._metrics = {
            "model": self.name,
            "accuracy": round(accuracy_score(y_test, y_pred), 4),
            "f1_macro": round(f1_score(y_test, y_pred, average="macro", zero_division=0), 4),
            "precision_macro": round(precision_score(y_test, y_pred, average="macro", zero_division=0), 4),
            "recall_macro": round(recall_score(y_test, y_pred, average="macro", zero_division=0), 4),
        }

        # Pre-compute occupation scores (class probabilities → proxy for relevance)
        # Score each occupation by the probability of being in its own class
        # We use this as a per-occupation "MLP confidence" for recommendation
        all_proba = self.clf.predict_proba(store.tfidf_matrix)  # (n_occs, n_classes)
        occ_class = y  # each occupation's true class index
        self._occ_scores = np.array([all_proba[i, occ_class[i]] for i in range(len(occ_class))], dtype=np.float32)
        return self

    def recommend(self, skill_uris: List[str], query_tokens: List[str], k: int = 10) -> List[Tuple[str, float]]:
        """Rank occupations using class probability and TF-IDF cosine similarity."""
        q_vec = self.store.tfidf.transform_query(query_tokens)
        proba = self.clf.predict_proba(q_vec)[0]

        labels = [
            self.store.data.occupations.get(u, {}).get("isco_label", "Unknown")
            for u in self.store.doc_ids
        ]
        class_to_idx = {label: i for i, label in enumerate(self.le.classes_)}
        occ_labels = np.array([class_to_idx.get(label, 0) for label in labels])

        matrix = self.store.tfidf_matrix
        q = q_vec[0]
        q_norm = np.linalg.norm(q)
        row_norms = np.linalg.norm(matrix, axis=1)
        denominator = np.maximum(row_norms * q_norm, 1e-12)
        similarities = (matrix @ q) / denominator
        similarities = np.clip(similarities, 0.0, 1.0)

        scores = proba[occ_labels] * similarities
        return _top_k(scores, self.store.doc_ids, k)

    def evaluate(self, _=None, _k=None) -> Dict:
        return self._metrics

# ---------------------------------------------------------------------------
# 11. Deep MLP — hand-written from numpy (no sklearn / no framework)
# ---------------------------------------------------------------------------

class DeepMLPModel:
    """
    Deep Multi-Layer Perceptron built entirely from numpy.

    Architecture
    ------------
    Input(4000 TF-IDF) → Dense(256) → ReLU → Dropout(0.3)
                       → Dense(128) → ReLU → Dropout(0.3)
                       → Dense(64)  → ReLU
                       → Dense(n_classes) → Softmax

    Training
    --------
    - Loss      : Cross-entropy
    - Optimiser : Mini-batch Gradient Descent with momentum
    - Regularisation : Dropout (training only) + L2 weight decay
    - Early stopping on validation loss

    Why from scratch?
    -----------------
    Every operation — forward pass, backpropagation, weight update — is
    written explicitly so the architecture and learning process are fully
    transparent and explainable.
    """

    def __init__(
        self,
        hidden: tuple = (256, 128, 64),
        lr: float = 0.01,
        epochs: int = 30,
        batch_size: int = 64,
        dropout: float = 0.3,
        l2: float = 1e-4,
        patience: int = 5,
    ) -> None:
        self.hidden      = hidden
        self.lr          = lr
        self.epochs      = epochs
        self.batch_size  = batch_size
        self.dropout     = dropout
        self.l2          = l2
        self.patience    = patience
        self.name        = "Deep MLP (numpy)"

        # Weights & biases — initialised in train()
        self.weights:  List[np.ndarray] = []
        self.biases:   List[np.ndarray] = []
        self.vW:       List[np.ndarray] = []   # momentum buffers
        self.vB:       List[np.ndarray] = []

        self.le: Optional[LabelEncoder] = None
        self.store: Optional[FeatureStore] = None
        self._occ_scores: Optional[np.ndarray] = None
        self._metrics: Dict = {}

    # -- weight initialisation -------------------------------------------

    def _init_weights(self, layer_sizes: List[int]) -> None:
        rng = np.random.default_rng(42)
        self.weights, self.biases = [], []
        self.vW, self.vB = [], []
        for i in range(len(layer_sizes) - 1):
            fan_in  = layer_sizes[i]
            fan_out = layer_sizes[i + 1]
            # He initialisation (good for ReLU)
            std = np.sqrt(2.0 / fan_in)
            W = rng.normal(0, std, (fan_in, fan_out)).astype(np.float32)
            b = np.zeros(fan_out, dtype=np.float32)
            self.weights.append(W)
            self.biases.append(b)
            self.vW.append(np.zeros_like(W))
            self.vB.append(np.zeros_like(b))

    # -- activation functions --------------------------------------------

    @staticmethod
    def _relu(x: np.ndarray) -> np.ndarray:
        return np.maximum(0.0, x)

    @staticmethod
    def _relu_grad(x: np.ndarray) -> np.ndarray:
        return (x > 0).astype(np.float32)

    @staticmethod
    def _softmax(x: np.ndarray) -> np.ndarray:
        x = x - x.max(axis=1, keepdims=True)   # numerical stability
        e = np.exp(x)
        return e / e.sum(axis=1, keepdims=True)

    # -- dropout ---------------------------------------------------------

    def _dropout_mask(self, shape: tuple, rate: float, training: bool) -> np.ndarray:
        if not training or rate == 0:
            return np.ones(shape, dtype=np.float32)
        rng = np.random.default_rng()
        mask = (rng.random(shape) > rate).astype(np.float32)
        return mask / (1.0 - rate)   # inverted dropout

    # -- forward pass ----------------------------------------------------

    def _forward(self, X: np.ndarray, training: bool = False):
        """Return (activations, pre_activations, dropout_masks)."""
        activations   = [X]
        pre_acts      = []
        dropout_masks = []

        for i, (W, b) in enumerate(zip(self.weights, self.biases)):
            z = activations[-1] @ W + b
            pre_acts.append(z)
            is_last = (i == len(self.weights) - 1)
            if is_last:
                a = self._softmax(z)
                dropout_masks.append(None)
            else:
                a = self._relu(z)
                mask = self._dropout_mask(a.shape, self.dropout, training)
                a = a * mask
                dropout_masks.append(mask)
            activations.append(a)
        return activations, pre_acts, dropout_masks

    # -- loss ------------------------------------------------------------

    @staticmethod
    def _cross_entropy(probs: np.ndarray, y: np.ndarray) -> float:
        n = len(y)
        log_p = -np.log(probs[np.arange(n), y] + 1e-9)
        return float(log_p.mean())

    # -- backward pass ---------------------------------------------------

    def _backward(
        self,
        activations: List[np.ndarray],
        pre_acts:    List[np.ndarray],
        masks:       List[np.ndarray],
        y:           np.ndarray,
    ) -> tuple:
        """Return (grad_W, grad_b) lists via backpropagation."""
        n      = len(y)
        grad_W = [np.zeros_like(W) for W in self.weights]
        grad_b = [np.zeros_like(b) for b in self.biases]

        # Output layer delta (softmax + cross-entropy combined gradient)
        delta = activations[-1].copy()
        delta[np.arange(n), y] -= 1.0
        delta /= n

        for i in reversed(range(len(self.weights))):
            grad_W[i] = activations[i].T @ delta + self.l2 * self.weights[i]
            grad_b[i] = delta.sum(axis=0)
            if i > 0:
                delta = delta @ self.weights[i].T
                delta *= self._relu_grad(pre_acts[i - 1])
                if masks[i - 1] is not None:
                    delta *= masks[i - 1]
        return grad_W, grad_b

    # -- weight update (SGD + momentum) ----------------------------------

    def _update(self, grad_W: list, grad_b: list, momentum: float = 0.9) -> None:
        for i in range(len(self.weights)):
            self.vW[i] = momentum * self.vW[i] - self.lr * grad_W[i]
            self.vB[i] = momentum * self.vB[i] - self.lr * grad_b[i]
            self.weights[i] += self.vW[i]
            self.biases[i]  += self.vB[i]

    # -- training loop ---------------------------------------------------

    def train(self, store: FeatureStore) -> "DeepMLPModel":
        self.store = store
        # Use dense TF-IDF matrix (truncated to 4000 features)
        X_full = store.tfidf_matrix.astype(np.float32)
        labels = [
            store.data.occupations.get(u, {}).get("isco_label", "Unknown")
            for u in store.doc_ids
        ]
        self.le = LabelEncoder()
        y_full  = self.le.fit_transform(labels).astype(np.int32)

        n_in      = X_full.shape[1]
        n_classes = len(self.le.classes_)
        layer_sizes = [n_in] + list(self.hidden) + [n_classes]
        self._init_weights(layer_sizes)

        # 80 / 20 split
        idx        = np.random.default_rng(42).permutation(len(y_full))
        split      = int(0.8 * len(idx))
        tr_idx, te_idx = idx[:split], idx[split:]
        X_tr, y_tr = X_full[tr_idx], y_full[tr_idx]
        X_te, y_te = X_full[te_idx], y_full[te_idx]

        best_val_loss = float("inf")
        best_weights = None
        best_biases = None
        no_improve    = 0
        rng           = np.random.default_rng(42)

        for epoch in range(self.epochs):
            # Shuffle training data
            perm  = rng.permutation(len(X_tr))
            X_sh, y_sh = X_tr[perm], y_tr[perm]

            # Mini-batch SGD
            for start in range(0, len(X_sh), self.batch_size):
                Xb = X_sh[start: start + self.batch_size]
                yb = y_sh[start: start + self.batch_size]
                acts, pre, masks = self._forward(Xb, training=True)
                gW, gb = self._backward(acts, pre, masks, yb)
                self._update(gW, gb)

            # Validation loss
            acts_val, _, _ = self._forward(X_te, training=False)
            val_loss = self._cross_entropy(acts_val[-1], y_te)

            # Early stopping
            if val_loss < best_val_loss - 1e-4:
                best_val_loss = val_loss
                best_weights = [w.copy() for w in self.weights]
                best_biases = [b.copy() for b in self.biases]
                no_improve    = 0
            else:
                no_improve += 1
            if no_improve >= self.patience:
                print(f"[DeepMLP] Early stop at epoch {epoch+1}/{self.epochs} — val_loss={val_loss:.4f}")
                break

        # Restore the best validation weights
        if best_weights is not None:
            self.weights = best_weights
            self.biases = best_biases

        # Final metrics
        acts_te, _, _ = self._forward(X_te, training=False)
        y_pred        = acts_te[-1].argmax(axis=1)
        self._metrics = {
            "model":    self.name,
            "accuracy": round(float((y_pred == y_te).mean()), 4),
            "f1_macro": round(float(f1_score(y_te, y_pred, average="macro", zero_division=0)), 4),
            "val_loss": round(float(best_val_loss), 4),
            "architecture": f"TF-IDF({n_in}) → " + " → ".join(str(h) for h in self.hidden) + f" → Softmax({n_classes})",
            "params": sum(W.size + b.size for W, b in zip(self.weights, self.biases)),
        }

        # Pre-compute occupation scores for recommendation
        acts_all, _, _ = self._forward(X_full, training=False)
        proba_all      = acts_all[-1]
        occ_classes    = y_full
        self._occ_scores = np.array(
            [proba_all[i, occ_classes[i]] for i in range(len(occ_classes))],
            dtype=np.float32,
        )
        return self

    # -- recommendation --------------------------------------------------

    def recommend(
        self, skill_uris: List[str], query_tokens: List[str], k: int = 10
    ) -> List[Tuple[str, float]]:
        """Rank occupations using class probability and TF-IDF cosine similarity."""
        q_vec = self.store.tfidf.transform_query(query_tokens).astype(np.float32)
        acts, _, _ = self._forward(q_vec, training=False)
        proba = acts[-1][0]

        labels = [
            self.store.data.occupations.get(u, {}).get("isco_label", "Unknown")
            for u in self.store.doc_ids
        ]
        class_to_idx = {label: i for i, label in enumerate(self.le.classes_)}
        occ_labels = np.array([class_to_idx.get(label, 0) for label in labels])

        matrix = self.store.tfidf_matrix
        q = q_vec[0]
        q_norm = np.linalg.norm(q)
        row_norms = np.linalg.norm(matrix, axis=1)
        denominator = np.maximum(row_norms * q_norm, 1e-12)
        similarities = (matrix @ q) / denominator
        similarities = np.clip(similarities, 0.0, 1.0)

        scores = proba[occ_labels] * similarities
        return _top_k(scores, self.store.doc_ids, k)

    def evaluate(self, _=None, _k=None) -> Dict:
        return self._metrics

# ---------------------------------------------------------------------------
# 12. Hybrid Recommender
# ---------------------------------------------------------------------------

class HybridRecommender:
    """
    Weighted ensemble of:
    - CosineSimilarityModel  (weight 0.35)
    - KNNModel               (weight 0.30)
    - MLPModel               (weight 0.20)
    - DeepMLPModel           (weight 0.10)
    - Word2VecModel          (weight 0.05)

    Scores are combined via Reciprocal Rank Fusion + skill-overlap bonus.
    """

    WEIGHTS = {"cosine": 0.35, "knn": 0.30, "mlp": 0.20, "deep_mlp": 0.10, "w2v": 0.05}

    def __init__(self) -> None:
        self.cosine:    Optional[CosineSimilarityModel] = None
        self.knn:       Optional[KNNModel]              = None
        self.mlp:       Optional[MLPModel]              = None
        self.deep_mlp:  Optional[DeepMLPModel]          = None
        self.w2v:       Optional[Word2VecModel]         = None
        self.store:     Optional[FeatureStore]          = None
        self.name = "Hybrid Recommender"

    def train(
        self,
        store:    FeatureStore,
        cosine:   CosineSimilarityModel,
        knn:      KNNModel,
        mlp:      MLPModel,
        deep_mlp: DeepMLPModel,
        w2v:      Optional[Word2VecModel] = None,
    ) -> "HybridRecommender":
        self.store    = store
        self.cosine   = cosine
        self.knn      = knn
        self.mlp      = mlp
        self.deep_mlp = deep_mlp
        self.w2v      = w2v
        return self

    @staticmethod
    def _normalise(pairs: List[Tuple[str, float]], all_uris: List[str]) -> Dict[str, float]:
        """Convert sparse top-k list → full uri→score dict, normalised to [0,1]."""
        score_map = {uri: s for uri, s in pairs}
        if not score_map:
            return {u: 0.0 for u in all_uris}
        max_s = max(score_map.values()) or 1.0
        return {u: score_map.get(u, 0.0) / max_s for u in all_uris}

    def recommend(
        self,
        skill_uris: List[str],
        query_tokens: List[str],
        k: int = 10,
        all_k: int = 50,
    ) -> List[Tuple[str, float]]:
        """Combine model rankings using weighted Reciprocal Rank Fusion."""
        all_uris = self.store.doc_ids
        candidate_count = len(all_uris)

        # Build skill-overlap scores: occupations that share more skills with the
        # user get a bonus, ensuring relevant jobs surface even if they are
        # textually distant from the query tokens.
        user_skill_set = set(skill_uris)
        overlap_scores: Dict[str, float] = {}
        if user_skill_set:
            for uri in all_uris:
                occ_skills = set(self.store.data.occ_skills.get(uri, []))
                n_occ = len(occ_skills) or 1
                shared = len(occ_skills & user_skill_set)
                overlap_scores[uri] = shared / n_occ  # Jaccard numerator normalised by occ size

        ranked_lists = [
            (self.WEIGHTS["cosine"],   self.cosine.recommend(skill_uris, query_tokens, candidate_count)),
            (self.WEIGHTS["knn"],      self.knn.recommend(skill_uris, query_tokens, candidate_count)),
            (self.WEIGHTS["mlp"],      self.mlp.recommend(skill_uris, query_tokens, candidate_count)),
            (self.WEIGHTS["deep_mlp"], self.deep_mlp.recommend(skill_uris, query_tokens, candidate_count)),
        ]
        if self.w2v is not None:
            ranked_lists.append(
                (self.WEIGHTS["w2v"], self.w2v.recommend(skill_uris, query_tokens, candidate_count))
            )

        rrf_constant = 60
        combined = {uri: 0.0 for uri in all_uris}

        for weight, ranking in ranked_lists:
            for rank, (uri, score) in enumerate(ranking, start=1):
                combined[uri] += weight / (rrf_constant + rank)

        # Blend RRF score with skill-overlap bonus (20% weight)
        if overlap_scores:
            max_overlap = max(overlap_scores.values()) or 1.0
            for uri in all_uris:
                norm_overlap = overlap_scores.get(uri, 0.0) / max_overlap
                combined[uri] = 0.80 * combined[uri] + 0.20 * norm_overlap

        max_score = max(combined.values(), default=0.0)
        if max_score > 0:
            combined = {uri: score / max_score for uri, score in combined.items()}

        return sorted(combined.items(), key=lambda item: item[1], reverse=True)[:k]

    def evaluate(self, test_pairs: List[Tuple[List[str], str]], k: int = 5) -> Dict:
        hits = 0
        for skill_uris, true_uri in test_pairs:
            tokens: List[str] = []
            for u in skill_uris:
                if u in self.store.data.skills:
                    tokens += _tokenise(self.store.data.skills[u]["label"])
            top = [uri for uri, _ in self.recommend(skill_uris, tokens, k)]
            if true_uri in top:
                hits += 1
        p_at_k = hits / max(len(test_pairs) * k, 1)
        hit_rate = hits / max(len(test_pairs), 1)
        return {"model": self.name, "precision_at_k": round(p_at_k, 4), "hit_rate_at_k": round(hit_rate, 4), "k": k}

# ---------------------------------------------------------------------------
# 12. XAI Explainer
# ---------------------------------------------------------------------------

class XAIExplainer:
    """
    Explains why an occupation was recommended by decomposing the match score
    into contributing factors:

    - Matching skills (which of the user's skills are required by the job)
    - Missing skills (which essential skills are absent from user profile)
    - Skill importance weights (from Random Forest feature importances)
    - Occupation career family from ESCO metadata
    - TF-IDF term overlap (top matching terms)
    """

    def __init__(self) -> None:
        self.store: Optional[FeatureStore]    = None
        self.rf:    Optional[RandomForestModel] = None
        self.name = "XAI Explainer"

    def attach(
        self,
        store: FeatureStore,
        rf: RandomForestModel,
    ) -> "XAIExplainer":
        self.store = store
        self.rf = rf
        return self

    def explain(
        self,
        occ_uri: str,
        user_skill_uris: List[str],
        match_score: float,
    ) -> Dict:
        """
        Return a dict explaining the recommendation for occ_uri.

        Returns
        -------
        {
          "occupation": str,
          "match_score": float,
          "career_family": str,
          "matching_skills": [{"label": str, "importance": float}],
          "missing_essential": [str],
          "top_tfidf_terms": [str],
          "skill_importance_rank": [{"term": str, "importance": float}],
          "explanation_text": str
        }
        """
        data = self.store.data
        occ = data.occupations.get(occ_uri, {})
        occ_label = occ.get("label", occ_uri)
        career_family = occ.get("isco_label", "Unknown")

        # Matching skills
        required = set(data.occ_skills.get(occ_uri, []))
        essential = set(data.occ_essential.get(occ_uri, []))
        user_set = set(user_skill_uris)

        matched_uris = required & user_set
        missing_essential = essential - user_set

        # Skill importance from RF
        occ_importance = dict(self.rf.skill_importance_for_occ(occ_uri, top_n=20))

        matched_with_imp = []
        for u in matched_uris:
            skill = data.skills.get(u, {})
            label = skill.get("label", u)
            # Find importance by label tokens
            imp = max(
                (occ_importance.get(t, 0.0) for t in _tokenise(label)),
                default=0.0,
            )
            matched_with_imp.append({"label": label, "importance": round(imp, 6)})
        matched_with_imp.sort(key=lambda x: -x["importance"])

        missing_labels = [
            data.skills.get(u, {}).get("label", u) for u in list(missing_essential)[:10]
        ]

        # Top TF-IDF terms
        occ_row_idx = None
        for i, uid in enumerate(self.store.doc_ids):
            if uid == occ_uri:
                occ_row_idx = i
                break
        top_terms: List[str] = []
        if occ_row_idx is not None:
            row = self.store.tfidf_matrix[occ_row_idx]
            top_term_idx = np.argsort(row)[::-1][:8]
            top_terms = [self.store.tfidf.feature_names[i] for i in top_term_idx if row[i] > 0]

        # Skill importance rank
        si_rank = [
            {"term": t, "importance": round(float(w), 6)}
            for t, w in self.rf.skill_importance_for_occ(occ_uri, top_n=8)
        ]

        # Natural language explanation
        match_pct = round(match_score * 100, 1)
        n_matched = len(matched_uris)
        n_required = len(required)
        pct_covered = round(n_matched / max(n_required, 1) * 100, 1)

        explanation_text = (
            f"'{occ_label}' has a Skill Match Score of {match_pct}%, based on rarity-weighted profile coverage and essential-skill coverage; optional-only matches are discounted. "
            f"Raw catalogue coverage: {n_matched} of {n_required} linked skills ({pct_covered}%). "
            f"This role falls in the '{career_family}' career family. "
        )
        if matched_with_imp:
            top_match = matched_with_imp[0]["label"]
            explanation_text += f"Your strongest matching skill is '{top_match}'. "
        if missing_labels:
            explanation_text += f"Key skills to acquire: {', '.join(missing_labels[:3])}."

        return {
            "occupation": occ_label,
            "occupation_uri": occ_uri,
            "match_score": round(match_score, 4),
            "career_family": career_family,
            "matching_skills": matched_with_imp[:10],
            "missing_essential": missing_labels,
            "top_tfidf_terms": top_terms,
            "skill_importance_rank": si_rank,
            "explanation_text": explanation_text,
        }

# ---------------------------------------------------------------------------
# ModelRegistry — trains and stores all models, cached to disk
# ---------------------------------------------------------------------------

class ModelRegistry:
    """
    Single entry point that trains all models and provides access to them.

    Usage
    -----
    registry = ModelRegistry.load_or_train(store)
    """

    def __init__(self) -> None:
        self.w2v_model       = Word2VecModel()
        self.cosine_model    = CosineSimilarityModel()
        self.knn_model       = KNNModel()
        self.kmeans_model    = KMeansModel()
        self.rf_model        = RandomForestModel()
        self.lr_model        = LinearRegressionModel()
        self.mlp_model       = MLPModel()
        self.deep_mlp_model  = DeepMLPModel()
        self.hybrid          = HybridRecommender()
        self.xai             = XAIExplainer()

    def train_all(self, store: FeatureStore) -> "ModelRegistry":
        print("[ModelRegistry] Training Word2Vec model …")
        self.w2v_model.train(store)
        print("[ModelRegistry] Training Cosine Similarity model …")
        self.cosine_model.train(store)
        print("[ModelRegistry] Training KNN model …")
        self.knn_model.train(store)
        print("[ModelRegistry] Training K-Means model …")
        self.kmeans_model.train(store)
        print("[ModelRegistry] Training Random Forest …")
        self.rf_model.train(store)
        print("[ModelRegistry] Training Linear Regression …")
        self.lr_model.train(store)
        print("[ModelRegistry] Training MLP …")
        self.mlp_model.train(store)
        print("[ModelRegistry] Training Deep MLP (numpy) …")
        self.deep_mlp_model.train(store)
        print("[ModelRegistry] Assembling Hybrid Recommender …")
        self.hybrid.train(store, self.cosine_model, self.knn_model,
                          self.mlp_model, self.deep_mlp_model, self.w2v_model)
        print("[ModelRegistry] Attaching XAI Explainer …")
        self.xai.attach(store, self.rf_model)
        print("[ModelRegistry] All models trained.")
        return self

    def _make_test_pairs(self, n: int = 50) -> List[Tuple[List[str], str]]:
        """
        Build reproducible retrieval test pairs.
        Each query uses a random subset of essential skills,
        while keeping at least one essential skill hidden.
        """
        store = self.cosine_model.store
        if store is None:
            return []

        import random
        rng = random.Random(42)

        candidates = [
            (uri, list(store.data.occ_essential.get(uri, [])))
            for uri in store.doc_ids
            if len(store.data.occ_essential.get(uri, [])) >= 3
        ]

        sampled = rng.sample(candidates, min(n, len(candidates)))

        pairs = []
        for occ_uri, skill_uris in sampled:
            rng.shuffle(skill_uris)

            query_size = max(2, int(len(skill_uris) * 0.7))
            query_size = min(query_size, len(skill_uris) - 1)

            query_skills = skill_uris[:query_size]
            pairs.append((query_skills, occ_uri))

        return pairs
    def benchmark(self) -> List[Dict]:
        """Return evaluation metrics for all active models. Results are cached after first call."""
        if hasattr(self, "_cached_benchmark"):
            return self._cached_benchmark
        test_pairs = self._make_test_pairs(50)
        result = [
            self.cosine_model.evaluate(test_pairs),
            self.knn_model.evaluate(test_pairs),
            self.kmeans_model.evaluate(),
            self.rf_model.evaluate(),
            self.lr_model.evaluate(),
            self.mlp_model.evaluate(),
            self.deep_mlp_model.evaluate(),
            self.hybrid.evaluate(test_pairs),
        ]
        self._cached_benchmark = result
        return result

    # ------------------------------------------------------------------
    def save(self, path: str = CACHE_PATH) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as fh:
            pickle.dump(self, fh, protocol=4)
        print(f"[ModelRegistry] Saved to {path}")

    @classmethod
    def load(cls, path: str = CACHE_PATH) -> "ModelRegistry":
        with open(path, "rb") as fh:
            obj = pickle.load(fh)
        print(f"[ModelRegistry] Loaded from {path}")
        return obj

    @classmethod
    def load_or_train(cls, store: FeatureStore, force_retrain: bool = False) -> "ModelRegistry":
        if not force_retrain and os.path.exists(CACHE_PATH):
            try:
                return cls.load(CACHE_PATH)
            except Exception as exc:
                print(f"[ModelRegistry] Cache load failed ({exc}), retraining …")
        reg = cls().train_all(store)
        reg.save(CACHE_PATH)
        return reg

if __name__ == "__main__":
    from feature_engineering import FeatureStore
    store = FeatureStore.load_or_build()
    registry = ModelRegistry.load_or_train(store)
    print("\n=== Benchmark ===")
    for m in registry.benchmark():
        print(m)
