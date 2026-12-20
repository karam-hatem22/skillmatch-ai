"""
feature_engineering.py
=======================
Builds numerical feature representations for occupations and skills:

1. TF-IDF matrix  — sparse term-frequency / inverse-document-frequency vectors
                    built from occupation descriptions + skill labels.
2. Word2Vec        — 50-dimensional dense skill embeddings trained from scratch
                    using CBOW (Continuous Bag of Words) with numpy only.
3. Occupation vectors — binary skill-presence + TF-IDF weight hybrid,
                        one row per occupation.
4. Normalization   — L2-normalises all vectors so cosine distance = dot product.
"""

import math
import os
import re
import pickle
from collections import Counter, defaultdict
from typing import Dict, List, Optional, Tuple

import numpy as np

from data_loader import ESCOData, get_data

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
W2V_DIM = 50          # Word2Vec embedding dimension
W2V_WINDOW = 2        # CBOW context window (each side)
W2V_EPOCHS = 3        # training epochs
W2V_LEARNING_RATE = 0.025
W2V_MIN_COUNT = 2     # ignore tokens with freq < this
W2V_NEG_SAMPLES = 5   # negative samples per positive pair (negative sampling)

TFIDF_MAX_FEATURES = 4000   # top N terms by TF-IDF score
TFIDF_MIN_DF = 2            # ignore terms appearing in fewer docs

_HERE = os.path.dirname(os.path.abspath(__file__))
CACHE_DIR = os.path.join(_HERE, "cache")


# ---------------------------------------------------------------------------
# Text utilities
# ---------------------------------------------------------------------------

def _tokenise(text: str) -> List[str]:
    """Lowercase, remove punctuation, split on whitespace."""
    text = text.lower()
    text = re.sub(r"[^a-z0-9 ]", " ", text)
    return [t for t in text.split() if len(t) > 1]


def _corpus_from_esco(data: ESCOData) -> Tuple[List[str], List[List[str]]]:
    """
    Build a text corpus from occupation descriptions + skill label sequences.

    Returns
    -------
    doc_ids : list of occupation URIs (same order as documents)
    documents : list of token lists, one per occupation
    """
    doc_ids: List[str] = []
    documents: List[List[str]] = []

    for occ_uri, occ in data.occupations.items():
        # Description text
        base_text = occ.get("description", "") + " " + occ.get("label", "")
        # Append skill labels and descriptions
        skill_tokens: List[str] = []
        for s_uri in data.occ_skills.get(occ_uri, []):
            if s_uri in data.skills:
                skill = data.skills[s_uri]
                skill_text = (
                    skill.get("label", "") + " " +
                    skill.get("description", "")
                )
                skill_tokens += _tokenise(skill_text)

        tokens = _tokenise(base_text) + skill_tokens
        if tokens:
            doc_ids.append(occ_uri)
            documents.append(tokens)

    return doc_ids, documents


# ---------------------------------------------------------------------------
# TF-IDF
# ---------------------------------------------------------------------------

class TFIDFVectorizer:
    """
    TF-IDF vectorizer implemented with plain Python + numpy.

    Fit on a list of token-lists; transform returns a 2D numpy array
    of shape (n_docs, n_features).
    """

    def __init__(
        self,
        max_features: int = TFIDF_MAX_FEATURES,
        min_df: int = TFIDF_MIN_DF,
    ) -> None:
        self.max_features = max_features
        self.min_df = min_df
        self.vocab: Dict[str, int] = {}       # term → column index
        self.idf: np.ndarray = np.array([])   # idf weights, shape (vocab_size,)
        self.feature_names: List[str] = []

    # ------------------------------------------------------------------
    def fit(self, documents: List[List[str]]) -> "TFIDFVectorizer":
        """Compute vocabulary using corpus frequency and IDF weights."""
        n_docs = len(documents)

        df: Counter = Counter()
        tf_total: Counter = Counter()

        for doc in documents:
            df.update(set(doc))
            tf_total.update(doc)

        eligible = {
            t: c for t, c in df.items()
            if c >= self.min_df
        }

        # Select terms using a balanced TF-IDF importance score
        scores = {
            t: (tf_total[t] / max(n_docs, 1))
               * (math.log((1 + n_docs) / (1 + c)) + 1.0)
            for t, c in eligible.items()
        }

        selected = sorted(
            scores,
            key=lambda t: (-scores[t], t)
        )[:self.max_features]

        self.feature_names = selected
        self.vocab = {t: i for i, t in enumerate(selected)}
        self.idf = np.array([
            math.log((1 + n_docs) / (1 + eligible[t])) + 1.0
            for t in selected
        ], dtype=np.float32)

        return self
    # ------------------------------------------------------------------
    def transform(self, documents: List[List[str]]) -> np.ndarray:
        """Transform a list of token-lists into a TF-IDF matrix."""
        n = len(documents)
        m = len(self.vocab)
        matrix = np.zeros((n, m), dtype=np.float32)
        for i, doc in enumerate(documents):
            if not doc:
                continue
            tf: Counter = Counter(doc)
            doc_len = len(doc)
            for term, count in tf.items():
                j = self.vocab.get(term)
                if j is not None:
                    tf_val = count / doc_len
                    matrix[i, j] = tf_val * self.idf[j]
        # L2 normalise rows
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return matrix / norms

    # ------------------------------------------------------------------
    def fit_transform(self, documents: List[List[str]]) -> np.ndarray:
        self.fit(documents)
        return self.transform(documents)

    # ------------------------------------------------------------------
    def transform_query(self, tokens: List[str]) -> np.ndarray:
        """Transform a single query token list into a 1×vocab vector."""
        return self.transform([tokens])


# ---------------------------------------------------------------------------
# Word2Vec (CBOW, numpy only)
# ---------------------------------------------------------------------------

class Word2VecCBOW:
    """
    Continuous Bag-of-Words Word2Vec trained with numpy using Negative Sampling.

    Architecture
    ------------
    - Input  : average of context word embeddings from W1  (input matrix)
    - Output : binary sigmoid prediction for positive/negative target pairs
    - Loss   : binary cross-entropy with negative sampling (k=5 negatives)
    - Training is O(k) per step instead of O(V), making it feasible at scale.
    - The final skill embeddings are the rows of W1 (input embeddings).

    Negative sampling distribution: unigram^(3/4) as in the original paper.
    """

    def __init__(
        self,
        dim: int = W2V_DIM,
        window: int = W2V_WINDOW,
        epochs: int = W2V_EPOCHS,
        lr: float = W2V_LEARNING_RATE,
        min_count: int = W2V_MIN_COUNT,
        n_neg: int = W2V_NEG_SAMPLES,
    ) -> None:
        self.dim = dim
        self.window = window
        self.epochs = epochs
        self.lr = lr
        self.min_count = min_count
        self.n_neg = n_neg

        self.vocab: Dict[str, int] = {}
        self.idx2word: List[str] = []
        self.W1: np.ndarray = np.array([])   # (V, dim) — input  (context) embeddings
        self.W2: np.ndarray = np.array([])   # (V, dim) — output (target)  embeddings
        self._noise_table: np.ndarray = np.array([])
        self._trained = False

    # ------------------------------------------------------------------
    def _build_vocab(self, sentences: List[List[str]]) -> None:
        freq: Counter = Counter()
        for sent in sentences:
            freq.update(sent)
        pairs = [(w, c) for w, c in freq.items() if c >= self.min_count]
        pairs.sort(key=lambda x: -x[1])
        self.idx2word = [w for w, _ in pairs]
        self.vocab = {w: i for i, w in enumerate(self.idx2word)}
        V = len(self.vocab)
        rng = np.random.default_rng(42)
        self.W1 = rng.uniform(-0.5 / self.dim, 0.5 / self.dim, (V, self.dim)).astype(np.float32)
        self.W2 = np.zeros((V, self.dim), dtype=np.float32)

        # Build noise table for negative sampling (unigram ^ 3/4)
        counts = np.array([c for _, c in pairs], dtype=np.float64)
        counts = counts ** 0.75
        counts /= counts.sum()
        table_size = min(100_000, V * 10)
        self._noise_table = np.random.default_rng(0).choice(V, size=table_size, p=counts).astype(np.int32)

    # ------------------------------------------------------------------
    @staticmethod
    def _sigmoid(x: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-np.clip(x, -6, 6)))

    # ------------------------------------------------------------------
    def train(self, sentences: List[List[str]]) -> "Word2VecCBOW":
        """Train CBOW with negative sampling on a list of token sequences."""
        print(f"[Word2Vec] Building vocabulary …")
        self._build_vocab(sentences)
        V = len(self.vocab)
        print(f"[Word2Vec] Vocabulary size: {V}, dim={self.dim}, epochs={self.epochs}, neg={self.n_neg}")

        rng = np.random.default_rng(42)
        noise = self._noise_table
        noise_len = len(noise)

        for epoch in range(self.epochs):
            total_loss = 0.0
            count = 0
            noise_ptr = 0

            for sent in sentences:
                indices = [self.vocab[w] for w in sent if w in self.vocab]
                n = len(indices)
                for pos in range(n):
                    target_idx = indices[pos]

                    # Context window
                    ctx_start = max(0, pos - self.window)
                    ctx_end   = min(n, pos + self.window + 1)
                    ctx_idxs  = [indices[i] for i in range(ctx_start, ctx_end) if i != pos]
                    if not ctx_idxs:
                        continue

                    # h = mean of context input embeddings
                    h = self.W1[ctx_idxs].mean(axis=0)   # (dim,)

                    # Positive + negative pairs: label 1 for target, 0 for negatives
                    pair_indices = [target_idx]
                    labels       = [1.0]
                    for _ in range(self.n_neg):
                        neg = int(noise[noise_ptr % noise_len])
                        noise_ptr += 1
                        if neg != target_idx:
                            pair_indices.append(neg)
                            labels.append(0.0)

                    pair_indices_arr = np.array(pair_indices, dtype=np.int32)
                    labels_arr       = np.array(labels,       dtype=np.float32)

                    # Forward: score = h · W2[j] for each j in pairs
                    scores = self.W2[pair_indices_arr] @ h          # (k+1,)
                    probs  = self._sigmoid(scores)                   # (k+1,)

                    # Loss (binary cross-entropy, sum)
                    total_loss -= float(
                        np.sum(labels_arr * np.log(probs + 1e-10)
                               + (1 - labels_arr) * np.log(1 - probs + 1e-10))
                    )
                    count += 1

                    # Gradients
                    err = probs - labels_arr

                    # Calculate input gradient BEFORE updating W2
                    dh = (self.W2[pair_indices_arr] * err[:, None]).sum(axis=0)

                    # Update W2 (accumulate repeated negative samples correctly)
                    dW2 = np.outer(err, h)
                    np.add.at(self.W2, pair_indices_arr, -self.lr * dW2)

                    # Update W1
                    grad_ctx = dh / len(ctx_idxs)
                    for ci in ctx_idxs:
                        self.W1[ci] -= self.lr * grad_ctx

            avg_loss = total_loss / max(count, 1)
            print(f"[Word2Vec] Epoch {epoch + 1}/{self.epochs} — avg loss: {avg_loss:.4f}")

        self._trained = True
        return self

    # ------------------------------------------------------------------
    def get_vector(self, word: str) -> Optional[np.ndarray]:
        """Return the embedding vector for a word, or None if OOV."""
        idx = self.vocab.get(word.lower())
        if idx is None:
            return None
        return self.W1[idx]

    # ------------------------------------------------------------------
    def sentence_vector(self, tokens: List[str]) -> np.ndarray:
        """Return the mean embedding of a list of tokens (zeros if all OOV)."""
        vecs = [self.W1[self.vocab[t]] for t in tokens if t in self.vocab]
        if not vecs:
            return np.zeros(self.dim, dtype=np.float32)
        return np.mean(vecs, axis=0).astype(np.float32)


# ---------------------------------------------------------------------------
# Occupation feature matrix
# ---------------------------------------------------------------------------

class OccupationFeatureMatrix:
    """
    Builds a combined feature matrix for all occupations:

    - Binary skill-presence vector (1 if occupation has skill, 0 otherwise)
    - TF-IDF description vector
    Both parts are L2-normalised then concatenated.

    Shape: (n_occupations, n_skills + tfidf_features)
    """

    def __init__(self, tfidf: TFIDFVectorizer) -> None:
        self.tfidf = tfidf
        self.occ_uris: List[str] = []
        self.skill_uris: List[str] = []
        self.skill_uri_to_col: Dict[str, int] = {}
        self.matrix: np.ndarray = np.array([])

    # ------------------------------------------------------------------
    def build(self, data: ESCOData, doc_ids: List[str], tfidf_matrix: np.ndarray) -> "OccupationFeatureMatrix":
        """
        Parameters
        ----------
        data         : loaded ESCOData
        doc_ids      : list of occupation URIs (same order as tfidf_matrix rows)
        tfidf_matrix : (n_occs, tfidf_features) matrix already normalised
        """
        self.occ_uris = doc_ids
        # Build ordered skill list (all skills that appear in at least 1 occ)
        skill_set = set()
        for uris in data.occ_skills.values():
            skill_set.update(uris)
        self.skill_uris = sorted(skill_set)
        self.skill_uri_to_col = {u: i for i, u in enumerate(self.skill_uris)}

        n = len(doc_ids)
        s = len(self.skill_uris)

        # Binary skill-presence
        binary = np.zeros((n, s), dtype=np.float32)
        occ_uri_to_row = {u: i for i, u in enumerate(doc_ids)}
        for occ_uri, skill_uris in data.occ_skills.items():
            row = occ_uri_to_row.get(occ_uri)
            if row is None:
                continue
            for su in skill_uris:
                col = self.skill_uri_to_col.get(su)
                if col is not None:
                    binary[row, col] = 1.0

        # Normalise binary rows
        norms = np.linalg.norm(binary, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        binary /= norms

        # Concatenate
        self.matrix = np.concatenate([binary, tfidf_matrix], axis=1)
        print(f"[FeatureMatrix] Shape: {self.matrix.shape}")
        return self

    # ------------------------------------------------------------------
    def query_vector(self, skill_uris: List[str], query_tokens: List[str]) -> np.ndarray:
        """
        Build a query vector for a user-provided skill list + raw tokens.

        Parameters
        ----------
        skill_uris    : list of matched skill URIs
        query_tokens  : tokenised text from user input
        """
        s = len(self.skill_uris)
        t = len(self.tfidf.vocab)

        # Binary part
        binary = np.zeros(s, dtype=np.float32)
        for u in skill_uris:
            col = self.skill_uri_to_col.get(u)
            if col is not None:
                binary[col] = 1.0
        b_norm = np.linalg.norm(binary)
        if b_norm > 0:
            binary /= b_norm

        # TF-IDF part
        tfidf_vec = self.tfidf.transform_query(query_tokens)[0]  # (t,)

        return np.concatenate([binary, tfidf_vec])


# ---------------------------------------------------------------------------
# FeatureStore — the top-level object the rest of the pipeline uses
# ---------------------------------------------------------------------------

class FeatureStore:
    """
    Builds and caches all feature engineering artefacts.

    Usage
    -----
    store = FeatureStore().build()
    # or load from cache:
    store = FeatureStore.load_or_build()
    """

    def __init__(self) -> None:
        self.data: Optional[ESCOData] = None
        self.tfidf: Optional[TFIDFVectorizer] = None
        self.w2v: Optional[Word2VecCBOW] = None
        self.occ_features: Optional[OccupationFeatureMatrix] = None
        self.doc_ids: List[str] = []
        self.documents: List[List[str]] = []
        self.tfidf_matrix: Optional[np.ndarray] = None

    # ------------------------------------------------------------------
    def build(self, data: Optional[ESCOData] = None) -> "FeatureStore":
        self.data = data or get_data()
        print("[FeatureStore] Building corpus …")
        self.doc_ids, self.documents = _corpus_from_esco(self.data)

        print("[FeatureStore] Fitting TF-IDF …")
        self.tfidf = TFIDFVectorizer()
        self.tfidf_matrix = self.tfidf.fit_transform(self.documents)

        print("[FeatureStore] Training Word2Vec …")
        # Build skill-label sentences for W2V
        skill_sentences: List[List[str]] = []
        for occ_uri in self.doc_ids:
            sent = []
            for su in self.data.occ_skills.get(occ_uri, []):
                if su in self.data.skills:
                    sent += _tokenise(self.data.skills[su]["label"])
            if sent:
                skill_sentences.append(sent)
        # Also add standalone skill label sentences
        for sk in self.data.skills.values():
            tokens = _tokenise(sk["label"])
            if tokens:
                skill_sentences.append(tokens)
        self.w2v = Word2VecCBOW()
        self.w2v.train(skill_sentences)

        print("[FeatureStore] Building occupation feature matrix …")
        self.occ_features = OccupationFeatureMatrix(self.tfidf)
        self.occ_features.build(self.data, self.doc_ids, self.tfidf_matrix)

        return self

    # ------------------------------------------------------------------
    def save(self, path: Optional[str] = None) -> None:
        if path is None:
            path = os.path.join(CACHE_DIR, "feature_store.pkl")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as fh:
            pickle.dump(self, fh, protocol=4)
        print(f"[FeatureStore] Saved to {path}")

    # ------------------------------------------------------------------
    @classmethod
    def load(cls, path: Optional[str] = None) -> "FeatureStore":
        if path is None:
            path = os.path.join(CACHE_DIR, "feature_store.pkl")
        with open(path, "rb") as fh:
            obj = pickle.load(fh)
        print(f"[FeatureStore] Loaded from {path}")
        return obj

    # ------------------------------------------------------------------
    @classmethod
    def load_or_build(cls, data: Optional[ESCOData] = None) -> "FeatureStore":
        cache_path = os.path.join(CACHE_DIR, "feature_store.pkl")
        if os.path.exists(cache_path):
            try:
                return cls.load(cache_path)
            except Exception as exc:
                print(f"[FeatureStore] Cache load failed ({exc}), rebuilding …")
        store = cls().build(data)
        store.save(cache_path)
        return store


if __name__ == "__main__":
    store = FeatureStore.load_or_build()
    print("TF-IDF matrix shape:", store.tfidf_matrix.shape)
    print("Occ feature matrix shape:", store.occ_features.matrix.shape)
    print("W2V vocab size:", len(store.w2v.vocab))
    # Test query vector
    sample_skills = list(store.data.skills.keys())[:5]
    q = store.occ_features.query_vector(sample_skills, ["python", "data", "analysis"])
    print("Query vector shape:", q.shape)
