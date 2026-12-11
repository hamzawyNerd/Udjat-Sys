"""TF-IDF, LSA and KMeans clustering for Arabic comments."""

import re
import string
import warnings
from pathlib import Path
from typing import Any

_STOPWORDS_PATH = Path(__file__).resolve().parents[2] / "models" / "U_arabic_words_3 (1).txt"
_URL = re.compile(r"https?://[^\s\n\r]+", flags=re.IGNORECASE)
_LATIN_OR_DIGITS = re.compile(r"[a-zA-Z0-9]+")
_RT = re.compile(r"^RT[\s]")
_EMOTICONS = re.compile(r"[:;Xx]-?[)\]}DPO(\[{cC/|\\]+")
_ARABIC_PUNCTUATION = re.compile(r"[#،]")
_UNDERSCORES = re.compile(r"[_-]")
_ELLIPSIS = re.compile(r"\s*[\u2026]+")


def _load_cluster_stopwords() -> set[str]:
    if not _STOPWORDS_PATH.is_file():
        raise FileNotFoundError(f"Arabic clustering stopword file not found: {_STOPWORDS_PATH}")
    return {word.strip() for word in _STOPWORDS_PATH.read_text(encoding="utf-8").splitlines() if word.strip()}


def _preprocess(text: str, stop_words: set[str]) -> str:
    from nltk import word_tokenize
    from nltk.stem.isri import ISRIStemmer
    from pyarabic.araby import is_arabicrange

    cleaned = str(text).replace("ة", "ه")
    cleaned = _RT.sub("", cleaned)
    cleaned = _URL.sub("", cleaned)
    cleaned = _ARABIC_PUNCTUATION.sub("", cleaned)
    cleaned = _EMOTICONS.sub("", cleaned)
    cleaned = _UNDERSCORES.sub(" ", cleaned)
    cleaned = _ELLIPSIS.sub("", cleaned)
    cleaned = _LATIN_OR_DIGITS.sub("", cleaned)

    stemmer = ISRIStemmer()
    tokens = [
        stemmer.stem(token)
        for token in word_tokenize(cleaned, preserve_line=True)
        if is_arabicrange(token) and token not in stop_words and token not in string.punctuation
    ]
    return " ".join(tokens)


def cluster_comments(
    comments: list[str],
    *,
    max_clusters: int = 14,
    top_terms: int = 5,
) -> list[dict[str, Any]]:
    """Cluster comments and return sizes, prominent terms and nearest example text."""
    if not isinstance(comments, list) or any(not isinstance(text, str) for text in comments):
        raise TypeError("comments must be a list of strings")
    if max_clusters < 2:
        raise ValueError("max_clusters must be at least 2")
    if top_terms < 1:
        raise ValueError("top_terms must be positive")
    if len({text.strip() for text in comments if text.strip()}) < 3:
        return []

    stop_words = _load_cluster_stopwords()
    processed = [_preprocess(text, stop_words) for text in comments]
    retained = [(original, clean) for original, clean in zip(comments, processed) if clean]
    if len({item[1] for item in retained}) < 3:
        return []
    originals = [item[0] for item in retained]
    clean_texts = [item[1] for item in retained]

    from sklearn.cluster import KMeans
    from sklearn.decomposition import TruncatedSVD
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics import silhouette_score

    vectorizer = TfidfVectorizer()
    tfidf = vectorizer.fit_transform(clean_texts)
    if tfidf.shape[1] < 2:
        raise ValueError("The comments do not contain enough distinct terms to cluster.")

    lsa = TruncatedSVD(n_components=2, random_state=42)
    reduced = lsa.fit_transform(tfidf)
    sample_count = len(clean_texts)
    candidate_ks = range(2, min(max_clusters, sample_count - 1) + 1)
    scores: list[tuple[float, int]] = []
    for cluster_count in candidate_ks:
        candidate = KMeans(
            n_clusters=cluster_count,
            random_state=42,
            init="k-means++",
            max_iter=500,
            n_init=10,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            labels = candidate.fit_predict(reduced)
        if 1 < len(set(labels)) < sample_count:
            scores.append((silhouette_score(reduced, labels), cluster_count))
    if not scores:
        raise ValueError("Could not select a valid cluster count for these comments.")

    cluster_count = max(scores)[1]
    model = KMeans(
        n_clusters=cluster_count,
        random_state=42,
        init="k-means++",
        max_iter=500,
        n_init=10,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        labels = model.fit_predict(reduced)
    terms = vectorizer.get_feature_names_out()
    clusters: list[dict[str, Any]] = []
    for cluster_id in range(cluster_count):
        members = [index for index, label in enumerate(labels) if label == cluster_id]
        if not members:
            continue
        mean_weights = tfidf[members].mean(axis=0).A1
        term_indices = mean_weights.argsort()[::-1][:top_terms]
        center = model.cluster_centers_[cluster_id]
        representative_index = min(
            members,
            key=lambda index: float(((reduced[index] - center) ** 2).sum()),
        )
        clusters.append(
            {
                "cluster_id": cluster_id + 1,
                "count": len(members),
                "top_terms": [str(terms[index]) for index in term_indices if mean_weights[index] > 0],
                "representative": originals[representative_index],
            }
        )
    return sorted(clusters, key=lambda cluster: (-cluster["count"], cluster["cluster_id"]))
