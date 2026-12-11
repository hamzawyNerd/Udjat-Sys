"""TF-IDF, LSA and KMeans clustering for Arabic comments."""

import re
import string
import warnings
from collections import Counter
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


def _original_tokens(text: str, stop_words: set[str]) -> list[str]:
    from nltk import word_tokenize
    from pyarabic.araby import is_arabicrange

    cleaned = str(text)
    cleaned = _RT.sub("", cleaned)
    cleaned = _URL.sub("", cleaned)
    cleaned = _ARABIC_PUNCTUATION.sub("", cleaned)
    cleaned = _EMOTICONS.sub("", cleaned)
    cleaned = _UNDERSCORES.sub(" ", cleaned)
    cleaned = _ELLIPSIS.sub("", cleaned)
    cleaned = _LATIN_OR_DIGITS.sub("", cleaned)

    tokens = []
    for token in word_tokenize(cleaned, preserve_line=True):
        normalized = token.replace("ة", "ه")
        if (
            is_arabicrange(token)
            and normalized not in stop_words
            and token not in string.punctuation
        ):
            tokens.append(token)
    return tokens


def _preprocess(
    text: str,
    stop_words: set[str],
    *,
    original_tokens: list[str] | None = None,
) -> str:
    from nltk.stem.isri import ISRIStemmer

    tokens = _original_tokens(text, stop_words)
    if original_tokens is not None:
        original_tokens.extend(tokens)
    stemmer = ISRIStemmer()
    return " ".join(stemmer.stem(token.replace("ة", "ه")) for token in tokens)


def _top_original_terms(
    stems: list[str],
    original_tokens: list[str],
    stemmer: Any,
) -> list[str]:
    forms_by_stem: dict[str, Counter[str]] = {}
    for token in original_tokens:
        stem = stemmer.stem(token.replace("ة", "ه"))
        forms_by_stem.setdefault(stem, Counter())[token] += 1

    terms = []
    for stem in stems:
        forms = forms_by_stem.get(stem)
        if forms:
            original = forms.most_common(1)[0][0]
            if original not in terms:
                terms.append(original)
    return terms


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
    original_tokens: list[list[str]] = []
    processed = []
    for text in comments:
        tokens: list[str] = []
        processed.append(_preprocess(text, stop_words, original_tokens=tokens))
        original_tokens.append(tokens)
    retained = [
        (original, clean, tokens)
        for original, clean, tokens in zip(comments, processed, original_tokens)
        if clean
    ]
    if len({item[1] for item in retained}) < 3:
        return []
    originals = [item[0] for item in retained]
    clean_texts = [item[1] for item in retained]
    retained_tokens = [item[2] for item in retained]

    from sklearn.cluster import KMeans
    from sklearn.decomposition import TruncatedSVD
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics import silhouette_score
    from nltk.stem.isri import ISRIStemmer

    stemmer = ISRIStemmer()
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
        selected_stems = [
            str(terms[index]) for index in term_indices if mean_weights[index] > 0
        ]
        cluster_tokens = [
            token for member in members for token in retained_tokens[member]
        ]
        display_terms = _top_original_terms(selected_stems, cluster_tokens, stemmer)
        center = model.cluster_centers_[cluster_id]
        representative_index = min(
            members,
            key=lambda index: float(((reduced[index] - center) ** 2).sum()),
        )
        clusters.append(
            {
                "cluster_id": cluster_id + 1,
                "count": len(members),
                "top_terms": display_terms,
                "representative": originals[representative_index],
            }
        )
    return sorted(clusters, key=lambda cluster: (-cluster["count"], cluster["cluster_id"]))
