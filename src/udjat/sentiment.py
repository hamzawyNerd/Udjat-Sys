"""Inference with the packaged SVC and TF-IDF baseline."""

from functools import lru_cache
from pathlib import Path
from typing import Any

from udjat.normalize import normalize

_MODEL_DIR = Path(__file__).resolve().parents[2] / "models"
_LABELS = {
    "0": "negative",
    "1": "positive",
    "2": "neutral",
    "neg": "negative",
    "negative": "negative",
    "pos": "positive",
    "positive": "positive",
    "neutral": "neutral",
}


@lru_cache(maxsize=1)
def load_model() -> tuple[Any, Any]:
    """Load the estimator and vectorizer once."""
    import joblib

    model_path = _MODEL_DIR / "model8full4_88.sav"
    vectorizer_path = _MODEL_DIR / "tfidf_vectorizer.joblib"
    missing = [path.name for path in (model_path, vectorizer_path) if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "Required SVC model artifacts are missing from models/: " + ", ".join(missing)
        )
    return joblib.load(model_path), joblib.load(vectorizer_path)


def _label_name(value: Any) -> str:
    key = str(value).strip().casefold()
    try:
        return _LABELS[key]
    except KeyError as exc:
        raise ValueError(f"Unexpected SVC class label: {value!r}") from exc


def predict(texts: list[str], *, artifacts: tuple[Any, Any] | None = None) -> list[str]:
    """Return canonical sentiment labels for a list of comments."""
    if not isinstance(texts, list) or any(not isinstance(text, str) for text in texts):
        raise TypeError("texts must be a list of strings")
    if not texts:
        return []

    model, vectorizer = artifacts if artifacts is not None else load_model()
    features = vectorizer.transform([normalize(text) for text in texts])
    return [_label_name(value) for value in model.predict(features)]
