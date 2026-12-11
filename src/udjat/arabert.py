"""Optional AraBERT inference, enabled after the TensorFlow checkpoint is converted."""

from functools import lru_cache
from pathlib import Path
from typing import Any

_MODEL_DIR = Path(__file__).resolve().parents[2] / "models" / "arabert_sentiment"
_ID_TO_LABEL = {0: "negative", 1: "positive", 2: "neutral"}


def available() -> bool:
    return (_MODEL_DIR / "config.json").is_file() and any(
        (_MODEL_DIR / filename).is_file()
        for filename in ("model.safetensors", "pytorch_model.bin")
    )


@lru_cache(maxsize=1)
def load_model() -> tuple[Any, Any, Any]:
    if not available():
        raise FileNotFoundError(
            "Converted AraBERT files are not present in models/arabert_sentiment/."
        )

    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(_MODEL_DIR)
    model = AutoModelForSequenceClassification.from_pretrained(_MODEL_DIR)
    model.eval()
    return tokenizer, model, torch


def predict(
    texts: list[str],
    *,
    model_bundle: tuple[Any, Any, Any] | None = None,
    batch_size: int = 16,
) -> list[str]:
    """Return negative/positive/neutral labels using the notebook's label mapping."""
    if not isinstance(texts, list) or any(not isinstance(text, str) for text in texts):
        raise TypeError("texts must be a list of strings")
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    if not texts:
        return []

    tokenizer, model, torch = model_bundle if model_bundle is not None else load_model()
    predictions: list[str] = []
    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        encoded = tokenizer(
            batch,
            padding=True,
            truncation=True,
            max_length=128,
            return_tensors="pt",
        )
        with torch.no_grad():
            logits = model(**encoded).logits
        indices = logits.argmax(dim=1).tolist()
        try:
            predictions.extend(_ID_TO_LABEL[index] for index in indices)
        except KeyError as exc:
            raise ValueError(f"Unexpected AraBERT output class: {exc.args[0]}") from exc
    return predictions
