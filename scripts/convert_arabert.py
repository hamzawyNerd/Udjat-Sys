"""Convert the supplied TensorFlow AraBERT checkpoint to PyTorch format."""

from pathlib import Path


def main() -> None:
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    source = Path(r"D:\OldDev\SA_FT\finetune\arabic_predictor")
    destination = Path(__file__).resolve().parents[1] / "models" / "arabert_sentiment"
    model = AutoModelForSequenceClassification.from_pretrained(source, from_tf=True)
    tokenizer = AutoTokenizer.from_pretrained(source)
    destination.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(destination)
    tokenizer.save_pretrained(destination)
    print(model.config.id2label)


if __name__ == "__main__":
    main()
