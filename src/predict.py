"""Predict sentiment using the saved PyTorch TF-IDF + Logistic Regression model."""
import re
import sys

import torch

from data import MODEL_PATH
from model import LogisticRegression, TfidfVectorizer

THRESHOLD = 0.45
MIN_SHIFT = 0.10
SPLIT_PATTERN = re.compile(
    r"[.!?;,]+(?:\s+|$)|\s+(?=(?:but|however|although|though)\b)",
    re.IGNORECASE,
)
FILLER = {
    "this", "that", "these", "is", "are", "was", "were", "it", "its",
    "the", "an", "and", "of", "to", "product", "item",
}


def load_model():
    if not MODEL_PATH.exists():
        raise SystemExit("No model yet. Run: python src/train.py")

    checkpoint = torch.load(MODEL_PATH, map_location="cpu", weights_only=True)
    vectorizer = TfidfVectorizer.from_state_dict(checkpoint["vectorizer"])
    classes = checkpoint["classes"]
    model = LogisticRegression(checkpoint["input_features"], len(classes))
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model, vectorizer, classes


def predict(model, vectorizer, classes, text: str):
    encoded = vectorizer.encode_document(text)
    indices, values = encoded
    if values:
        sparse_indices = torch.tensor(
            [[0] * len(indices), indices], dtype=torch.long
        )
        sparse_values = torch.tensor(values, dtype=torch.float32)
    else:
        sparse_indices = torch.empty((2, 0), dtype=torch.long)
        sparse_values = torch.empty((0,), dtype=torch.float32)

    features = torch.sparse_coo_tensor(
        sparse_indices, sparse_values,
        size=(1, len(vectorizer.vocabulary)),
    ).coalesce()

    with torch.no_grad():
        probabilities = torch.softmax(model(features), dim=1)[0].tolist()

    scores = {str(label): float(prob) for label, prob in zip(classes, probabilities)}
    return max(scores, key=scores.get), scores


def split_parts(text: str) -> list[str]:
    parts = [part.strip() for part in SPLIT_PATTERN.split(text)]
    return [part for part in parts if len(part.split()) >= 2]


def analyze(model, vectorizer, classes, text: str):
    label, probabilities = predict(model, vectorizer, classes, text)
    parts = [
        (part, *predict(model, vectorizer, classes, part))
        for part in split_parts(text)
    ]
    clear = {
        name for _, name, probs in parts
        if probs[name] >= THRESHOLD
    }
    names = {name for _, name, _ in parts}

    if {"positive", "negative"} <= clear:
        label = "mixed"
    elif parts and len(names) == 1:
        label = names.pop()
    return label, probabilities, parts


def unknown_words(vectorizer, text: str):
    words = vectorizer.tokenize(text)
    return words, [word for word in words if word not in vectorizer.vocabulary]


def show(model, vectorizer, classes, text: str) -> None:
    words, unknown = unknown_words(vectorizer, text)
    if not words or len(unknown) == len(words):
        print("unsure  (I don't know any of these words)")
        return
    if unknown:
        print(f"Ignored unknown words: {', '.join(unknown)}")
    if all(word in FILLER or word in unknown for word in words):
        print("unsure  (no words that express an opinion)")
        return

    label, probabilities, parts = analyze(model, vectorizer, classes, text)
    detail = ", ".join(f"{key} {value:.0%}" for key, value in probabilities.items())
    _, baseline = predict(model, vectorizer, classes, "")
    shift = max(abs(probabilities[key] - baseline[key]) for key in probabilities)

    if label != "mixed" and shift < MIN_SHIFT:
        label = "unsure"

    print(f"{label}  (whole review: {detail})")
    print(f"  shift from no-words guess: {shift:.2f}")
    if len(parts) > 1:
        for part, name, part_scores in parts:
            print(f"  - {part!r}: {name} {part_scores[name]:.0%}")


def main() -> None:
    model, vectorizer, classes = load_model()
    if len(sys.argv) > 1:
        show(model, vectorizer, classes, " ".join(sys.argv[1:]))
        return

    while True:
        try:
            text = input("Review (empty to quit): ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not text:
            break
        show(model, vectorizer, classes, text)


if __name__ == "__main__":
    main()
