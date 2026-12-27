"""Score new reviews with the saved model."""
import re
import sys

import joblib

from data import MODEL_PATH

# How sure the model must be about a part to count it. A starting guess: tune it.
THRESHOLD = 0.45

# How far the scores must move from the no-words guess. A starting guess: tune it.
MIN_SHIFT = 0.10

# Split after punctuation, or before a word that signals a change of opinion.
SPLIT_PATTERN = re.compile(
    r"[.!?;,]+(?:\s+|$)|\s+(?=(?:but|however|although|though)\b)",
    re.IGNORECASE,
)


def predict(model, text: str) -> tuple[str, dict[str, float]]:
    probs = model.predict_proba([text])[0]
    scores = {str(c): float(p) for c, p in zip(model.classes_, probs)}
    return max(scores, key=scores.get), scores


def split_parts(text: str) -> list[str]:
    parts = [part.strip() for part in SPLIT_PATTERN.split(text)]
    # Single words such as "No" or "Well" say too little to score alone.
    return [part for part in parts if len(part.split()) >= 2]


def analyze(model, text: str):
    """Return (label, whole-review scores, scored parts)."""
    label, scores = predict(model, text)
    parts = [(part, *predict(model, part)) for part in split_parts(text)]
    clear = {name for _, name, probs in parts if probs[name] >= THRESHOLD}
    names = { name for _, name, _ in parts}
    if {"positive", "negative"} <= clear:
        label = "mixed"
    elif len(parts) and len(names) == 1:
        label = names.pop()
    return label, scores, parts

def unknown_words(model, text: str):
    tfidf = model["tfidf"]
    words = tfidf.build_tokenizer()(text.lower())
    return words, [w for w in words if w not in tfidf.vocabulary_]

FILLER = {"this", "that", "these", "is", "are", "was", "were", "it", "its",
          "the", "an", "and", "of", "to", "product", "item"}

def show(model, text: str) -> None:
    words, unknown = unknown_words(model, text)
    if len(unknown) == len(words):
        print("unsure  (I don't know any of these words)")
        return
    if unknown:
        print(f"Ignored unknown words: {', '.join(unknown)}")
    if all(w in FILLER or w in unknown for w in words):
        print("unsure  (no words that express an opinion)")
        return
    label, scores, parts = analyze(model, text)
    detail = ", ".join(f"{k} {v:.0%}" for k, v in scores.items())

    _, baseline = predict(model, "")
    shift = max(abs(scores[k] - baseline[k]) for k in scores)
    if label != "mixed" and shift < MIN_SHIFT:
        label = "unsure"

    print(f"{label}  (whole review: {detail})")
    print(f"  shift from no-words guess: {shift:.2f}")
    if len(parts) > 1:
        for part, name, probs in parts:
            print(f"  - {part!r}: {name} {probs[name]:.0%}")


def main() -> None:
    if not MODEL_PATH.exists():
        raise SystemExit("No model yet. Run: python src/train.py")
    model = joblib.load(MODEL_PATH)
    if len(sys.argv) > 1:
        show(model, " ".join(sys.argv[1:]))
        return
    while text := input("Review (empty to quit): ").strip():
        show(model, text)


if __name__ == "__main__":
    main()