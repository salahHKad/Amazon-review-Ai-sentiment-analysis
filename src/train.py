"""Train TF-IDF + Logistic Regression and report how good it is."""
import argparse
from pathlib import Path

import joblib
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from data import MODEL_PATH, get_dataset, load_reviews


def build_model() -> Pipeline:
    return Pipeline([
        # Word pairs keep "not good" apart from "good", so no stop word removal.
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=5,
                                  max_features=200_000, sublinear_tf=True)),
        # "balanced" stops the biggest class from dominating.
        ("clf", LogisticRegression(class_weight="balanced", max_iter=2000)),
    ])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path)
    parser.add_argument("--text-col")
    parser.add_argument("--rating-col")
    parser.add_argument("--sample", type=int,
                        help="train on a random subset for quick experiments")
    args = parser.parse_args()

    df = load_reviews(args.data or get_dataset(), args.text_col, args.rating_col)
    if args.sample and args.sample < len(df):
        df = df.sample(args.sample, random_state=42)
    counts = df["sentiment"].value_counts()
    print(f"\nClass counts:\n{counts.to_string()}\n")
    if len(counts) < 2 or counts.min() < 5:
        raise SystemExit("Need at least 2 classes with 5 or more reviews each.")

    X_train, X_test, y_train, y_test = train_test_split(
        df["text"], df["sentiment"], test_size=0.2,
        stratify=df["sentiment"], random_state=42,
    )
    model = build_model().fit(X_train, y_train)
    pred = model.predict(X_test)

    dummy = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)
    print(f"Macro F1, always guessing the top class: "
          f"{f1_score(y_test, dummy.predict(X_test), average='macro'):.3f}")
    print(f"Macro F1, our model: {f1_score(y_test, pred, average='macro'):.3f}\n")
    print(classification_report(y_test, pred, zero_division=0))
    print("Confusion matrix (rows = true, columns = predicted)")
    print(list(model.classes_))
    print(confusion_matrix(y_test, pred, labels=model.classes_))

    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    print(f"\nSaved model to {MODEL_PATH}")


if __name__ == "__main__":
    main()
