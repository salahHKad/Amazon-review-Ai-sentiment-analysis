"""Load the review CSV and turn star ratings into sentiment labels."""
import shutil
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = ROOT / "dataset"
DATASET_FILE = DATASET_DIR / "Reviews.csv"
KAGGLE_ID = "jillanisofttech/amazon-product-reviews"
MODEL_PATH = ROOT / "models" / "sentiment.joblib"

# Common column names in Amazon review datasets (matched ignoring case).
TEXT_COLUMNS = ["reviewText", "review_body", "reviews.text", "verified_reviews",
                "review_content", "Text", "review"]
RATING_COLUMNS = ["overall", "rating", "reviews.rating", "star_rating",
                  "Score", "stars"]


def get_dataset() -> Path:
    """Return dataset/Reviews.csv, downloading it first if it is missing."""
    if DATASET_FILE.exists():
        return DATASET_FILE

    import kagglehub  # only needed for the download

    print("Dataset not found, downloading from Kaggle...")
    source = Path(kagglehub.dataset_download(KAGGLE_ID)) / DATASET_FILE.name
    DATASET_DIR.mkdir(exist_ok=True)
    # Copy to a temporary name first, so an interrupted copy is not mistaken
    # for the full dataset on the next run.
    partial = DATASET_FILE.with_suffix(".part")
    shutil.copy(source, partial)
    partial.replace(DATASET_FILE)
    return DATASET_FILE


def read_csv(path: Path) -> pd.DataFrame:
    try:
        return pd.read_csv(path)
    except UnicodeDecodeError:
        return pd.read_csv(path, encoding="latin-1")


def pick_column(df: pd.DataFrame, chosen: str | None, candidates: list[str]) -> str:
    lookup = {c.lower(): c for c in df.columns}
    for name in ([chosen] if chosen else candidates):
        if name.lower() in lookup:
            return lookup[name.lower()]
    raise SystemExit(
        f"Column not found. Available columns: {list(df.columns)}\n"
        "Pass --text-col and --rating-col."
    )


def to_sentiment(rating: float) -> str:
    if rating <= 2:
        return "negative"
    if rating >= 4:
        return "positive"
    return "neutral"


def load_reviews(path: Path, text_col: str | None = None,
                 rating_col: str | None = None) -> pd.DataFrame:
    raw = read_csv(path)
    text = pick_column(raw, text_col, TEXT_COLUMNS)
    rating = pick_column(raw, rating_col, RATING_COLUMNS)

    df = pd.DataFrame({
        "text": raw[text],
        "rating": pd.to_numeric(raw[rating], errors="coerce"),
    }).dropna()
    # The reviews contain HTML line breaks such as <br />.
    df["text"] = (df["text"].astype(str)
                  .str.replace(r"<br\s*/?>", " ", regex=True)
                  .str.strip())
    df = df[(df["text"] != "") & df["rating"].between(1, 5)]
    # Duplicates could land in both train and test and inflate the score.
    df = df.drop_duplicates(subset="text")
    df["sentiment"] = df["rating"].apply(to_sentiment)
    print(f"Text column: {text} | Rating column: {rating} | "
          f"Rows kept: {len(df)} of {len(raw)}")
    return df.reset_index(drop=True)
