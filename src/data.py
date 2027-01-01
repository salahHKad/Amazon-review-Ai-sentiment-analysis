"""Load Amazon reviews and convert star ratings into sentiment labels."""
import shutil
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = ROOT / "dataset"
DATASET_FILE = DATASET_DIR / "Reviews.csv"
MODEL_PATH = ROOT / "models" / "sentiment.pt"
REPORT_DIR = ROOT / "reports"

KAGGLE_ID = "jillanisofttech/amazon-product-reviews"

TEXT_COLUMNS = [
    "reviewText", "review_body", "reviews.text", "verified_reviews",
    "review_content", "Text", "review",
]
RATING_COLUMNS = ["overall", "rating", "reviews.rating", "star_rating", "Score", "stars"]


def get_dataset() -> Path:
    """Return dataset/Reviews.csv, downloading it from Kaggle if missing."""
    if DATASET_FILE.exists():
        return DATASET_FILE

    import kagglehub  # imported only when a download is required

    print("Dataset not found, downloading from Kaggle...")
    source = Path(kagglehub.dataset_download(KAGGLE_ID)) / DATASET_FILE.name
    DATASET_DIR.mkdir(parents=True, exist_ok=True)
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
    lookup = {str(column).lower(): column for column in df.columns}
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


def load_reviews(
    path: Path,
    text_col: str | None = None,
    rating_col: str | None = None,
) -> pd.DataFrame:
    raw = read_csv(path)
    text_column = pick_column(raw, text_col, TEXT_COLUMNS)
    rating_column = pick_column(raw, rating_col, RATING_COLUMNS)

    df = pd.DataFrame({
        "text": raw[text_column],
        "rating": pd.to_numeric(raw[rating_column], errors="coerce"),
    }).dropna()

    df["text"] = (
        df["text"].astype(str)
        .str.replace(r"<br\s*/?>", " ", regex=True)
        .str.strip()
    )
    df = df[(df["text"] != "") & df["rating"].between(1, 5)]
    df = df.drop_duplicates(subset="text")
    df["sentiment"] = df["rating"].apply(to_sentiment)

    print(
        f"Text column: {text_column} | Rating column: {rating_column} | "
        f"Rows kept: {len(df)} of {len(raw)}"
    )
    return df.reset_index(drop=True)
