# Amazon Review Sentiment Analysis

Classifies Amazon product reviews as negative, neutral or positive.

## Setup (VS Code terminal)

```bash
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

In VS Code, press Ctrl+Shift+P, run "Python: Select Interpreter" and pick `.venv`.

## Data

The first run downloads `Reviews.csv` from Kaggle into `dataset/`. Later runs
reuse it. To explore it, open `Main.ipynb` and select the `.venv` kernel.

## Run

```bash
python src/train.py --sample 50000   # quick trial
python src/train.py                  # full dataset
python src/predict.py "Stopped working after two days"
python src/predict.py        # interactive mode
```

If the columns aren't detected:

```bash
python src/train.py --text-col NAME --rating-col NAME
```

## How it works

- **Labels** come from stars: 1-2 negative, 3 neutral, 4-5 positive.
- **TF-IDF** turns text into numbers, giving more weight to words that are
  distinctive for a review. It includes word pairs such as "not good".
- **Logistic Regression** is a fast baseline whose word weights you can inspect.
- **Macro F1** averages the classes equally. Accuracy alone can look high just
  by guessing "positive" when most reviews are positive.

## Roadmap

1. Model (this stage)
2. Score analysis (ratings vs. predicted sentiment)
3. Web UI
