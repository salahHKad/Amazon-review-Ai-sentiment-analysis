# Amazon Review Sentiment Analysis

Classifies Amazon product reviews as **negative**, **neutral**, or **positive**.

This version uses a custom TF-IDF vectorizer and **multiclass Logistic Regression implemented in PyTorch**. It does not use scikit-learn or Joblib.

## Setup (VS Code terminal)

```bash
python -m venv .venv

# Windows PowerShell
.venv\Scripts\Activate.ps1

# macOS / Linux
source .venv/bin/activate

python -m pip install --upgrade pip
pip install -r requirements.txt
```

For NVIDIA GPU support, install the CUDA-enabled PyTorch build that matches your system using the official selector:
https://pytorch.org/get-started/locally/

Then verify CUDA:

```bash
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'No CUDA GPU')"
```

In VS Code, press `Ctrl+Shift+P`, run **Python: Select Interpreter**, and select `.venv`.

## Data

The first run downloads `Reviews.csv` from Kaggle into `dataset/`. Later runs reuse it. To explore it, open `Main.ipynb` and select the `.venv` kernel.

Labels come from star ratings:
- 1–2 stars: negative
- 3 stars: neutral
- 4–5 stars: positive

## Train

```bash
python src/train.py --sample 50000
python src/train.py
```

Optional arguments:

```text
--data PATH          Use a local CSV instead of downloading the dataset
--text-col NAME      Explicit review-text column
--rating-col NAME    Explicit star-rating column
--sample N           Random subset for quick experiments
--epochs N           Maximum training epochs (default: 8)
--batch-size N       Mini-batch size (default: 512)
--lr RATE            AdamW learning rate (default: 0.01)
--patience N         Early-stopping patience (default: 2)
--device DEVICE      auto, cpu, cuda, cuda:0, cuda:1, or mps
```

If `--device` is omitted, the program lists available devices and asks:

1. Automatically select the best available device.
2. Manually select a device.

Automatic selection prefers CUDA, then Apple MPS, then CPU. Manual selection lists CPU and every CUDA GPU detected by PyTorch, including each GPU's VRAM.

Examples:

```bash
python src/train.py --device auto
python src/train.py --device cuda:0
python src/train.py --device cpu
python src/train.py --data dataset/Reviews.csv --text-col Text --rating-col Score
```

## Model and evaluation

- TF-IDF uses unigrams and bigrams, minimum document frequency 5, up to 200,000 features, sublinear term frequency, and L2 normalization.
- The vocabulary and IDF values are fitted on the **training split only**.
- Data is stratified into approximately **70% training, 15% validation, and 15% test**.
- Logistic Regression is a PyTorch linear layer trained with cross-entropy loss and AdamW.
- Class weights help account for class imbalance.
- The best checkpoint is selected using validation macro F1.
- The test split is evaluated once, after the best checkpoint is restored.

## Outputs

```text
models/sentiment.pt
reports/
    history.csv
    metrics.txt
    training_curves.png
    confusion_validation.png
    confusion_test.png
```

`training_curves.png` shows training/validation loss and macro F1. The CSV stores per-epoch metrics.

## Predict

```bash
python src/predict.py "Stopped working after two days"
python src/predict.py
```

The second command starts interactive mode. Submit an empty review to quit.

## Project structure

```text
.
├── data/                 # Existing project data folder
├── dataset/              # Downloaded Reviews.csv (created on first run)
├── models/
│   └── sentiment.pt      # Saved PyTorch checkpoint
├── reports/              # Metrics and plots (created during training)
├── src/
│   ├── data.py
│   ├── metrics.py
│   ├── model.py
│   ├── predict.py
│   └── train.py
├── Main.ipynb
└── requirements.txt
```
### Evaluation Against Proposed Success Targets

The following table compares the model's actual test performance against the proposed success targets.

| Metric | Proposed Target | Actual Test Result | Status |
|---|---:|---:|---|
| Accuracy | 80% | 85.58% | Met |
| Macro F1 | 75% | 70.09% | Not Met |
| Negative Recall | 75% | 78.05% | Met |
| Neutral Recall | 65% | 52.82% | Not Met |
| Positive Recall | 75% | 90.15% | Met |

**Results Analysis:**

The model achieved an accuracy of 85.58%, exceeding the proposed target of 80%. It also met the recall targets for negative and positive reviews. However, it did not meet the macro F1 target of 75% or the neutral recall target of 65%.

The main weakness is neutral sentiment classification, which achieved a recall of 52.82%. This indicates that the model struggles to distinguish neutral reviews from negative and positive reviews. These results provide a baseline for comparison with the Shallow Neural Network and DistilBERT models.

### Model Plan

We will use two different approaches for Amazon review sentiment classification: **TF-IDF with Logistic Regression** and **DistilBERT**.

#### 1. TF-IDF + Logistic Regression (Baseline Model)

TF-IDF (Term Frequency–Inverse Document Frequency) converts text reviews into numerical feature vectors that represent the importance of words in each review.

- **Term Frequency (TF):** Measures how frequently a word appears in a review.
- **Inverse Document Frequency (IDF):** Reduces the importance of words that appear frequently across many reviews, giving more weight to informative words.
- **Logistic Regression:** Uses the numerical TF-IDF features to learn patterns associated with the three sentiment classes: Negative, Neutral, and Positive. It calculates class probabilities and predicts the sentiment with the highest probability.

These two techniques work together as a pipeline: TF-IDF transforms the review text into numerical features, and Logistic Regression uses those features to classify the sentiment.

We use this approach as our baseline because it is relatively simple, computationally efficient, and provides a reference point for evaluating more advanced models.

#### 2. DistilBERT (Transformer Model)

DistilBERT is a smaller and more computationally efficient version of BERT. It is a pretrained Transformer model that understands words based on their surrounding context.

Unlike TF-IDF, which represents words using numerical importance scores, DistilBERT uses contextual representations to capture the meaning of words and their relationships within a review.

We will fine-tune DistilBERT on our Amazon review dataset to classify reviews into Negative, Neutral, and Positive sentiment classes.

This model will allow us to investigate whether contextual language understanding improves classification performance compared with the TF-IDF + Logistic Regression baseline.

#### Model Comparison

Both models will use the same dataset split and evaluation metrics to ensure a fair comparison. We will compare their Accuracy, Macro F1-score, Precision, Recall for each sentiment class, and Confusion Matrices.

The comparison will help determine whether DistilBERT provides a meaningful improvement over the simpler TF-IDF + Logistic Regression baseline, particularly when classifying neutral reviews.

### 3.2 Data Visualization

We generated three visualizations to examine the model's classification performance and training behaviour.

**1. Validation Confusion Matrix**

Shows the model's predictions compared with the actual sentiment labels in the validation dataset.

*Takeaway:* The model performs best when classifying positive reviews, while neutral reviews are more difficult to distinguish.

![Validation Confusion Matrix](path/to/confusion_validation.png)

**2. Test Confusion Matrix**

Shows the final classification results on the unseen test dataset.

*Takeaway:* The model maintains strong positive sentiment classification performance, but neutral sentiment remains its main weakness.

![Test Confusion Matrix](path/to/confusion_test.png)

**3. Training Curves**

Displays the changes in training and validation metrics across epochs.

*Takeaway:* These curves help evaluate the model's learning progress and identify potential overfitting by comparing training and validation performance.

![Training Curves](path/to/training_curves.png)