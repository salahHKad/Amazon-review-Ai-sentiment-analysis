"""Train PyTorch TF-IDF + Logistic Regression and evaluate the best checkpoint."""
import argparse
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from data import MODEL_PATH, REPORT_DIR, get_dataset, load_reviews
from metrics import confusion_matrix, plot_confusion, plot_curves, report, scores
from model import LogisticRegression, TfidfVectorizer

# Stable class order for labels, reports and prediction output.
LABELS = ["negative", "neutral", "positive"]


def choose_device(requested: str | None = None) -> torch.device:
    """Offer automatic selection or an explicit CPU/GPU choice."""
    devices: list[tuple[str, str]] = [("cpu", "CPU")]
    if torch.cuda.is_available():
        for index in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(index)
            memory_gb = props.total_memory / (1024 ** 3)
            devices.append((
                f"cuda:{index}",
                f"NVIDIA {props.name} ({memory_gb:.1f} GB VRAM)",
            ))
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        devices.append(("mps", "Apple Metal (MPS)"))

    print("\nAvailable training devices:")
    for number, (device_name, description) in enumerate(devices, start=1):
        print(f"  {number}. {description} [{device_name}]")

    if requested:
        if requested == "auto":
            pass
        else:
            selected = torch.device(requested)
            if selected.type == "cuda" and not torch.cuda.is_available():
                raise SystemExit("CUDA was requested, but PyTorch cannot access CUDA.")
            if selected.type == "mps" and not (
                hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
            ):
                raise SystemExit("MPS was requested, but it is unavailable.")
            if selected.type == "cuda" and selected.index is not None:
                if selected.index >= torch.cuda.device_count():
                    raise SystemExit(f"CUDA device {selected.index} does not exist.")
            print(f"Selected device: {selected}")
            return selected

    if not requested:
        print("\nWould you like to choose the device used for training?")
        print("  1. Automatically select the best available device")
        print("  2. Manually select a device")
        try:
            choice = input("Choice [1/2, default 1]: ").strip() or "1"
        except EOFError:
            choice = "1"
    else:
        choice = "1"

    if choice == "2":
        while True:
            try:
                selected_number = int(input("Enter device number: "))
                if 1 <= selected_number <= len(devices):
                    selected = torch.device(devices[selected_number - 1][0])
                    print(f"Selected device: {selected}")
                    return selected
            except (ValueError, EOFError):
                pass
            print(f"Please enter a number from 1 to {len(devices)}.")

    if choice != "1":
        print("Unrecognized choice; using automatic selection.")

    if torch.cuda.is_available():
        selected = torch.device("cuda:0")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        selected = torch.device("mps")
    else:
        selected = torch.device("cpu")
    print(f"Automatically selected device: {selected}")
    return selected


def stratified_split(df: pd.DataFrame, seed: int = 42):
    """Return train/validation/test DataFrames in 70/15/15 proportions."""
    rng = random.Random(seed)
    train_indices, val_indices, test_indices = [], [], []

    for label in LABELS:
        indices = df.index[df["sentiment"] == label].tolist()
        rng.shuffle(indices)
        count = len(indices)
        train_end = int(count * 0.70)
        val_end = train_end + int(count * 0.15)
        train_indices.extend(indices[:train_end])
        val_indices.extend(indices[train_end:val_end])
        test_indices.extend(indices[val_end:])

    rng.shuffle(train_indices)
    rng.shuffle(val_indices)
    rng.shuffle(test_indices)
    return (
        df.loc[train_indices].reset_index(drop=True),
        df.loc[val_indices].reset_index(drop=True),
        df.loc[test_indices].reset_index(drop=True),
    )


def batch_order(size: int, training: bool, device: torch.device):
    if training:
        return torch.randperm(size, device="cpu").tolist()
    return list(range(size))


def run_epoch(
    model,
    encoded_rows,
    labels,
    vectorizer,
    loss_fn,
    device,
    batch_size,
    optimizer=None,
):
    training = optimizer is not None
    model.train(training)
    order = batch_order(len(labels), training, device)
    total_loss, total_weight = 0.0, 0.0
    true, predicted = [], []

    context = torch.enable_grad() if training else torch.no_grad()
    with context:
        for start in range(0, len(order), batch_size):
            row_ids = order[start:start + batch_size]
            x = vectorizer.transform_batch(encoded_rows, row_ids, device)
            y = labels[row_ids].to(device)

            logits = model(x)
            loss = loss_fn(logits, y)

            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()

            batch_weight = float(y.numel())
            total_loss += loss.item() * batch_weight
            total_weight += batch_weight
            true.extend(y.detach().cpu().tolist())
            predicted.extend(logits.argmax(dim=1).detach().cpu().tolist())

    matrix = confusion_matrix(true, predicted, len(LABELS))
    return total_loss / max(total_weight, 1.0), matrix


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train a PyTorch TF-IDF + Logistic Regression sentiment model."
    )
    parser.add_argument("--data", type=Path)
    parser.add_argument("--text-col")
    parser.add_argument("--rating-col")
    parser.add_argument("--sample", type=int,
                        help="train on a random subset for quick experiments")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1e-2)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument(
        "--device", default=None,
        help="auto, cpu, cuda, cuda:0, cuda:1, or mps; omit to be prompted",
    )
    args = parser.parse_args()

    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)

    device = choose_device(args.device)
    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(device))
        print(f"CUDA version: {torch.version.cuda}")
    print(f"PyTorch: {torch.__version__}")

    df = load_reviews(args.data or get_dataset(), args.text_col, args.rating_col)
    if args.sample and args.sample > 0 and args.sample < len(df):
        df = df.sample(args.sample, random_state=42).reset_index(drop=True)

    counts = df["sentiment"].value_counts()
    print(f"\nClass counts:\n{counts.to_string()}\n")
    if any(label not in counts.index or counts[label] < 10 for label in LABELS):
        raise SystemExit("Need all 3 classes with at least 10 reviews each.")

    train_df, val_df, test_df = stratified_split(df)
    print(
        f"Train / validation / test: {len(train_df)} / {len(val_df)} / {len(test_df)} "
        f"(approximately 70% / 15% / 15%)"
    )

    print("\nFitting TF-IDF vocabulary on training reviews only...")
    vectorizer = TfidfVectorizer(max_features=200_000, min_df=5)
    vectorizer.fit(train_df["text"].tolist())
    print(f"Vocabulary size: {len(vectorizer.vocabulary):,}")

    print("Converting reviews to sparse TF-IDF features...")
    train_encoded = vectorizer.encode_many(train_df["text"].tolist())
    val_encoded = vectorizer.encode_many(val_df["text"].tolist())
    test_encoded = vectorizer.encode_many(test_df["text"].tolist())

    y_train = torch.tensor(
        [LABELS.index(label) for label in train_df["sentiment"]],
        dtype=torch.long,
    )
    y_val = torch.tensor(
        [LABELS.index(label) for label in val_df["sentiment"]],
        dtype=torch.long,
    )
    y_test = torch.tensor(
        [LABELS.index(label) for label in test_df["sentiment"]],
        dtype=torch.long,
    )

    model = LogisticRegression(len(vectorizer.vocabulary), len(LABELS)).to(device)

    class_counts = torch.bincount(y_train, minlength=len(LABELS)).float()
    class_weights = class_counts.sum() / (len(LABELS) * class_counts)
    loss_fn = nn.CrossEntropyLoss(weight=class_weights.to(device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    history = []
    best_val_f1 = -1.0
    stale_epochs = 0

    for epoch in range(1, args.epochs + 1):
        train_loss, train_matrix = run_epoch(
            model, train_encoded, y_train, vectorizer, loss_fn,
            device, args.batch_size, optimizer,
        )
        val_loss, val_matrix = run_epoch(
            model, val_encoded, y_val, vectorizer, loss_fn,
            device, args.batch_size,
        )

        train_scores = scores(train_matrix)
        val_scores = scores(val_matrix)
        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_accuracy": train_scores["accuracy"],
            "train_macro_f1": train_scores["macro_f1"],
            "val_loss": val_loss,
            "val_accuracy": val_scores["accuracy"],
            "val_macro_f1": val_scores["macro_f1"],
        }
        history.append(row)

        print(
            f"Epoch {epoch}/{args.epochs} | "
            f"train loss {train_loss:.4f}, accuracy {train_scores['accuracy']:.4f}, "
            f"macro F1 {train_scores['macro_f1']:.4f} | "
            f"val loss {val_loss:.4f}, accuracy {val_scores['accuracy']:.4f}, "
            f"macro F1 {val_scores['macro_f1']:.4f}"
        )

        pd.DataFrame(history).to_csv(REPORT_DIR / "history.csv", index=False)
        plot_curves(history, REPORT_DIR / "training_curves.png")

        if val_scores["macro_f1"] > best_val_f1:
            best_val_f1 = val_scores["macro_f1"]
            stale_epochs = 0
            torch.save({
                "model_state": model.state_dict(),
                "vectorizer": vectorizer.state_dict(),
                "classes": LABELS,
                "input_features": len(vectorizer.vocabulary),
                "best_epoch": epoch,
            }, MODEL_PATH)
            print(f"  Saved new best model (validation macro F1: {best_val_f1:.4f})")
        else:
            stale_epochs += 1
            if stale_epochs >= args.patience:
                print("Validation macro F1 stopped improving; early stopping.")
                break

    # Restore the best validation checkpoint before final reporting.
    checkpoint = torch.load(MODEL_PATH, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state"])

    # Validation report uses the selected checkpoint. Test is evaluated exactly once.
    _, best_val_matrix = run_epoch(
        model, val_encoded, y_val, vectorizer, loss_fn, device, args.batch_size
    )
    _, test_matrix = run_epoch(
        model, test_encoded, y_test, vectorizer, loss_fn, device, args.batch_size
    )

    validation_text = report("Validation (best checkpoint)", best_val_matrix)
    test_text = report("Test (evaluated once)", test_matrix)
    combined_report = validation_text + "\n\n" + test_text

    plot_confusion(
        best_val_matrix, REPORT_DIR / "confusion_validation.png",
        "Validation confusion matrix (best checkpoint)",
    )
    plot_confusion(
        test_matrix, REPORT_DIR / "confusion_test.png",
        "Test confusion matrix",
    )
    (REPORT_DIR / "metrics.txt").write_text(combined_report + "\n", encoding="utf-8")

    print("\n" + combined_report)
    print(f"\nBest epoch: {checkpoint['best_epoch']}")
    print(f"Model: {MODEL_PATH}")
    print(f"Reports and plots: {REPORT_DIR}")


if __name__ == "__main__":
    main()
