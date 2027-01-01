"""PyTorch logistic regression and a small, scikit-learn-free TF-IDF vectorizer."""
from __future__ import annotations

import math
import re
from collections import Counter
from typing import Iterable

import torch
from torch import nn

TOKEN_PATTERN = re.compile(r"(?u)\b\w\w+\b")


class TfidfVectorizer:
    """
    Word TF-IDF with unigrams/bigrams, sublinear term frequency and L2 norm.

    The implementation deliberately avoids scikit-learn. It stores each
    document as sparse row data so the training loop never creates a dense
    [batch_size, vocabulary_size] tensor.
    """

    def __init__(self, max_features: int = 200_000, min_df: int = 5):
        self.max_features = max_features
        self.min_df = min_df
        self.vocabulary: dict[str, int] = {}
        self.idf: list[float] = []

    @staticmethod
    def tokenize(text: str) -> list[str]:
        return TOKEN_PATTERN.findall(str(text).lower())

    @classmethod
    def terms(cls, text: str) -> list[str]:
        words = cls.tokenize(text)
        unigrams = words
        bigrams = [f"{words[i]} {words[i + 1]}" for i in range(len(words) - 1)]
        return unigrams + bigrams

    def fit(self, texts: Iterable[str]) -> "TfidfVectorizer":
        document_frequency: Counter[str] = Counter()
        term_frequency: Counter[str] = Counter()
        document_count = 0

        for text in texts:
            counts = Counter(self.terms(text))
            if not counts:
                document_count += 1
                continue
            document_count += 1
            document_frequency.update(counts.keys())
            term_frequency.update(counts)

        eligible = [
            term for term, frequency in document_frequency.items()
            if frequency >= self.min_df
        ]
        # Match the usual max_features behavior: keep the most frequent terms.
        eligible.sort(key=lambda term: (-term_frequency[term], term))
        eligible = eligible[: self.max_features]

        self.vocabulary = {term: index for index, term in enumerate(eligible)}
        self.idf = [
            math.log((1 + document_count) / (1 + document_frequency[term])) + 1.0
            for term in eligible
        ]

        if not self.vocabulary:
            raise ValueError(
                "The TF-IDF vocabulary is empty. Use more training data or lower min_df."
            )
        return self

    def encode_document(self, text: str) -> tuple[list[int], list[float]]:
        if not self.vocabulary:
            raise RuntimeError("The vectorizer has not been fitted.")

        counts = Counter(self.terms(text))
        indices: list[int] = []
        values: list[float] = []

        for term, count in counts.items():
            index = self.vocabulary.get(term)
            if index is None:
                continue
            tf = 1.0 + math.log(count)  # sublinear_tf=True
            indices.append(index)
            values.append(tf * self.idf[index])

        norm = math.sqrt(sum(value * value for value in values))
        if norm > 0:
            values = [value / norm for value in values]
        return indices, values

    def encode_many(self, texts: Iterable[str]) -> list[tuple[list[int], list[float]]]:
        return [self.encode_document(text) for text in texts]

    def transform_batch(
        self,
        encoded_rows: list[tuple[list[int], list[float]]],
        row_ids: list[int],
        device: torch.device,
    ) -> torch.Tensor:
        """Build one sparse COO batch and move it to the selected device."""
        row_indices: list[int] = []
        col_indices: list[int] = []
        values: list[float] = []

        for local_row, source_row in enumerate(row_ids):
            indices, row_values = encoded_rows[source_row]
            row_indices.extend([local_row] * len(indices))
            col_indices.extend(indices)
            values.extend(row_values)

        if values:
            indices_tensor = torch.tensor(
                [row_indices, col_indices], dtype=torch.long
            )
            values_tensor = torch.tensor(values, dtype=torch.float32)
        else:
            indices_tensor = torch.empty((2, 0), dtype=torch.long)
            values_tensor = torch.empty((0,), dtype=torch.float32)

        matrix = torch.sparse_coo_tensor(
            indices_tensor,
            values_tensor,
            size=(len(row_ids), len(self.vocabulary)),
        ).coalesce()
        return matrix.to(device)

    def state_dict(self) -> dict:
        return {
            "max_features": self.max_features,
            "min_df": self.min_df,
            "vocabulary": self.vocabulary,
            "idf": self.idf,
        }

    @classmethod
    def from_state_dict(cls, state: dict) -> "TfidfVectorizer":
        vectorizer = cls(
            max_features=int(state["max_features"]),
            min_df=int(state["min_df"]),
        )
        vectorizer.vocabulary = state["vocabulary"]
        vectorizer.idf = state["idf"]
        return vectorizer


class LogisticRegression(nn.Module):
    """Multiclass logistic regression (linear layer + softmax at inference)."""

    def __init__(self, input_features: int, num_classes: int):
        super().__init__()
        self.linear = nn.Linear(input_features, num_classes)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        # Training uses sparse batches to avoid allocating huge dense TF-IDF matrices.
        if features.layout == torch.strided:
            # Dense input is useful for small, single-review explanations in the notebook.
            return self.linear(features)
        # sparse_features: [batch, features], weights.T: [features, classes]
        return torch.sparse.mm(features, self.linear.weight.t()) + self.linear.bias
