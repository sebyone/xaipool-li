# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2024-2026 Sebyone S.r.l. and the xpool-li contributors.

import logging
import re
import unicodedata
from pathlib import Path

import joblib
import pandas as pd

from sklearn.exceptions import NotFittedError
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import FeatureUnion, make_pipeline
from sklearn.utils.validation import check_is_fitted

logger = logging.getLogger(__name__)

REJECT_LABEL = "bad"           # the dataset has "ok" and "bad"

LEET = {"0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "7": "t", "@": "a", "$": "s"}
LEET_TABLE = str.maketrans(LEET)

SENTENCE = re.compile(r"[.!?;:\n]+")

# Windows of 6 words with a stride of 3: at 8 the drowned-out insult slips
# through ("sei uno stronzo ma comunque..." 0.53 vs 0.89), narrower ones raise
# the false positives.
WINDOW_WORDS, WINDOW_STRIDE, MIN_SEGMENT_WORDS = 6, 3, 3

REPEATED = re.compile(r"(.)\1{2,}")
PUNCTUATION = re.compile(r"[^\w\s]")
SPACES = re.compile(r"\s+")


def deleet(token: str) -> str:
    """Resolve leetspeak only in tokens that contain letters: "m3rda" yes, "2024" no."""
    if any(char.isalpha() for char in token) and any(char in LEET for char in token):
        return token.translate(LEET_TABLE)
    return token


def normalize(text: str) -> str:
    """Lowercase, no accents, leetspeak resolved, repetitions collapsed
    (both in training and in prediction)."""
    text = unicodedata.normalize("NFKD", str(text).lower())
    text = "".join(char for char in text if not unicodedata.combining(char))
    text = " ".join(deleet(token) for token in text.split())
    text = REPEATED.sub(r"\1\1", text)          # "stupidoooo" -> "stupidoo"
    text = PUNCTUATION.sub(" ", text)
    return SPACES.sub(" ", text).strip()


def segments(text: str) -> list[str]:
    """The whole text, the sentences, and the windows of the long sentences.

    Against dilution: "sei uno stronzo" on its own scores 0.994, followed by
    two lines of compliments 0.199."""
    found = [text]
    for sentence in SENTENCE.split(text):
        words = sentence.split()
        if len(words) < MIN_SEGMENT_WORDS:
            continue
        if len(words) <= WINDOW_WORDS:
            found.append(sentence.strip())
        else:
            for start in range(0, len(words) - WINDOW_WORDS + 1, WINDOW_STRIDE):
                found.append(" ".join(words[start:start + WINDOW_WORDS]))
    return list(dict.fromkeys(part for part in found if part.strip()))


def build_model() -> object:
    """Word and char n-grams in parallel: the chars handle never-seen misspellings."""
    return make_pipeline(
        FeatureUnion([
            ("word", TfidfVectorizer(
                preprocessor=normalize,
                ngram_range=(1, 2),
                min_df=2,                # hapaxes are noise, not signal
                max_features=300_000,
                sublinear_tf=True,       # damps the repetitions in spam
            )),
            ("char", TfidfVectorizer(
                preprocessor=normalize,
                analyzer="char_wb",
                ngram_range=(3, 5),
                min_df=3,
                max_features=300_000,
                sublinear_tf=True,
            )),
        ]),
        MultinomialNB())


class NaiveBayes:

    def __init__(self, stored_model_path=None):
        self.model = joblib.load(stored_model_path) if stored_model_path else None
        if self.model is None:
            self.model = build_model()

    def save_model(self, path):
        if self.model is None:
            raise ValueError("Model is not trained yet. Cannot save an untrained model.")
        # data/ is not versioned: on first run it does not exist
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.model, path)

    def train(self, dataset_path, text_column="text", label_column="label"):
        """Train on a CSV with the text and label columns."""
        if dataset_path is None:
            raise ValueError("Dataset path is None. Cannot train the model without a dataset.")

        data = pd.read_csv(dataset_path)
        if text_column not in data.columns or label_column not in data.columns:
            raise ValueError(
                f"Dataset {dataset_path} must have '{text_column}' and '{label_column}' columns, "
                f"found {list(data.columns)}"
            )

        self.model.fit(data[text_column].astype(str), data[label_column])
        logger.info(f"Naive Bayes trained on {len(data)} rows, classes: {list(self.model.classes_)}")

    def is_trained(self) -> bool:
        try:
            check_is_fitted(self.model[-1])
            return True
        except NotFittedError:
            return False

    def copy(self):
        """Another instance with the same weights: sklearn predicts read-only."""
        clone = NaiveBayes.__new__(NaiveBayes)
        clone.model = self.model
        return clone

    def classify(self, text: str) -> tuple[float, str]:
        """(score, worst segment): the maximum over the whole text and the segments."""
        classes = list(self.model.classes_)
        if REJECT_LABEL not in classes:
            return 0.0, text

        column = classes.index(REJECT_LABEL)
        parts = segments(text)
        scores = self.model.predict_proba(parts)[:, column]
        worst = int(scores.argmax())
        return float(scores[worst]), parts[worst]
