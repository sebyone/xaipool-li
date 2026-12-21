# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2024-2026 Sebyone S.r.l. and the xpool-li contributors.

"""
Multilingual toxicity classifier (XLM-R), a second opinion on the text.

It gets different things wrong from the Naive Bayes: it catches dialect and
paraphrase, but it does not handle leetspeak and misses blasphemy ("Mustang
rossa dio cane": NB 0.796, XLM-R 0.004). In cascade, on the 11,930-row eval,
recall rises from 0.771 to 0.867 (it) and from 0.876 to 0.941 (en), at the cost
of 4 points of precision.
"""

import logging

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "textdetox/xlmr-large-toxicity-classifier"
TOXIC_LABEL = "toxic"
MAX_TOKENS = 128


class ToxicityClassifier:

    def __init__(self, model_name: str = DEFAULT_MODEL, max_tokens: int = MAX_TOKENS):
        self.model_name = model_name
        self.max_tokens = max_tokens

        logger.info(f"Loading toxicity classifier {model_name}")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name).eval()

        labels = {name.lower(): index for index, name in self.model.config.id2label.items()}
        self.toxic_index = labels.get(TOXIC_LABEL, len(labels) - 1)

    def copy(self):
        """Another instance with the same weights (2.2 GB): the forward pass is read-only."""
        clone = ToxicityClassifier.__new__(ToxicityClassifier)
        clone.model_name = self.model_name
        clone.max_tokens = self.max_tokens
        clone.tokenizer = self.tokenizer
        clone.model = self.model
        clone.toxic_index = self.toxic_index
        return clone

    @torch.inference_mode()
    def score(self, text: str) -> float:
        """Probability that the text is toxic, between 0 and 1."""
        inputs = self.tokenizer(text, return_tensors="pt", truncation=True,
                                max_length=self.max_tokens)
        probabilities = torch.softmax(self.model(**inputs).logits, dim=-1)[0]
        return float(probabilities[self.toxic_index])
