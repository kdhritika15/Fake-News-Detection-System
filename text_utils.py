"""
Shared text preprocessing.

This module exists so that train_model.py (which fits the TF-IDF
vectorizer) and app.py (which uses that vectorizer at inference time,
for both the pasted-text and URL-analysis endpoints) always clean text
the exact same way. If training and inference preprocessing drift apart,
the model sees different-looking input at prediction time than it did
during training, which quietly degrades accuracy.
"""

import re


def clean_text(raw_text: str) -> str:
    """Normalize raw text before it is handed to the TF-IDF vectorizer.

    - Lowercases everything (TfidfVectorizer also lowercases by default,
      but doing it explicitly here keeps this function's output
      self-consistent regardless of who calls it).
    - Strips URLs, since a link's raw text isn't a useful signal for the
      classifier and inference input (scraped pages, pasted posts) often
      contains stray links.
    - Strips @mentions and #hashtags for the same reason (relevant for
      tweets / social posts passed to /detect).
    - Keeps only letters and spaces, so punctuation/digits/emojis don't
      turn into noisy, mostly-unseen vocabulary tokens.
    """
    text = str(raw_text).lower()
    text = re.sub(r'http\S+|www\S+|https\S+', ' ', text)
    text = re.sub(r'[@#]\w+', ' ', text)
    text = re.sub(r'[^a-z\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text
