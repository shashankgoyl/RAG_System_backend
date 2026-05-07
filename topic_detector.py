"""
topic_detector.py
=================
Detects topic boundaries in a flat list of chat messages using
sliding-window TF-IDF cosine similarity.

Algorithm
---------
1. Build overlapping windows of WINDOW_SIZE messages (step = STEP_SIZE).
2. Fit a shared TF-IDF vectoriser over all windows.
3. Compute cosine similarity between every consecutive window pair.
4. Where similarity < TOPIC_CHANGE_THRESHOLD AND the current segment
   is already >= MIN_SEGMENT_MESSAGES long → declare a topic boundary.
5. Return the starting indices of each topic segment.
"""

import re
from typing import List, Tuple

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ── Tuning knobs ──────────────────────────────────────────────────────────────
WINDOW_SIZE = 10          # messages per comparison window
STEP_SIZE   = 5           # slide stride (overlap keeps transitions smooth)
TOPIC_CHANGE_THRESHOLD = 0.48   # below this → topic changed
MIN_SEGMENT_MESSAGES   = 20     # never split shorter than this
# ─────────────────────────────────────────────────────────────────────────────

_STOP_WORDS = [
    "user","hi","hey","hello","ok","okay","yeah","yes","no",
    "thanks","thank","great","good","nice","sure","right",
    "like","just","really","know","going","think","want",
    "actually","basically","literally","definitely","probably",
    "im","youre","thats","dont","cant","wont","didnt",
]


def _clean(text: str) -> str:
    text = re.sub(r"^User \d+:\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"[^a-zA-Z0-9 ]", " ", text)
    return text.lower().strip()


def _window_text(messages: List[str], start: int, size: int) -> str:
    return " ".join(_clean(m) for m in messages[start: start + size])


def detect_topic_boundaries(messages: List[str]) -> List[int]:
    """Return sorted list of message indices where a new topic begins.
    Index 0 is always included (start of first topic)."""
    n = len(messages)
    if n < WINDOW_SIZE * 2:
        return [0]

    windows = []
    pos = 0
    while pos + WINDOW_SIZE <= n:
        windows.append((pos, _window_text(messages, pos, WINDOW_SIZE)))
        pos += STEP_SIZE

    if len(windows) < 2:
        return [0]

    texts = [w[1] for w in windows]
    try:
        vec = TfidfVectorizer(
            stop_words=_STOP_WORDS,
            max_features=500,
            ngram_range=(1, 2),
            min_df=1,
        )
        mat = vec.fit_transform(texts)
    except ValueError:
        return [0]

    boundaries   = [0]
    last_boundary = 0

    for i in range(1, len(windows)):
        sim = cosine_similarity(mat[i - 1: i], mat[i: i + 1])[0][0]
        cur = windows[i][0]
        if cur - last_boundary < MIN_SEGMENT_MESSAGES:
            continue
        if sim < TOPIC_CHANGE_THRESHOLD:
            boundaries.append(cur)
            last_boundary = cur

    return sorted(set(boundaries))


def split_into_topic_segments(
    messages: List[str],
) -> List[Tuple[int, int, List[str]]]:
    """Return [(start_idx, end_idx_exclusive, messages_in_segment), ...]."""
    boundaries = detect_topic_boundaries(messages)
    segments = []
    for i, start in enumerate(boundaries):
        end = boundaries[i + 1] if i + 1 < len(boundaries) else len(messages)
        segments.append((start, end, messages[start:end]))
    return segments
