"""
process_csv.py
==============
One-time script: reads conversations.csv → builds all checkpoints → extracts persona → saves.

Run:
    cd backend
    python process_csv.py
"""

from __future__ import annotations

import csv
import os
import sys
import time
from typing import Callable, List, Optional

from topic_detector import split_into_topic_segments
from rag_system import RAGSystem, DATA_DIR
from persona_extractor import extract_persona

# ── Config ────────────────────────────────────────────────────────────────────
CSV_PATH          = os.path.join(DATA_DIR, "conversations.csv")
MSG_CHECKPOINT    = 100    # every N messages → one fixed checkpoint
MAX_MESSAGES      = 5000   # cap for manageable API cost (~500 conversations)
# ─────────────────────────────────────────────────────────────────────────────


def load_messages(path: str, max_messages: Optional[int] = None) -> List[str]:
    messages: List[str] = []
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        for row in reader:
            if not row:
                continue
            for line in row[0].split("\n"):
                line = line.strip()
                if line and (line.startswith("User 1:") or line.startswith("User 2:")):
                    messages.append(line)
                    if max_messages and len(messages) >= max_messages:
                        return messages
    return messages


def process(
    groq_api_key: str,
    status_callback: Optional[Callable[[str, str], None]] = None,
) -> dict:
    os.makedirs(DATA_DIR, exist_ok=True)

    def log(step: str, msg: str):
        print(f"[{step}] {msg}", flush=True)
        if status_callback:
            status_callback(step, msg)

    # 1. Load ──────────────────────────────────────────────────────────────────
    log("LOAD", f"Reading {CSV_PATH} …")
    messages = load_messages(CSV_PATH, max_messages=MAX_MESSAGES)
    log("LOAD", f"Loaded {len(messages):,} messages")

    rag = RAGSystem(groq_api_key=groq_api_key)
    rag.all_messages = messages

    # 2. Topic segmentation ────────────────────────────────────────────────────
    log("TOPIC", "Detecting topic boundaries …")
    segments = split_into_topic_segments(messages)
    log("TOPIC", f"Found {len(segments)} topic segments")

    # 3. Topic checkpoint summaries ────────────────────────────────────────────
    for i, (start, end, seg_msgs) in enumerate(segments):
        log("TOPIC_CP", f"Summarising topic {i+1}/{len(segments)} (msgs {start}–{end}) …")
        try:
            rag.add_topic_checkpoint(i + 1, seg_msgs, start, end)
        except Exception as e:
            log("TOPIC_CP", f"⚠ Error: {e}")
        time.sleep(0.4)

    # 4. 100-message checkpoints ───────────────────────────────────────────────
    n_windows = len(messages) // MSG_CHECKPOINT
    for w in range(n_windows):
        start = w * MSG_CHECKPOINT
        end   = start + MSG_CHECKPOINT
        log("MSG_CP", f"Summarising window {w+1}/{n_windows} (msgs {start}–{end}) …")
        try:
            rag.add_message_checkpoint(w + 1, messages[start:end], start, end)
        except Exception as e:
            log("MSG_CP", f"⚠ Error: {e}")
        time.sleep(0.4)

    # 5. Build TF-IDF index ────────────────────────────────────────────────────
    log("INDEX", "Building TF-IDF retrieval index …")
    rag._build_index()

    # 6. Persona extraction ────────────────────────────────────────────────────
    log("PERSONA", "Extracting user persona …")
    rag.persona = extract_persona(
        all_messages=messages,
        groq_api_key=groq_api_key,
        progress_callback=lambda d, t: log("PERSONA", f"Batch {d}/{t}"),
    )

    # 7. Save ──────────────────────────────────────────────────────────────────
    log("SAVE", "Saving all data …")
    rag.save()

    stats = rag.get_stats()
    log("DONE", f"✅  {stats}")
    return stats


if __name__ == "__main__":
    from dotenv import load_dotenv
    load_dotenv()
    key = os.getenv("GROQ_API_KEY")
    if not key:
        print("ERROR: GROQ_API_KEY not set in environment / .env")
        sys.exit(1)
    process(key)
