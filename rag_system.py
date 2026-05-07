"""
rag_system.py
=============
Core RAG engine.

Checkpoint types
----------------
  topic   – created at every detected topic change (variable size)
  message – created every 100 messages (fixed, independent of topics)

Retrieval pipeline (per query)
------------------------------
  1. TF-IDF similarity over checkpoint summaries  → top-5 summaries
  2. TF-IDF similarity over raw 10-message chunks → top-3 verbatim excerpts
  3. Summaries + chunks + persona JSON → Groq → final answer

Storage (backend/data/)
-----------------------
  checkpoints.json   list of serialised Checkpoint objects
  messages.json      flat ordered list of all messages
  persona.json       structured user persona
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from langchain_groq import ChatGroq
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ── Paths ─────────────────────────────────────────────────────────────────────
DATA_DIR         = os.path.join(os.path.dirname(__file__), "data")
CHECKPOINTS_FILE = os.path.join(DATA_DIR, "checkpoints.json")
MESSAGES_FILE    = os.path.join(DATA_DIR, "messages.json")
PERSONA_FILE     = os.path.join(DATA_DIR, "persona.json")

# ── Retrieval settings ────────────────────────────────────────────────────────
TOP_K_SUMMARIES = 5
TOP_K_CHUNKS    = 3
CHUNK_SIZE      = 10      # raw messages per retrieval chunk


# ── Data model ────────────────────────────────────────────────────────────────

@dataclass
class Checkpoint:
    checkpoint_id:   str
    checkpoint_type: str            # "topic" | "message"
    start_msg_idx:   int
    end_msg_idx:     int
    topic_number:    Optional[int]  = None
    window_number:   Optional[int]  = None
    summary:         str            = ""
    key_themes:      List[str]      = field(default_factory=list)
    message_count:   int            = 0

    def to_dict(self) -> Dict:     return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict) -> "Checkpoint": return cls(**d)

    @property
    def searchable_text(self) -> str:
        return f"{self.summary} {' '.join(self.key_themes)}"


# ── Summarisation prompts ─────────────────────────────────────────────────────

_TOPIC_PROMPT = """Summarise this conversation segment (messages {start}–{end}).

{messages}

Write 3–5 sentences covering:
• Main topic(s) discussed
• Key information / facts shared
• Any decisions, plans or notable moments

Then list 3–6 key themes as: THEMES: theme1, theme2, …

Format exactly:
SUMMARY: <your summary>
THEMES: <comma-separated themes>"""

_MSG_PROMPT = """Summarise these 100 consecutive messages (msgs {start}–{end}).

{messages}

Focus on subjects discussed, important facts, and notable patterns.

SUMMARY: <3–5 sentence summary>
THEMES: <comma-separated key themes>"""

_QA_PROMPT = """You are an analyst answering questions about a user based on their conversation history.

Relevant summaries:
{summaries}

Relevant raw excerpts:
{chunks}

User persona:
{persona}

Question: {question}

Answer specifically using the context above. Cite concrete details when possible.
If context is insufficient, say so clearly."""


# ── Helpers ───────────────────────────────────────────────────────────────────

def _make_llm(api_key: str) -> ChatGroq:
    return ChatGroq(
        model="llama-3.3-70b-versatile",
        api_key=api_key,
        temperature=0.2,
        max_tokens=900,
    )


def _parse_summary(text: str) -> Tuple[str, List[str]]:
    import re
    summary = ""
    themes: List[str] = []
    sm = re.search(r"SUMMARY:\s*(.+?)(?=THEMES:|$)", text, re.DOTALL)
    if sm:
        summary = sm.group(1).strip()
    tm = re.search(r"THEMES:\s*(.+)", text)
    if tm:
        themes = [t.strip() for t in tm.group(1).split(",") if t.strip()]
    return summary or text[:500], themes


def _summarise(
    messages: List[str], start: int, end: int,
    llm: ChatGroq, template: str,
) -> Tuple[str, List[str]]:
    body = "\n".join(f"[{start+i}] {m}" for i, m in enumerate(messages[:60]))
    try:
        res = llm.invoke(template.format(start=start, end=end, messages=body))
        return _parse_summary(res.content)
    except Exception as e:
        print(f"[RAG] Summarise error: {e}")
        return f"Conversation segment {start}–{end}.", []


# ── RAG System ────────────────────────────────────────────────────────────────

class RAGSystem:
    def __init__(self, groq_api_key: str):
        self.api_key     = groq_api_key
        self.llm         = _make_llm(groq_api_key)
        self.checkpoints: List[Checkpoint] = []
        self.all_messages: List[str]       = []
        self.persona: Dict[str, Any]       = {}
        self._vectorizer: Optional[TfidfVectorizer] = None
        self._tfidf_matrix = None
        self._is_indexed   = False

    # ── Persistence ───────────────────────────────────────────────────────────

    def save(self):
        os.makedirs(DATA_DIR, exist_ok=True)
        with open(CHECKPOINTS_FILE, "w") as f:
            json.dump([c.to_dict() for c in self.checkpoints], f, indent=2)
        with open(MESSAGES_FILE, "w") as f:
            json.dump(self.all_messages, f)
        with open(PERSONA_FILE, "w") as f:
            json.dump(self.persona, f, indent=2)

    def load(self) -> bool:
        try:
            with open(CHECKPOINTS_FILE) as f:
                self.checkpoints = [Checkpoint.from_dict(d) for d in json.load(f)]
            with open(MESSAGES_FILE) as f:
                self.all_messages = json.load(f)
            with open(PERSONA_FILE) as f:
                self.persona = json.load(f)
            self._build_index()
            return True
        except FileNotFoundError:
            return False

    def is_processed(self) -> bool:
        return all(os.path.exists(p) for p in [CHECKPOINTS_FILE, MESSAGES_FILE, PERSONA_FILE])

    # ── Indexing ──────────────────────────────────────────────────────────────

    def _build_index(self):
        if not self.checkpoints:
            return
        texts = [c.searchable_text for c in self.checkpoints]
        self._vectorizer = TfidfVectorizer(
            max_features=3000, ngram_range=(1, 2), stop_words="english"
        )
        self._tfidf_matrix = self._vectorizer.fit_transform(texts)
        self._is_indexed   = True

    # ── Checkpoint creation ───────────────────────────────────────────────────

    def add_topic_checkpoint(
        self, topic_num: int, messages: List[str], start: int, end: int
    ) -> Checkpoint:
        summary, themes = _summarise(messages, start, end, self.llm, _TOPIC_PROMPT)
        cp = Checkpoint(
            checkpoint_id   = f"topic_{topic_num:04d}",
            checkpoint_type = "topic",
            start_msg_idx   = start,
            end_msg_idx     = end,
            topic_number    = topic_num,
            summary         = summary,
            key_themes      = themes,
            message_count   = len(messages),
        )
        self.checkpoints.append(cp)
        return cp

    def add_message_checkpoint(
        self, window_num: int, messages: List[str], start: int, end: int
    ) -> Checkpoint:
        summary, themes = _summarise(messages, start, end, self.llm, _MSG_PROMPT)
        cp = Checkpoint(
            checkpoint_id   = f"msg_{window_num:04d}",
            checkpoint_type = "message",
            start_msg_idx   = start,
            end_msg_idx     = end,
            window_number   = window_num,
            summary         = summary,
            key_themes      = themes,
            message_count   = len(messages),
        )
        self.checkpoints.append(cp)
        return cp

    # ── Retrieval ─────────────────────────────────────────────────────────────

    def _retrieve_checkpoints(self, query: str, top_k: int = TOP_K_SUMMARIES):
        if not self._is_indexed or self._vectorizer is None:
            return []
        q_vec = self._vectorizer.transform([query])
        sims  = cosine_similarity(q_vec, self._tfidf_matrix)[0]
        idxs  = np.argsort(sims)[::-1][:top_k]
        return [
            (self.checkpoints[i], float(sims[i]))
            for i in idxs if sims[i] > 0.01
        ]

    def _retrieve_raw_chunks(self, query: str, top_k: int = TOP_K_CHUNKS):
        if not self.all_messages:
            return []
        chunks     = [(i, self.all_messages[i: i + CHUNK_SIZE])
                      for i in range(0, len(self.all_messages), CHUNK_SIZE)]
        chunk_texts = [" ".join(c) for _, c in chunks]
        try:
            vec  = TfidfVectorizer(max_features=1000, stop_words="english")
            mat  = vec.fit_transform(chunk_texts)
            qv   = vec.transform([query])
            sims = cosine_similarity(qv, mat)[0]
            idxs = np.argsort(sims)[::-1][:top_k]
            return [
                {"start": chunks[i][0], "messages": chunks[i][1], "score": float(sims[i])}
                for i in idxs if sims[i] > 0.01
            ]
        except Exception:
            return []

    # ── Answer generation ─────────────────────────────────────────────────────

    def answer_question(self, question: str) -> Dict[str, Any]:
        cp_results = self._retrieve_checkpoints(question)
        summaries_text = ""
        for cp, score in cp_results:
            label = (f"Topic {cp.topic_number}"
                     if cp.checkpoint_type == "topic"
                     else f"Messages {cp.start_msg_idx}–{cp.end_msg_idx}")
            summaries_text += (
                f"\n[{label} | relevance={score:.2f}]\n{cp.summary}\n"
                f"Themes: {', '.join(cp.key_themes)}\n"
            )

        raw_chunks = self._retrieve_raw_chunks(question)
        chunks_text = ""
        for ch in raw_chunks:
            chunks_text += (
                f"\n[Messages {ch['start']}–{ch['start'] + CHUNK_SIZE}]\n"
                + "\n".join(ch["messages"][:6]) + "\n"
            )

        if not summaries_text and not chunks_text:
            return {
                "answer": "I don't have enough context to answer that question.",
                "sources": [],
            }

        persona_str = json.dumps(self.persona, indent=2) if self.persona else "Not available"

        prompt = _QA_PROMPT.format(
            summaries=summaries_text or "None",
            chunks=chunks_text or "None",
            persona=persona_str,
            question=question,
        )
        try:
            answer = self.llm.invoke(prompt).content
        except Exception as e:
            answer = f"Error generating answer: {e}"

        return {
            "answer": answer,
            "sources": [
                {
                    "id":      cp.checkpoint_id,
                    "type":    cp.checkpoint_type,
                    "summary": cp.summary[:200],
                    "score":   score,
                    "range":   f"{cp.start_msg_idx}–{cp.end_msg_idx}",
                }
                for cp, score in cp_results
            ],
        }

    # ── Stats ─────────────────────────────────────────────────────────────────

    def get_stats(self) -> Dict[str, Any]:
        tc = [c for c in self.checkpoints if c.checkpoint_type == "topic"]
        mc = [c for c in self.checkpoints if c.checkpoint_type == "message"]
        return {
            "total_messages":     len(self.all_messages),
            "total_checkpoints":  len(self.checkpoints),
            "topic_checkpoints":  len(tc),
            "message_checkpoints": len(mc),
            "is_indexed":         self._is_indexed,
        }
