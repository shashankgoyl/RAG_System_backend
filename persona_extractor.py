"""
persona_extractor.py
====================
Extracts a structured user persona from conversation messages using Groq LLaMA 3.3.

Strategy
--------
1. Process messages in BATCH_SIZE chunks (first 500 messages max).
2. Each batch → Groq → partial persona JSON.
3. Merge all partials via a second Groq call.
4. Overlay heuristic stats (emoji rate, exclamation rate, avg length).
"""

import json
import re
from typing import Any, Callable, Dict, List, Optional

from langchain_groq import ChatGroq

BATCH_SIZE = 40   # messages per LLM extraction batch

# ── Prompts ───────────────────────────────────────────────────────────────────

EXTRACTION_PROMPT = """You are an expert behavioural analyst. Read these chat messages and extract ONLY facts that are EXPLICITLY stated or strongly implied. Do NOT guess or invent.

Messages:
{messages}

Return a JSON object with EXACTLY these keys (use empty lists/strings if nothing found):
{{
  "habits": [],
  "personal_facts": [],
  "personality_traits": [],
  "communication_style": {{
    "message_length": "",
    "tone": "",
    "emoji_usage": "",
    "notable_patterns": []
  }},
  "interests": [],
  "relationships": []
}}

Return ONLY valid JSON. No markdown, no explanation."""

MERGE_PROMPT = """Merge these partial persona JSON objects into one final, deduplicated persona.
Combine lists (remove duplicates), pick the most descriptive string values.

Partials:
{partials}

Return a single merged JSON with the same schema. Return ONLY valid JSON."""

# ─────────────────────────────────────────────────────────────────────────────


def _make_llm(api_key: str) -> ChatGroq:
    return ChatGroq(
        model="llama-3.3-70b-versatile",
        api_key=api_key,
        temperature=0.1,
        max_tokens=1024,
    )


def _parse_json(text: str) -> Dict[str, Any]:
    text = text.strip()
    text = re.sub(r"```(?:json)?", "", text).strip().rstrip("`").strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, re.DOTALL)
        if m:
            try:
                return json.loads(m.group())
            except Exception:
                pass
    return {}


def _empty_persona() -> Dict[str, Any]:
    return {
        "habits": [],
        "personal_facts": [],
        "personality_traits": [],
        "communication_style": {
            "message_length": "medium",
            "tone": "casual",
            "emoji_usage": "rare",
            "notable_patterns": [],
        },
        "interests": [],
        "relationships": [],
    }


def _heuristic_style(messages: List[str]) -> Dict[str, Any]:
    emoji_re = re.compile(
        "[\U00010000-\U0010ffff]|[\U0001F300-\U0001F9FF]|[\U00002600-\U000027BF]",
        flags=re.UNICODE,
    )
    lengths, emoji_c, excl, ques = [], 0, 0, 0
    for m in messages:
        t = re.sub(r"^User \d+:\s*", "", m)
        lengths.append(len(t))
        if emoji_re.search(t): emoji_c += 1
        if "!" in t: excl += 1
        if "?" in t: ques += 1
    n = max(len(messages), 1)
    avg = sum(lengths) / n
    return {
        "avg_message_length_chars": round(avg, 1),
        "emoji_usage_heuristic": (
            "frequent" if emoji_c / n > 0.3
            else "occasional" if emoji_c / n > 0.05
            else "rare"
        ),
        "exclamation_rate": round(excl / n, 2),
        "question_rate":    round(ques / n, 2),
        "length_label": (
            "short" if avg < 60 else "medium" if avg < 150 else "long"
        ),
    }


def _merge(partials: List[Dict], llm: ChatGroq) -> Dict[str, Any]:
    valid = [p for p in partials if p]
    if not valid:
        return _empty_persona()
    if len(valid) == 1:
        return valid[0]
    prompt = MERGE_PROMPT.format(partials=json.dumps(valid, indent=2))
    try:
        res = llm.invoke(prompt)
        merged = _parse_json(res.content)
        return merged if merged else _empty_persona()
    except Exception:
        return valid[0]


def extract_persona(
    all_messages: List[str],
    groq_api_key: str,
    progress_callback: Optional[Callable] = None,
) -> Dict[str, Any]:
    llm = _make_llm(groq_api_key)
    sample = all_messages[:500]
    total_batches = (len(sample) + BATCH_SIZE - 1) // BATCH_SIZE
    partials: List[Dict] = []

    for i in range(0, len(sample), BATCH_SIZE):
        batch = sample[i: i + BATCH_SIZE]
        prompt = EXTRACTION_PROMPT.format(messages="\n".join(batch))
        try:
            res = llm.invoke(prompt)
            p = _parse_json(res.content)
            if p:
                partials.append(p)
        except Exception as e:
            print(f"[Persona] Batch {i // BATCH_SIZE + 1} error: {e}")
        if progress_callback:
            progress_callback(i // BATCH_SIZE + 1, total_batches)

    final = _merge(partials, llm)
    stats = _heuristic_style(all_messages)

    cs = final.setdefault("communication_style", {})
    cs["avg_message_length_chars"]  = stats["avg_message_length_chars"]
    cs["emoji_usage_heuristic"]     = stats["emoji_usage_heuristic"]
    cs["exclamation_rate"]          = stats["exclamation_rate"]
    cs["question_rate"]             = stats["question_rate"]
    if not cs.get("message_length"):
        cs["message_length"] = stats["length_label"]

    return final
