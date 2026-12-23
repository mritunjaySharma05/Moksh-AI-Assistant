"""
Moksh AI v3.0 — Agentic Decision Layer
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Explicit algorithmic logic that decides which retrieval mode to activate
for each query.  Import this module into MOKSHAIV3.0.py and replace the
unconditional dual-search with a call to decide_retrieval_mode().

Three retrieval states
──────────────────────
  MEMORY_ONLY  →  Query is personal/factual and memory has a confident match.
                  Skip the web entirely to save latency.
  WEB_ONLY     →  Query is about current events / real-time information and
                  the memory store has no relevant data.
  HYBRID       →  Default path. Both memory and web search are used. The LLM
                  receives both context sources and is asked to synthesise them.

Decision flow
─────────────
  1. Check query for TEMPORAL keywords  → bias toward WEB
  2. Check query for PERSONAL keywords  → bias toward MEMORY
  3. Run memory search and inspect FAISS L2 distance
       • distance < CONF_HIGH  → memory is confident      (bias MEMORY)
       • distance > CONF_LOW   → memory has nothing useful (bias WEB)
  4. Apply bias table to pick final mode.
  5. If memory score is 0 (empty index) → always go WEB_ONLY.

Thresholds (tunable)
─────────────────────
  CONF_HIGH = 0.50   L2 distance.  Below → strong memory hit.
  CONF_LOW  = 1.50   L2 distance.  Above → memory has no useful result.
  (All-MiniLM-L6-v2 produces L2 distances typically in range 0.0–4.0)
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from MOKSHAIV3 import MokshBrain  # type: ignore


# ─────────────────────────────────────────────────────────────────────────────
# 1. RETRIEVAL MODES
# ─────────────────────────────────────────────────────────────────────────────

class RetrievalMode(Enum):
    MEMORY_ONLY = "memory_only"
    WEB_ONLY    = "web_only"
    HYBRID      = "hybrid"


# ─────────────────────────────────────────────────────────────────────────────
# 2. KEYWORD SETS  (extend freely — order does not matter)
# ─────────────────────────────────────────────────────────────────────────────

TEMPORAL_KEYWORDS: set[str] = {
    "current", "currently", "latest", "latest news", "right now",
    "today", "tonight", "this week", "this month", "this year",
    "recent", "recently", "just", "breaking", "live", "now",
    "news", "update", "2024", "2025", "2026", "happened",
    "trending", "announced", "released", "launched",
}

PERSONAL_KEYWORDS: set[str] = {
    "mritunjay", "mritunjay sharma", "moksh", "moksh ai",
    "you", "your", "my", "i am", "i have", "about me",
    "who are you", "who built", "who made", "who created",
    "what are you", "tell me about yourself",
    "rtx", "gpu", "deepfake", "project", "graduating",
}


# ─────────────────────────────────────────────────────────────────────────────
# 3. CONFIDENCE THRESHOLDS
# ─────────────────────────────────────────────────────────────────────────────

CONF_HIGH: float = 0.50  # L2 distance below this → strong memory match
CONF_LOW:  float = 1.50  # L2 distance above this → memory has no useful data

# Minimum number of vectors in the index to trust memory results
MIN_INDEX_SIZE: int = 3


# ─────────────────────────────────────────────────────────────────────────────
# 4. DECISION RESULT DATACLASS
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class DecisionResult:
    mode:              RetrievalMode
    memory_context:    str            = ""
    memory_distance:   float          = 999.0
    has_temporal:      bool           = False
    has_personal:      bool           = False
    reasoning:         str            = ""
    matched_keywords:  list[str]      = field(default_factory=list)


# ─────────────────────────────────────────────────────────────────────────────
# 5. KEYWORD DETECTION HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def _normalise(text: str) -> str:
    return re.sub(r"[^a-z0-9 ]", " ", text.lower())


def _detect_keywords(query_normalised: str, keyword_set: set[str]) -> list[str]:
    """Return which keywords from keyword_set appear in the query."""
    found = []
    for kw in keyword_set:
        # Use word-boundary matching so "my" does not match "mypy"
        if re.search(r"\b" + re.escape(kw) + r"\b", query_normalised):
            found.append(kw)
    return found


# ─────────────────────────────────────────────────────────────────────────────
# 6. MEMORY CONFIDENCE SCORER
# ─────────────────────────────────────────────────────────────────────────────

def _score_memory(brain: "MokshBrain", query: str) -> tuple[str, float]:
    """
    Returns (best_context_text, best_l2_distance).
    Distance 999.0 signals that the index is empty or search failed.
    """
    if brain.index.ntotal < MIN_INDEX_SIZE:
        return "", 999.0
    try:
        vec = np.array(brain.model.encode([query]), dtype="float32")
        distances, indices = brain.index.search(vec, min(3, brain.index.ntotal))
        best_dist = float(distances[0][0])
        top_texts = [
            brain.metadata[i]
            for i in indices[0]
            if i != -1 and i < len(brain.metadata)
        ]
        context = "\n".join(dict.fromkeys(top_texts))
        return context, best_dist
    except Exception:
        return "", 999.0


# ─────────────────────────────────────────────────────────────────────────────
# 7. MAIN DECISION FUNCTION
# ─────────────────────────────────────────────────────────────────────────────

def decide_retrieval_mode(query: str, brain: "MokshBrain") -> DecisionResult:
    """
    Analyse a user query and return an explicit RetrievalMode plus context.

    Decision table
    ══════════════
    Temporal?  Personal?  Memory distance      → Mode
    ─────────────────────────────────────────────────
    YES        NO         any                  → WEB_ONLY
    YES        YES        < CONF_HIGH          → HYBRID      (personal + live)
    YES        YES        ≥ CONF_HIGH          → WEB_ONLY    (memory stale)
    NO         YES        < CONF_HIGH          → MEMORY_ONLY (confident match)
    NO         YES        CONF_HIGH–CONF_LOW   → HYBRID
    NO         YES        > CONF_LOW           → HYBRID      (memory miss)
    NO         NO         < CONF_HIGH          → MEMORY_ONLY
    NO         NO         CONF_HIGH–CONF_LOW   → HYBRID
    NO         NO         > CONF_LOW           → WEB_ONLY
    empty index (ntotal < MIN_INDEX_SIZE)      → WEB_ONLY
    """
    q = _normalise(query)

    temporal_hits = _detect_keywords(q, TEMPORAL_KEYWORDS)
    personal_hits = _detect_keywords(q, PERSONAL_KEYWORDS)

    has_temporal = bool(temporal_hits)
    has_personal = bool(personal_hits)

    memory_context, memory_distance = _score_memory(brain, query)

    all_hits = temporal_hits + personal_hits

    # ── Empty index → always web ─────────────────────────────────────────────
    if brain.index.ntotal < MIN_INDEX_SIZE:
        return DecisionResult(
            mode=RetrievalMode.WEB_ONLY,
            memory_distance=memory_distance,
            has_temporal=has_temporal,
            has_personal=has_personal,
            reasoning="Memory index too small — routing to web.",
            matched_keywords=all_hits,
        )

    # ── Purely temporal, not personal → web ──────────────────────────────────
    if has_temporal and not has_personal:
        return DecisionResult(
            mode=RetrievalMode.WEB_ONLY,
            memory_distance=memory_distance,
            has_temporal=True,
            has_personal=False,
            reasoning=(
                f"Temporal keywords detected ({temporal_hits}) with no personal "
                "context — routing to web for real-time data."
            ),
            matched_keywords=all_hits,
        )

    # ── Temporal + personal ───────────────────────────────────────────────────
    if has_temporal and has_personal:
        if memory_distance < CONF_HIGH:
            return DecisionResult(
                mode=RetrievalMode.HYBRID,
                memory_context=memory_context,
                memory_distance=memory_distance,
                has_temporal=True,
                has_personal=True,
                reasoning=(
                    f"Personal query with confident memory (d={memory_distance:.3f}) "
                    "AND temporal keywords — combining both sources."
                ),
                matched_keywords=all_hits,
            )
        return DecisionResult(
            mode=RetrievalMode.WEB_ONLY,
            memory_distance=memory_distance,
            has_temporal=True,
            has_personal=True,
            reasoning=(
                f"Personal query but memory confidence is low (d={memory_distance:.3f}) "
                "and query is time-sensitive — routing to web."
            ),
            matched_keywords=all_hits,
        )

    # ── Personal, not temporal ────────────────────────────────────────────────
    if has_personal and not has_temporal:
        if memory_distance < CONF_HIGH:
            return DecisionResult(
                mode=RetrievalMode.MEMORY_ONLY,
                memory_context=memory_context,
                memory_distance=memory_distance,
                has_temporal=False,
                has_personal=True,
                reasoning=(
                    f"Personal query with high-confidence memory hit (d={memory_distance:.3f} "
                    f"< {CONF_HIGH}) — using memory only, skipping web to save latency."
                ),
                matched_keywords=all_hits,
            )
        return DecisionResult(
            mode=RetrievalMode.HYBRID,
            memory_context=memory_context,
            memory_distance=memory_distance,
            has_temporal=False,
            has_personal=True,
            reasoning=(
                f"Personal query but memory confidence is moderate/low (d={memory_distance:.3f}) "
                "— using hybrid to supplement memory with web."
            ),
            matched_keywords=all_hits,
        )

    # ── General query (no temporal, no personal) ─────────────────────────────
    if memory_distance < CONF_HIGH:
        return DecisionResult(
            mode=RetrievalMode.MEMORY_ONLY,
            memory_context=memory_context,
            memory_distance=memory_distance,
            has_temporal=False,
            has_personal=False,
            reasoning=(
                f"General query with strong memory match (d={memory_distance:.3f} "
                f"< {CONF_HIGH}) — memory only."
            ),
            matched_keywords=all_hits,
        )

    if memory_distance <= CONF_LOW:
        return DecisionResult(
            mode=RetrievalMode.HYBRID,
            memory_context=memory_context,
            memory_distance=memory_distance,
            has_temporal=False,
            has_personal=False,
            reasoning=(
                f"General query with partial memory match (d={memory_distance:.3f}, "
                f"range {CONF_HIGH}–{CONF_LOW}) — hybrid mode."
            ),
            matched_keywords=all_hits,
        )

    return DecisionResult(
        mode=RetrievalMode.WEB_ONLY,
        memory_distance=memory_distance,
        has_temporal=False,
        has_personal=False,
        reasoning=(
            f"General query with no useful memory context (d={memory_distance:.3f} "
            f"> {CONF_LOW}) — routing to web."
        ),
        matched_keywords=all_hits,
    )


# ─────────────────────────────────────────────────────────────────────────────
# 8. INTEGRATION SNIPPET  (paste this into MOKSHAIV3.0.py to upgrade it)
# ─────────────────────────────────────────────────────────────────────────────
#
# Replace the existing context-gathering block in MOKSHAIV3.0.py (around
# line 1049) with:
#
#   from agent_decision import decide_retrieval_mode, RetrievalMode
#
#   decision = decide_retrieval_mode(prompt, st.session_state.brain)
#   local_context = decision.memory_context          # pre-fetched by decider
#   web_context, sources = "", []
#
#   if decision.mode in (RetrievalMode.WEB_ONLY, RetrievalMode.HYBRID):
#       with st.spinner("// searching the web…"):
#           web_context, sources = web_search(prompt)
#
#   # Optionally surface the reasoning to the user:
#   # st.caption(f"// mode: {decision.mode.value} · {decision.reasoning}")
#
# ─────────────────────────────────────────────────────────────────────────────


# ─────────────────────────────────────────────────────────────────────────────
# 9. STANDALONE TEST
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys
    sys.path.insert(0, ".")

    # Minimal mock brain for testing without Ollama
    class MockBrain:
        class FakeIndex:
            ntotal = 10
            def search(self, vec, k):
                return [[0.3, 0.8, 1.7]], [[0, 1, 2]]
        index = FakeIndex()
        metadata = [f"fact_{i}" for i in range(10)]
        class FakeModel:
            def encode(self, texts):
                return [[0.0] * 384 for _ in texts]
        model = FakeModel()

    brain = MockBrain()

    test_queries = [
        ("Who is Mritunjay Sharma?",         "MEMORY_ONLY (personal + confident)"),
        ("What are the latest AI news?",      "WEB_ONLY (temporal)"),
        ("What is FAISS?",                    "MEMORY_ONLY or HYBRID (general + confident)"),
        ("What did Mritunjay do today?",      "WEB_ONLY (temporal + personal, low conf)"),
        ("Explain transformer architecture",  "HYBRID (general, partial match)"),
    ]

    print("\n── Agent Decision Layer — Test Results ──\n")
    for query, expected in test_queries:
        result = decide_retrieval_mode(query, brain)
        print(f"Query   : {query}")
        print(f"Expected: {expected}")
        print(f"Got     : {result.mode.value}")
        print(f"Reason  : {result.reasoning}")
        print(f"Distance: {result.memory_distance:.3f}")
        print()
