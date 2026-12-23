"""
Moksh AI — Baseline RAG System
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
A minimal, non-agentic RAG system for direct comparison against Moksh AI v3.0.

What this system does NOT have (intentionally):
  ✗  No web search / DuckDuckGo integration
  ✗  No agentic decision layer
  ✗  No Google AI cloud fallback
  ✗  No voice input
  ✗  No multiple sessions
  ✗  No auto memory extraction
  ✗  No streaming responses
  ✗  No vision support

What it DOES have (same as Moksh AI v3.0):
  ✓  FAISS vector store with all-MiniLM-L6-v2 embeddings
  ✓  Same seed data in the index
  ✓  Same LLM (llama3 via Ollama)
  ✓  Same top_k=3 retrieval
  ✓  Same prompt structure for context injection

This file serves two purposes:
  1. run_baseline_evaluation() — called by evaluate.py --compare
  2. Standalone Streamlit app — streamlit run baseline_rag.py

Run standalone UI (from project root):
    streamlit run eval/baseline_rag.py

Run evaluation only (from project root):
    python eval/baseline_rag.py --eval
    python eval/baseline_rag.py --eval --model llama3.1
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Optional

import numpy as np

# ─────────────────────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────────────────────

DIMENSION          = 384
TOP_K              = 3
MAX_HISTORY        = 8
SAVE_DIR           = Path.home() / "MokshAI_Data"
VECTOR_DIR         = SAVE_DIR / "vector_store"
RELEVANCE_THRESHOLD = 1.2   # same as evaluate.py
MIN_KEYWORDS_FOR_PASS = 1


# ─────────────────────────────────────────────────────────────────────────────
# EMBEDDING MODEL  (shared with main app — uses same cache dir)
# ─────────────────────────────────────────────────────────────────────────────

_embedding_model = None

def get_embedding_model():
    global _embedding_model
    if _embedding_model is None:
        from sentence_transformers import SentenceTransformer
        _embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
    return _embedding_model


# ─────────────────────────────────────────────────────────────────────────────
# SIMPLE RAG BRAIN  (FAISS only — no web, no agentic logic)
# ─────────────────────────────────────────────────────────────────────────────

class SimpleRAGBrain:
    def __init__(self):
        import faiss
        model     = get_embedding_model()
        index_path = str(VECTOR_DIR / "faiss_index.bin")
        meta_path  = VECTOR_DIR / "metadata.json"

        if Path(index_path).exists() and meta_path.exists():
            try:
                self.index    = faiss.read_index(index_path)
                self.metadata = json.loads(meta_path.read_text())
                return
            except Exception:
                pass

        self.index    = faiss.IndexFlatL2(DIMENSION)
        self.metadata = []
        seeds = [
            "Mritunjay Sharma is an AI Engineer and student graduating in 2026.",
            "Mritunjay has an RTX 4060 GPU with 8GB VRAM for local model inference.",
            "The Deepfake Face Detector project achieved 94.05% accuracy on 140,000 images.",
            "Moksh AI is a Hybrid Agentic RAG assistant built by Mritunjay Sharma.",
        ]
        vecs = model.encode(seeds)
        self.index.add(np.array(vecs, dtype="float32"))
        self.metadata.extend(seeds)

    def search(self, query: str, top_k: int = TOP_K) -> tuple[str, list[tuple[str, float]]]:
        if self.index.ntotal == 0:
            return "", []
        model = get_embedding_model()
        vec   = np.array(model.encode([query]), dtype="float32")
        distances, indices = self.index.search(vec, min(top_k, self.index.ntotal))
        results = [
            (self.metadata[i], float(d))
            for d, i in zip(distances[0], indices[0])
            if i != -1 and i < len(self.metadata)
        ]
        context = "\n".join(r[0] for r in results)
        return context, results

    def add(self, texts: list[str]):
        model = get_embedding_model()
        new   = [t for t in texts if t not in self.metadata]
        if not new:
            return
        vecs = model.encode(new)
        self.index.add(np.array(vecs, dtype="float32"))
        self.metadata.extend(new)


# ─────────────────────────────────────────────────────────────────────────────
# LLM QUERY  (non-streaming — simpler for eval and baseline comparison)
# ─────────────────────────────────────────────────────────────────────────────

def query_llm(prompt: str, context: str, model: str = "llama3",
              google_key: Optional[str] = None, history: list = None) -> str:
    system = (
        "You are a simple RAG assistant. Answer the question using only "
        "the provided context. If the context does not contain the answer, "
        "say you don't know.\n\n"
        f"CONTEXT:\n{context}" if context else
        "You are a simple RAG assistant. Answer the question using your knowledge."
    )

    messages = [{"role": "system", "content": system}]
    for msg in (history or [])[-MAX_HISTORY:]:
        messages.append({"role": msg["role"], "content": msg["content"]})
    messages.append({"role": "user", "content": prompt})

    if google_key:
        import google.generativeai as genai
        genai.configure(api_key=google_key)
        g_model = genai.GenerativeModel("gemini-2.0-flash", system_instruction=system)
        return g_model.generate_content(prompt).text or ""
    else:
        import ollama
        resp = ollama.chat(model=model, messages=messages)
        return resp.message.content or ""


# ─────────────────────────────────────────────────────────────────────────────
# BASELINE EVALUATION FUNCTION  (called by evaluate.py --compare)
# ─────────────────────────────────────────────────────────────────────────────

def run_baseline_evaluation(
    model:      str           = "llama3",
    google_key: Optional[str] = None,
) -> dict:
    eval_file = Path(__file__).parent / "evaluation_questions.json"
    if not eval_file.exists():
        print("[ERROR] evaluation_questions.json not found")
        return {}

    questions = json.loads(eval_file.read_text())["questions"]
    brain     = SimpleRAGBrain()

    accuracies, latencies, precisions = [], [], []
    results = []
    category_scores: dict[str, list[float]] = {}

    print(f"\n[Baseline] Running {len(questions)} questions (RAG only, no web search)")

    for i, q in enumerate(questions, 1):
        query    = q["query"]
        keywords = q["expected_keywords"]
        category = q["category"]

        context, retrieved = brain.search(query)

        t0 = time.perf_counter()
        try:
            response = query_llm(query, context, model=model, google_key=google_key)
        except Exception as e:
            print(f"  [{i:02d}] ERROR: {e}")
            response = ""
        latency = time.perf_counter() - t0

        response_lower = response.lower()
        hits = sum(1 for kw in keywords if kw.lower() in response_lower)
        acc  = 1.0 if hits >= MIN_KEYWORDS_FOR_PASS else 0.0
        prec = sum(1 for _, d in retrieved if d < RELEVANCE_THRESHOLD) / max(len(retrieved), 1)

        accuracies.append(acc)
        latencies.append(latency)
        precisions.append(prec)

        if category not in category_scores:
            category_scores[category] = []
        category_scores[category].append(acc)

        status = "PASS" if acc >= 1.0 else "FAIL"
        print(f"  [{i:02d}/{len(questions)}] [{status}] {query[:60]:<60} latency={latency:.2f}s")

        results.append({
            "id":                   q["id"],
            "query":                query,
            "category":             category,
            "response_excerpt":     response[:300],
            "accuracy":             acc,
            "latency_s":            round(latency, 3),
            "retrieval_precision":  prec,
        })

    total             = len(questions)
    overall_accuracy  = round(sum(accuracies) / total * 100, 2)
    avg_latency       = round(sum(latencies) / total, 3)
    avg_precision     = round(sum(precisions) / total * 100, 2)
    pass_count        = sum(1 for a in accuracies if a >= 1.0)

    summary = {
        "system":                     "Baseline RAG (no web search, no agentic layer)",
        "model":                      model,
        "total_questions":            total,
        "passed":                     pass_count,
        "failed":                     total - pass_count,
        "overall_accuracy_pct":       overall_accuracy,
        "avg_latency_s":              avg_latency,
        "avg_retrieval_precision_pct": avg_precision,
        "per_category_accuracy_pct":  {
            cat: round(sum(s) / len(s) * 100, 2)
            for cat, s in category_scores.items()
        },
        "individual_results":         results,
    }

    results_file = Path(__file__).parent / "baseline_results.json"
    results_file.write_text(json.dumps(summary, indent=2))

    print(f"\n[Baseline] Accuracy={overall_accuracy:.1f}% | "
          f"Latency={avg_latency:.3f}s | "
          f"Precision={avg_precision:.1f}%")
    print(f"[Baseline] Results saved to: {results_file}")

    return summary


# ─────────────────────────────────────────────────────────────────────────────
# STREAMLIT UI  (simple baseline chat interface)
# ─────────────────────────────────────────────────────────────────────────────

def run_streamlit_ui():
    import streamlit as st

    st.set_page_config(page_title="Baseline RAG", page_icon="🔷", layout="centered")
    st.title("🔷 Baseline RAG System")
    st.caption("Simple retrieve-then-generate. No web search, no agentic decisions.")

    if "brain" not in st.session_state:
        st.session_state.brain = SimpleRAGBrain()
    if "history" not in st.session_state:
        st.session_state.history = []

    # Sidebar
    with st.sidebar:
        st.header("Config")
        model = st.text_input("Ollama model", value="llama3")
        if st.button("Clear chat"):
            st.session_state.history = []
            st.rerun()
        st.metric("Memory vectors", st.session_state.brain.index.ntotal)

    # Display history
    for msg in st.session_state.history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    # Input
    prompt = st.chat_input("Ask something…")
    if prompt:
        st.session_state.history.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Retrieving and generating…"):
                context, retrieved = st.session_state.brain.search(prompt)
                t0       = time.perf_counter()
                response = query_llm(prompt, context, model=model,
                                     history=st.session_state.history[:-1])
                latency  = time.perf_counter() - t0

            st.markdown(response)
            st.caption(f"Latency: {latency:.2f}s · Retrieved {len(retrieved)} chunks · No web search")

            if retrieved:
                with st.expander("Retrieved memory chunks"):
                    for text, dist in retrieved:
                        st.write(f"• `dist={dist:.3f}` — {text}")

        st.session_state.history.append({"role": "assistant", "content": response})


# ─────────────────────────────────────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Baseline RAG system")
    parser.add_argument("--eval",       action="store_true", help="Run evaluation")
    parser.add_argument("--model",      default="llama3",    help="Ollama model")
    parser.add_argument("--google-key", default=None,        help="Google API key")
    args = parser.parse_args()

    if args.eval:
        run_baseline_evaluation(model=args.model, google_key=args.google_key)
    else:
        # Streamlit cannot be invoked from __main__ directly — inform user
        print("Run the Streamlit UI with:")
        print("    streamlit run baseline_rag.py")
        print("\nRun evaluation with:")
        print("    python baseline_rag.py --eval")
else:
    # When imported by Streamlit, launch the UI
    run_streamlit_ui()
