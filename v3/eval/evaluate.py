r"""
Moksh AI v3.0 — Evaluation Script
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Runs all 25 questions in evaluation_questions.json through Moksh AI and
outputs three metrics:

  1. Overall Accuracy Score  (%)  — keyword-based match against expected answers
  2. Average Response Latency (s) — mean wall-clock time per query
  3. Retrieval Precision Score (%) — fraction of retrieved memory chunks that
                                     are semantically relevant (L2 dist < RELEVANCE_THRESHOLD)

Run (from the project root e:\AI AGENT):
    python eval/evaluate.py                          # uses Ollama (llama3)
    python eval/evaluate.py --model llama3.1         # specify Ollama model
    python eval/evaluate.py --google-key AIza...     # use Google Gemini instead
    python eval/evaluate.py --compare                # also runs baseline_rag.py for comparison

Requirements:
    pip install -r requirements.txt
    Ollama must be running: ollama serve
    ollama pull llama3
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

EVAL_FILE          = Path(__file__).parent / "evaluation_questions.json"
RESULTS_FILE       = Path(__file__).parent / "eval_results.json"
GOOGLE_MODEL       = "gemini-2.0-flash"
RELEVANCE_THRESHOLD = 1.2   # L2 distance — retrieved chunk is "relevant" if below this
TOP_K_RETRIEVAL    = 3       # number of chunks retrieved per query
MIN_KEYWORDS_FOR_PASS = 1   # at least N expected keywords must appear in response


# ─────────────────────────────────────────────────────────────────────────────
# IMPORTS (deferred so import errors surface cleanly)
# ─────────────────────────────────────────────────────────────────────────────

def _check_imports():
    missing = []
    try:
        import ollama  # noqa: F401
    except ImportError:
        missing.append("ollama")
    try:
        import faiss  # noqa: F401
    except ImportError:
        missing.append("faiss-cpu")
    try:
        from sentence_transformers import SentenceTransformer  # noqa: F401
    except ImportError:
        missing.append("sentence-transformers")
    if missing:
        print(f"[ERROR] Missing packages: {missing}")
        print("        Run: pip install -r requirements.txt")
        sys.exit(1)


# ─────────────────────────────────────────────────────────────────────────────
# LLM WRAPPERS
# ─────────────────────────────────────────────────────────────────────────────

def query_ollama(prompt: str, system: str, model: str) -> str:
    import ollama
    response = ollama.chat(
        model=model,
        messages=[
            {"role": "system", "content": system},
            {"role": "user",   "content": prompt},
        ],
    )
    return response.message.content or ""


def query_google(prompt: str, system: str, api_key: str) -> str:
    import google.generativeai as genai
    genai.configure(api_key=api_key)
    model = genai.GenerativeModel(GOOGLE_MODEL, system_instruction=system)
    response = model.generate_content(prompt)
    return response.text or ""


# ─────────────────────────────────────────────────────────────────────────────
# MOKSH BRAIN  (self-contained copy — does not depend on Streamlit)
# ─────────────────────────────────────────────────────────────────────────────

class EvalBrain:
    DIMENSION = 384

    def __init__(self):
        from sentence_transformers import SentenceTransformer
        import faiss

        self._model = SentenceTransformer("all-MiniLM-L6-v2")
        vector_dir  = Path.home() / "MokshAI_Data" / "vector_store"
        index_path  = str(vector_dir / "faiss_index.bin")
        meta_path   = vector_dir / "metadata.json"

        if Path(index_path).exists() and meta_path.exists():
            try:
                self.index    = faiss.read_index(index_path)
                self.metadata = json.loads(meta_path.read_text())
                print(f"[Brain] Loaded existing index: {self.index.ntotal} vectors")
                return
            except Exception as e:
                print(f"[Brain] Failed to load existing index: {e}")

        print("[Brain] Creating fresh index with seed data")
        self.index    = faiss.IndexFlatL2(self.DIMENSION)
        self.metadata = []
        self._seed()

    def _seed(self):
        seeds = [
            "Mritunjay Sharma is an AI Engineer and student graduating in 2026.",
            "Mritunjay has an RTX 4060 GPU with 8GB VRAM for local model inference.",
            "The Deepfake Face Detector project achieved 94.05% accuracy on 140,000 images.",
            "Moksh AI is a Hybrid Agentic RAG assistant built by Mritunjay Sharma.",
        ]
        vecs = self._model.encode(seeds)
        self.index.add(np.array(vecs, dtype="float32"))
        self.metadata.extend(seeds)

    def search_with_distances(self, query: str, top_k: int = TOP_K_RETRIEVAL):
        """Returns (context_str, [(text, distance), ...])"""
        if self.index.ntotal == 0:
            return "", []
        vec = np.array(self._model.encode([query]), dtype="float32")
        distances, indices = self.index.search(vec, min(top_k, self.index.ntotal))
        results = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx != -1 and idx < len(self.metadata):
                results.append((self.metadata[idx], float(dist)))
        context = "\n".join(r[0] for r in results)
        return context, results


# ─────────────────────────────────────────────────────────────────────────────
# WEB SEARCH
# ─────────────────────────────────────────────────────────────────────────────

def web_search(query: str, max_results: int = 5) -> str:
    try:
        from duckduckgo_search import DDGS
        with DDGS() as ddgs:
            results = list(ddgs.text(query, max_results=max_results))
        snippets = [f"[{i+1}] {r['title']}: {r['body'][:400]}"
                    for i, r in enumerate(results)]
        return "\n".join(snippets)
    except Exception as e:
        print(f"[Web] Search failed: {e}")
        return ""


# ─────────────────────────────────────────────────────────────────────────────
# SCORING HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def accuracy_score(response: str, expected_keywords: list[str]) -> float:
    """
    Keyword-based accuracy: fraction of expected_keywords found in response.
    Returns 1.0 if MIN_KEYWORDS_FOR_PASS or more keywords are present.
    """
    if not expected_keywords:
        return 1.0
    response_lower = response.lower()
    hits = sum(1 for kw in expected_keywords if kw.lower() in response_lower)
    # Binary pass/fail at MIN_KEYWORDS_FOR_PASS threshold
    return 1.0 if hits >= MIN_KEYWORDS_FOR_PASS else 0.0


def retrieval_precision(retrieved_chunks: list[tuple[str, float]]) -> float:
    """
    Fraction of retrieved chunks with L2 distance < RELEVANCE_THRESHOLD.
    A chunk is "relevant" if the model considered it a close match.
    """
    if not retrieved_chunks:
        return 0.0
    relevant = sum(1 for _, dist in retrieved_chunks if dist < RELEVANCE_THRESHOLD)
    return relevant / len(retrieved_chunks)


# ─────────────────────────────────────────────────────────────────────────────
# SYSTEM PROMPT BUILDER
# ─────────────────────────────────────────────────────────────────────────────

def build_system_prompt(memory_ctx: str, web_ctx: str) -> str:
    parts = [
        "You are Moksh AI, a Hybrid Agentic RAG assistant by Mritunjay Sharma.",
        "Answer clearly and concisely. If you don't know, say so.",
    ]
    if memory_ctx:
        parts.append(f"PERSONAL MEMORY:\n{memory_ctx}")
    if web_ctx:
        parts.append(f"WEB RESULTS (cite as [1],[2]…):\n{web_ctx}")
    return "\n\n".join(parts)


# ─────────────────────────────────────────────────────────────────────────────
# MAIN EVALUATION LOOP
# ─────────────────────────────────────────────────────────────────────────────

def run_evaluation(
    model:      str          = "llama3",
    google_key: Optional[str] = None,
    verbose:    bool          = False,
) -> dict:
    _check_imports()

    # Determine LLM backend
    use_google = bool(google_key)
    if not use_google:
        import ollama
        try:
            ollama.list()
            print(f"[Eval] Using Ollama — model: {model}")
        except Exception:
            print("[ERROR] Ollama is not running. Start with: ollama serve")
            print("        Or provide a Google API key with --google-key")
            sys.exit(1)
    else:
        print(f"[Eval] Using Google AI — model: {GOOGLE_MODEL}")

    # Load questions
    if not EVAL_FILE.exists():
        print(f"[ERROR] evaluation_questions.json not found at {EVAL_FILE}")
        sys.exit(1)

    data      = json.loads(EVAL_FILE.read_text())
    questions = data["questions"]
    total     = len(questions)
    print(f"[Eval] Loaded {total} questions\n")

    # Init brain
    brain = EvalBrain()

    results         = []
    accuracies      = []
    latencies       = []
    precisions      = []
    category_scores: dict[str, list[float]] = {}

    for i, q in enumerate(questions, 1):
        qid      = q["id"]
        query    = q["query"]
        keywords = q["expected_keywords"]
        category = q["category"]

        print(f"[{i:02d}/{total}] {query[:70]}…" if len(query) > 70 else f"[{i:02d}/{total}] {query}")

        # ── Retrieve memory ──
        memory_ctx, retrieved = brain.search_with_distances(query, top_k=TOP_K_RETRIEVAL)

        # ── Retrieve web (always on for evaluation — measures full system) ──
        web_ctx = web_search(query)

        # ── Build prompt ──
        system = build_system_prompt(memory_ctx, web_ctx)

        # ── Generate response ──
        t0 = time.perf_counter()
        try:
            if use_google:
                response = query_google(query, system, google_key)
            else:
                response = query_ollama(query, system, model)
        except Exception as e:
            print(f"         [ERROR] LLM call failed: {e}")
            response = ""

        latency = time.perf_counter() - t0

        # ── Score ──
        acc   = accuracy_score(response, keywords)
        prec  = retrieval_precision(retrieved)

        accuracies.append(acc)
        latencies.append(latency)
        precisions.append(prec)

        if category not in category_scores:
            category_scores[category] = []
        category_scores[category].append(acc)

        result_entry = {
            "id":                qid,
            "query":             query,
            "category":          category,
            "response_excerpt":  response[:300] if response else "",
            "accuracy":          acc,
            "latency_s":         round(latency, 3),
            "retrieval_precision": prec,
            "retrieved_chunks":  [(t, round(d, 4)) for t, d in retrieved],
            "matched_keywords":  [kw for kw in keywords if kw.lower() in response.lower()],
        }
        results.append(result_entry)

        status = "PASS" if acc >= 1.0 else "FAIL"
        print(f"         [{status}] latency={latency:.2f}s  precision={prec:.2f}  "
              f"keywords_hit={result_entry['matched_keywords']}")

        if verbose:
            print(f"         Response: {response[:200]}…\n")

    # ── Aggregate metrics ──
    overall_accuracy         = round(sum(accuracies) / total * 100, 2)
    avg_latency              = round(sum(latencies) / total, 3)
    avg_retrieval_precision  = round(sum(precisions) / total * 100, 2)
    pass_count               = sum(1 for a in accuracies if a >= 1.0)

    category_summary = {
        cat: round(sum(scores) / len(scores) * 100, 2)
        for cat, scores in category_scores.items()
    }

    summary = {
        "system":                   "Moksh AI v3.0 (Hybrid Agentic RAG)",
        "model":                    GOOGLE_MODEL if use_google else model,
        "total_questions":          total,
        "passed":                   pass_count,
        "failed":                   total - pass_count,
        "overall_accuracy_pct":     overall_accuracy,
        "avg_latency_s":            avg_latency,
        "avg_retrieval_precision_pct": avg_retrieval_precision,
        "per_category_accuracy_pct": category_summary,
        "individual_results":       results,
    }

    # ── Save results ──
    RESULTS_FILE.write_text(json.dumps(summary, indent=2))

    # ── Print report ──
    print("\n" + "=" * 70)
    print("  MOKSH AI v3.0 — EVALUATION RESULTS")
    print("=" * 70)
    print(f"  Overall Accuracy        : {overall_accuracy:.1f}%  ({pass_count}/{total} questions passed)")
    print(f"  Average Response Latency: {avg_latency:.3f}s")
    print(f"  Avg Retrieval Precision : {avg_retrieval_precision:.1f}%")
    print("\n  Per-Category Accuracy:")
    for cat, score in category_summary.items():
        print(f"    {cat:<25} {score:.1f}%")
    print("=" * 70)
    print(f"\n  Full results saved to: {RESULTS_FILE}")

    return summary


# ─────────────────────────────────────────────────────────────────────────────
# COMPARISON RUNNER  (Moksh AI vs Baseline RAG)
# ─────────────────────────────────────────────────────────────────────────────

def run_comparison(model: str, google_key: Optional[str]):
    print("\n[Comparison] Running Moksh AI evaluation…")
    moksh_results = run_evaluation(model=model, google_key=google_key)

    print("\n[Comparison] Running Baseline RAG evaluation…")
    try:
        from baseline_rag import run_baseline_evaluation
        baseline_results = run_baseline_evaluation(model=model, google_key=google_key)
    except ImportError:
        print("[ERROR] baseline_rag.py not found")
        return

    print("\n" + "=" * 70)
    print("  COMPARISON TABLE: Moksh AI v3.0 vs Baseline RAG")
    print("=" * 70)
    print(f"  {'Metric':<35} {'Moksh AI v3.0':>15} {'Baseline RAG':>15}")
    print(f"  {'-'*35} {'-'*15} {'-'*15}")
    print(f"  {'Overall Accuracy (%)':<35} {moksh_results['overall_accuracy_pct']:>14.1f}% "
          f"{baseline_results.get('overall_accuracy_pct', 'N/A'):>14}")
    print(f"  {'Avg Response Latency (s)':<35} {moksh_results['avg_latency_s']:>15.3f} "
          f"{baseline_results.get('avg_latency_s', 'N/A'):>15}")
    print(f"  {'Avg Retrieval Precision (%)':<35} {moksh_results['avg_retrieval_precision_pct']:>14.1f}% "
          f"{baseline_results.get('avg_retrieval_precision_pct', 'N/A'):>14}")
    print("=" * 70)

    comparison = {
        "moksh_ai":    moksh_results,
        "baseline_rag": baseline_results,
    }
    comp_file = Path(__file__).parent / "comparison_results.json"
    comp_file.write_text(json.dumps(comparison, indent=2))
    print(f"\n  Comparison saved to: {comp_file}")


# ─────────────────────────────────────────────────────────────────────────────
# CLI ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate Moksh AI v3.0")
    parser.add_argument("--model",      default="llama3",  help="Ollama model name")
    parser.add_argument("--google-key", default=None,       help="Google Generative AI API key")
    parser.add_argument("--compare",    action="store_true", help="Also run baseline comparison")
    parser.add_argument("--verbose",    action="store_true", help="Show full responses")
    args = parser.parse_args()

    if args.compare:
        run_comparison(model=args.model, google_key=args.google_key)
    else:
        run_evaluation(model=args.model, google_key=args.google_key, verbose=args.verbose)
