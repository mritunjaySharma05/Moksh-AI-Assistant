# Moksh AI v3.0 — Hybrid Agentic RAG System

A locally-running assistant that routes every query between vector memory and live web search before generating a grounded response.

---

## Overview

Moksh AI combines seven components:

- **LLM reasoning** via Llama 3 (Ollama), with Google Gemini 2.0 Flash as cloud fallback
- **Long-term vector memory** via FAISS and Sentence Transformers (all-MiniLM-L6-v2)
- **Live web search** via DuckDuckGo, which requires no API key
- **Agentic decision layer** that decides when to use memory, web, or both
- **Vision understanding** via llama3.2-vision
- **Voice input** via Whisper STT
- **Persistent chat history** saved across multiple named sessions

Each query is analysed before retrieval, routed through the selected data sources, and answered from the retrieved context.

---

## Key results

Measured on 25 questions across 5 categories using `llama3` via Ollama, against a baseline RAG system with no web search and no agentic layer.

| Metric | Moksh AI v3.0 | Baseline RAG | Difference |
|---|---|---|---|
| Overall accuracy | 92.0% | 64.0% | +28 pp |
| Average response latency | 4.447 s | 0.902 s | +3.5 s |
| Retrieval precision | 10.7% | 10.7% | No change |

Web search adds +28 pp of accuracy at the cost of roughly 5x higher latency.

---

## Architecture

```
User Input (text or voice)
        │
        ▼
┌───────────────────────────────────────────────────────────┐
│                  Agentic Decision Layer                   │
│              (agent_decision.py)                          │
│                                                           │
│  1. Detect TEMPORAL keywords  → bias toward WEB           │
│  2. Detect PERSONAL keywords  → bias toward MEMORY        │
│  3. Check FAISS L2 distance   → confidence threshold      │
│                                                           │
│  Output:  MEMORY_ONLY | WEB_ONLY | HYBRID                 │
└──────────┬──────────────────────┬────────────────────────┘
           │                      │
    ┌──────▼──────┐       ┌───────▼──────┐
    │ FAISS Brain │       │  DuckDuckGo  │
    │ IndexFlatL2 │       │  Web Search  │
    │  384-dim    │       │  5+2 results │
    └──────┬──────┘       └───────┬──────┘
           └──────────┬───────────┘
                      ▼
            System Prompt Builder
                      │
                      ▼
          ┌─────────────────────────┐
          │  LLM: Ollama (llama3)   │
          │  Fallback: Gemini 2.0   │
          └─────────────────────────┘
                      │
                      ▼
          Streamed Response + Sources
                      │
                      ▼
     Background: Auto Memory Extraction
```

---

## How routing works

`agent_decision.py` replaces a manual web-search checkbox with algorithmic routing. It classifies the query against two keyword sets, then checks the L2 distance of the nearest FAISS match to gauge whether memory alone is sufficient.

| Temporal? | Personal? | FAISS Distance | Mode |
|---|---|---|---|
| Yes | No | any | `WEB_ONLY` |
| Yes | Yes | < 0.50 | `HYBRID` |
| Yes | Yes | >= 0.50 | `WEB_ONLY` |
| No | Yes | < 0.50 | `MEMORY_ONLY` |
| No | Yes | 0.50 - 1.50 | `HYBRID` |
| No | No | < 0.50 | `MEMORY_ONLY` |
| No | No | 0.50 - 1.50 | `HYBRID` |
| No | No | > 1.50 | `WEB_ONLY` |

**Temporal keywords** (trigger web): `latest`, `today`, `news`, `current`, `2025`, `trending`

**Personal keywords** (trigger memory): `mritunjay`, `my`, `you`, `your`, `who built`, `deepfake`

The selected mode is shown as a caption under each response.

---

## Evaluation

The evaluation suite runs 25 questions through both systems and reports accuracy, latency, and retrieval precision. Run all commands from the `v3/` folder.

```bash
# Moksh AI only
python eval/evaluate.py

# Moksh AI against the baseline, which reproduces the table above
python eval/evaluate.py --compare

# Specify a different Ollama model
python eval/evaluate.py --model llama3.1

# Use Google Gemini instead of Ollama
python eval/evaluate.py --google-key AIza...
```

### Per-category accuracy

| Category | Moksh AI v3.0 | Baseline RAG |
|---|---|---|
| system_identity (5 Q) | 100% | 100% |
| technical_knowledge (9 Q) | 88.9% | 55.6% |
| general_knowledge (5 Q) | 100% | 40.0% |
| web_dependent (4 Q) | 100% | 75.0% |
| reasoning (2 Q) | 50% | 50% |

Results are written to `eval/eval_results.json`, `eval/baseline_results.json`, and `eval/comparison_results.json`. The committed copies of these files are the runs that produced the numbers above.

---

## Setup and run

### Prerequisites

- Python 3.10+
- [Ollama](https://ollama.com) installed and running

### 1. Pull models

```bash
ollama pull llama3
ollama pull llama3.2-vision   # optional, for image queries
```

### 2. Install dependencies

```bash
cd v3
pip install -r requirements.txt
```

### 3. Run

```bash
streamlit run MOKSHAIV3.0.py
```

The app opens at http://localhost:8501

### Optional extras

Voice input:

```bash
pip install streamlit-mic-recorder faster-whisper
```

Google Gemini fallback, used when Ollama is offline. Paste the key in the sidebar, or set the environment variable:

```bash
set GOOGLE_API_KEY=AIza...
```

### Using the app

| Action | How |
|---|---|
| Ask anything | Type in the chat box |
| Voice input | Click the mic button |
| Analyse an image | Upload jpg/png in sidebar, then Vision |
| Teach a fact | Sidebar, Teach Memory, Save |
| Switch sessions | Sidebar, Sessions dropdown |
| Toggle web search | Sidebar, Web search checkbox |
| See decision mode | Caption under each response |
| Export chat | Sidebar, Download chat (.md) |

### Deploy to Hugging Face Spaces

1. Create a new Space with SDK: Streamlit
2. Upload all files from the `v3/` folder
3. Add secret `GOOGLE_API_KEY` under Settings, Repository secrets
4. The Space installs `requirements.txt` and launches `app.py`

Ollama is unavailable on Spaces, so Google Gemini 2.0 Flash serves as the LLM there.

---

## Tech stack

| Layer | Technology | Version |
|---|---|---|
| LLM (local) | Llama 3 via Ollama | ollama 0.6.2 |
| LLM (cloud) | Gemini 2.0 Flash | google-generativeai 0.8.6 |
| Vector Store | FAISS IndexFlatL2 | faiss-cpu 1.13.2 |
| Embeddings | all-MiniLM-L6-v2 | sentence-transformers 5.4.1 |
| Web Search | DuckDuckGo DDGS | duckduckgo-search 8.1.1 |
| Voice STT | Whisper base (int8) | faster-whisper 1.2.1 |
| UI | Streamlit | 1.57.0 |
| Language | Python | 3.10+ |

---

## Project structure

```
v1/
├── moksh_v1.py
└── requirements.txt

v2/
├── moksh_v2.py
├── mokshai_v2.py
└── requirements.txt

v3/
├── MOKSHAIV3.0.py                  Main Streamlit application
├── agent_decision.py               Agentic retrieval decision module
├── app.py                          Hugging Face Spaces entry point
├── requirements.txt                Dependencies, pinned versions
├── README.md                       Pointer to this file
│
├── eval/
│   ├── evaluate.py                 Evaluation script, accuracy and latency
│   ├── baseline_rag.py             Baseline RAG for comparison
│   ├── evaluation_questions.json   25 test questions with expected answers
│   ├── eval_results.json           Moksh AI v3.0 results
│   ├── baseline_results.json       Baseline RAG results
│   └── comparison_results.json     Side-by-side comparison
│
└── docs/
    └── research_paper_info.txt     Full technical documentation
```

---

## Paper

The technical write-up is archived on Zenodo.

DOI: [10.5281/zenodo.20444127](https://doi.org/10.5281/zenodo.20444127)

---

## Author

**Mritunjay Sharma**, AI & ML Engineer

[GitHub](https://github.com/mritunjaySharma05) · [LinkedIn](https://linkedin.com/in/mritunjay-sharma05)

---

## Version history

### v3.0

- Added the agentic decision layer (`agent_decision.py`), replacing the manual web-search toggle with algorithmic routing
- Added Google Gemini 2.0 Flash as a cloud fallback for when Ollama is offline
- Added Whisper voice input
- Added multiple named sessions, with separate chat histories over shared memory
- Added automatic memory extraction on a background thread, storing facts after every response
- Expanded web search from text only to text and news combined, 7 results per query
- Added per-response timing metrics
- Added chat export, downloading any session as Markdown
- Added Hugging Face Spaces support (`app.py`)
- Added the evaluation suite: 25 questions, 3 metrics, baseline comparison

### v2

Text-only web search, manual retrieval toggle, single chat session, no cloud fallback, no voice input, and no evaluation suite.

---

## License

Released under the MIT License. See [LICENSE](LICENSE) for the full text.
