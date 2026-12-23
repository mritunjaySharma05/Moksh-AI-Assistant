# Moksh AI v3.0

This folder contains the v3.0 release: a Hybrid Agentic RAG assistant that routes every query between vector memory and live web search before generating a grounded response.

Full documentation, architecture, evaluation results, and setup instructions are in the [repository README](../README.md).

## Quick start

Run from this folder:

```bash
pip install -r requirements.txt
streamlit run MOKSHAIV3.0.py
```

## Contents

| Path | Purpose |
|---|---|
| `MOKSHAIV3.0.py` | Main Streamlit application |
| `agent_decision.py` | Agentic retrieval decision module |
| `app.py` | Hugging Face Spaces entry point |
| `requirements.txt` | Dependencies, pinned versions |
| `eval/` | Evaluation suite and recorded results |
| `docs/research_paper_info.txt` | Full technical documentation |

## Evaluation

Reproduce the published comparison from this folder:

```bash
python eval/evaluate.py --compare
```

## Paper

DOI: [10.5281/zenodo.20444127](https://doi.org/10.5281/zenodo.20444127)
