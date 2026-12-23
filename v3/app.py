"""
Moksh AI v3.0 — Hugging Face Spaces Entry Point
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
HF Spaces automatically runs the file named app.py.
This file adapts Moksh AI for the Spaces environment:

  • Ollama is NOT available on Spaces — Google Generative AI is the only LLM.
  • GOOGLE_API_KEY must be set as a Space Secret (Settings → Repository secrets).
  • FAISS index is stored in /tmp (ephemeral; reseeds on each cold start).
  • Voice input requires streamlit-mic-recorder (listed in requirements.txt).
  • DuckDuckGo web search works without API keys.

Spaces hardware: CPU Basic (free tier) is sufficient.

Setup on HF Spaces:
  1. Create a new Space → SDK: Streamlit
  2. Upload all project files
  3. Add Secret: GOOGLE_API_KEY = your_key
  4. The Space will auto-install requirements.txt and launch this file.
"""

import os
import sys
from pathlib import Path

# ─────────────────────────────────────────────────────────────────────────────
# HF SPACES ENVIRONMENT DETECTION
# ─────────────────────────────────────────────────────────────────────────────

IS_HF_SPACES = os.getenv("SPACE_ID") is not None or os.getenv("HF_SPACE") is not None

if IS_HF_SPACES:
    # Force ephemeral storage to /tmp (writable on Spaces)
    os.environ.setdefault("MOKSH_DATA_DIR", "/tmp/MokshAI_Data")

    # Disable Ollama (not available on Spaces)
    os.environ["MOKSH_OLLAMA_DISABLED"] = "1"

    # Pick up GOOGLE_API_KEY from Spaces secrets
    _gkey = os.getenv("GOOGLE_API_KEY", "")
    if not _gkey:
        print("[app.py] WARNING: GOOGLE_API_KEY secret is not set.")
        print("         Go to Space Settings → Repository secrets → Add GOOGLE_API_KEY")


# ─────────────────────────────────────────────────────────────────────────────
# PATCH PATH & LAUNCH MAIN APP
# ─────────────────────────────────────────────────────────────────────────────

# Add project root to path so MOKSHAIV3.0 imports work
sys.path.insert(0, str(Path(__file__).parent))

# Monkey-patch the data directory if overridden by env var
_custom_dir = os.getenv("MOKSH_DATA_DIR")
if _custom_dir:
    import importlib
    import types

    # We need to patch SAVE_DIR etc. before MOKSHAIV3.0 is imported.
    # The cleanest way: set env var that the main module reads on import.
    # MOKSHAIV3.0 uses Path.home() / "MokshAI_Data" — override via sys.modules trick.
    from pathlib import PurePosixPath

    _orig_home = Path.home

    def _patched_home():
        return Path(_custom_dir).parent

    Path.home = staticmethod(_patched_home)  # type: ignore[assignment]

# Import and execute the main Streamlit application
# Streamlit re-runs this entire module on each interaction, so the exec
# approach below is equivalent to `streamlit run MOKSHAIV3.0.py`.
_main_app = Path(__file__).parent / "MOKSHAIV3.0.py"

if not _main_app.exists():
    import streamlit as st
    st.error(
        "MOKSHAIV3.0.py not found. Make sure all project files are uploaded to the Space."
    )
    st.stop()
else:
    with open(_main_app, encoding="utf-8") as _f:
        _code = compile(_f.read(), str(_main_app), "exec")

    # Execute in a namespace that looks like __main__ so Streamlit decorators work
    _ns = {
        "__name__":    "__main__",
        "__file__":    str(_main_app),
        "__builtins__": __builtins__,
    }
    exec(_code, _ns)  # noqa: S102
