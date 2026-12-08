"""Project 158 (BM5.2): Optional Stage 1.6 4-Way Mesh Hook for bibleomecore.

Opt-in via BIBLEOME_ENABLE_MESH_HOOK=1. Invokes the grok02gram-powered deterministic
whitelist + anti-hallucination mesh extractor (mesh_extractor.py)
with zero local GPU usage and zero interference with Stage 1 / Stage 1.5 OIA pipelines.
"""

from __future__ import annotations

import os
import subprocess
import sys
from typing import Any

MESH_DIR = os.environ.get("BIBLEOME_MESH_DIR", "")


def is_mesh_hook_enabled() -> bool:
    return os.environ.get("BIBLEOME_ENABLE_MESH_HOOK", "0").strip().lower() in ("1", "true", "yes")


def run_stage16_for_book(book_no: int, *, batch_size: int = 12, workers: int = 3) -> dict[str, Any]:
    """Run Stage 1.6 pending-passage mesh extraction for a book via grok02gram CLI."""
    script = os.path.join(MESH_DIR, "mesh_extractor.py")
    if not os.path.exists(script):
        return {"ok": False, "error": f"mesh_extractor.py not found at {script}"}
    env = {**os.environ, "PYTHONPATH": MESH_DIR}
    proc = subprocess.run(
        [sys.executable, script, "--books", str(int(book_no)), "--batch-size", str(batch_size), "--workers", str(workers)],
        env=env,
        capture_output=True,
        text=True,
    )
    return {
        "ok": proc.returncode == 0,
        "returncode": proc.returncode,
        "stdout_tail": (proc.stdout or "")[-600:],
        "stderr_tail": (proc.stderr or "")[-400:],
    }
