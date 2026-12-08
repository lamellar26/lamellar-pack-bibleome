"""Project 160: Zero-Local-GPU Grok Client (routes cleanly to Server02 ~/.grok/bin/grok over LAN SSH)."""

from __future__ import annotations

import json
import os
import re
import shlex
import subprocess
import time
from typing import Any

DEFAULT_GROK_MODEL = os.environ.get("BIBLEOME_GROK_MODEL", "grok-4.7-build-fast")
DEFAULT_GROK_EFFORT = os.environ.get("BIBLEOME_GROK_EFFORT", "medium")
from bibleomecore.env_cfg import get_env as _get_env
S2_SSH_HOST = _get_env("BIBLEOME_GROK_SSH_HOST", "")
S2_SSH_PORT = _get_env("BIBLEOME_GROK_SSH_PORT", "22")
USE_LOCAL_GROK = os.environ.get("BIBLEOME_GROK_LOCAL", "0") == "1"


def extract_json_object(raw_text: str) -> dict[str, Any]:
    s = (raw_text or "").strip()
    m = re.search(r"```(?:json)?\s*(\{.*\})\s*```", s, re.S | re.I)
    if m:
        return json.loads(m.group(1))
    i = s.find("{")
    j = s.rfind("}")
    if i != -1 and j > i:
        return json.loads(s[i : j + 1])
    raise ValueError(f"Could not extract JSON object from Grok response: {s[:280]}")


def call_grok_json(
    prompt: str,
    *,
    model: str = DEFAULT_GROK_MODEL,
    effort: str = DEFAULT_GROK_EFFORT,
    timeout_sec: int = 240,
    retries: int = 2,
) -> dict[str, Any]:
    """Invoke Grok CLI with 0% local GPU (stdin-piped to avoid shell-quoting issues)."""
    remote_runner = (
        "import os, sys, subprocess; "
        "p = sys.stdin.read(); "
        f"cmd = [os.path.expanduser('~/.grok/bin/grok'), '-p', p, '--model', {model!r}, "
        f"'--reasoning-effort', {effort!r}, '--disable-web-search', '--output-format', 'text']; "
        "r = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, text=True, cwd='/tmp'); "
        "sys.stdout.write(r.stdout); sys.stderr.write(r.stderr); sys.exit(r.returncode)"
    )

    if USE_LOCAL_GROK:
        cmd = ["python3", "-c", remote_runner]
    else:
        cmd = [
            "ssh", "-p", S2_SSH_PORT,
            "-o", "BatchMode=yes",
            "-o", "ConnectTimeout=15",
            S2_SSH_HOST,
            f"python3 -c {shlex.quote(remote_runner)}",
        ]

    last_err: Exception | None = None
    for attempt in range(1, retries + 2):
        try:
            proc = subprocess.run(
                cmd,
                input=prompt,
                capture_output=True,
                text=True,
                timeout=timeout_sec,
            )
            if proc.returncode != 0:
                raise RuntimeError(f"Grok rc={proc.returncode}: {(proc.stderr or proc.stdout)[:350]}")
            return extract_json_object(proc.stdout)
        except Exception as exc:
            last_err = exc
            if attempt <= retries:
                time.sleep(3 * attempt)
    raise RuntimeError(f"Grok call failed after {retries + 1} attempts: {last_err}")
