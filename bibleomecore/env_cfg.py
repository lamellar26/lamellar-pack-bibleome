# -*- coding: utf-8 -*-
"""Environment & optional local .env loader for bibleomecore (zero hardcoded credentials)."""
from __future__ import annotations

import os
from pathlib import Path

_LOCAL_ENV_CACHE: dict[str, str] | None = None


def _load_local_env() -> dict[str, str]:
    global _LOCAL_ENV_CACHE
    if _LOCAL_ENV_CACHE is not None:
        return _LOCAL_ENV_CACHE
    out: dict[str, str] = {}
    env_file = os.environ.get("BIBLEOME_ENV_FILE", "").strip()
    candidates = [Path(env_file)] if env_file else [Path.home() / ".config" / "bibleome" / "local.env"]
    for p in candidates:
        if p.is_file():
            try:
                for line in p.read_text(encoding="utf-8").splitlines():
                    s = line.strip()
                    if not s or s.startswith("#") or "=" not in s:
                        continue
                    k, v = s.split("=", 1)
                    out[k.strip()] = v.strip().strip('"').strip("'")
                break
            except OSError:
                pass
    _LOCAL_ENV_CACHE = out
    return out


def get_env(key: str, default: str = "") -> str:
    val = os.environ.get(key)
    if val is not None and val != "":
        return val
    return _load_local_env().get(key, default)


def get_db_cfg(database: str | None = None) -> dict[str, str]:
    return dict(
        host=get_env("BIBLEOME_DB_HOST", "127.0.0.1"),
        user=get_env("BIBLEOME_DB_USER", "bibleome"),
        password=get_env("BIBLEOME_DB_PASS", ""),
        database=database or get_env("BIBLEOME_DB_NAME", "bibleome"),
        charset="utf8mb4",
    )
