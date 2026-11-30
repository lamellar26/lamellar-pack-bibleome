"""Local Staging SQLite store for Bibleome O/I/A drafts (never writes to Bibleome prod DB)."""

from __future__ import annotations

import json
import os
import sqlite3
import time
from typing import Any

DEFAULT_STAGING_DB = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "data",
    "staging.db",
)


class StagingStore:
    """Stores Round 1 local drafts, deterministic check reports, and Phase 2 review verdicts."""

    def __init__(self, db_path: str | None = None) -> None:
        self.db_path = db_path or DEFAULT_STAGING_DB
        os.makedirs(os.path.dirname(os.path.abspath(self.db_path)), exist_ok=True)
        self._init_db()

    def _conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        return conn

    def _init_db(self) -> None:
        with self._conn() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS drafts (
                    draft_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    passage_id INTEGER NOT NULL,
                    ref TEXT NOT NULL,
                    model TEXT NOT NULL,
                    round_name TEXT NOT NULL DEFAULT 'round1_local',
                    status TEXT NOT NULL DEFAULT 'draft_local_v5',
                    raw_json TEXT NOT NULL,
                    check_passed INTEGER NOT NULL DEFAULT 0,
                    check_report TEXT NOT NULL,
                    bounces INTEGER NOT NULL DEFAULT 0,
                    elapsed_s REAL DEFAULT 0,
                    session_id TEXT DEFAULT '',
                    juice_verdict TEXT DEFAULT '',
                    created_at REAL NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_drafts_pid_created
                ON drafts (passage_id, created_at DESC)
                """
            )

    def save_draft(
        self,
        passage_id: int,
        ref: str,
        model: str,
        raw_json: str | dict[str, Any],
        check_report: dict[str, Any],
        bounces: int = 0,
        elapsed_s: float = 0.0,
        session_id: str = "",
        round_name: str = "round1_local",
        status: str | None = None,
    ) -> int:
        passed = 1 if check_report.get("passed") else 0
        st = status or ("draft_local_v5" if passed else "failed_gates")
        body = raw_json if isinstance(raw_json, str) else json.dumps(raw_json, ensure_ascii=False)
        with self._conn() as conn:
            cur = conn.execute(
                """
                INSERT INTO drafts (
                    passage_id, ref, model, round_name, status,
                    raw_json, check_passed, check_report, bounces,
                    elapsed_s, session_id, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    int(passage_id),
                    ref,
                    model,
                    round_name,
                    st,
                    body,
                    passed,
                    json.dumps(check_report, ensure_ascii=False),
                    int(bounces),
                    float(elapsed_s),
                    session_id,
                    time.time(),
                ),
            )
            return int(cur.lastrowid)

    def list_drafts(self, passage_id: int | None = None, limit: int = 20) -> list[dict[str, Any]]:
        with self._conn() as conn:
            if passage_id is not None:
                rows = conn.execute(
                    "SELECT * FROM drafts WHERE passage_id = ? ORDER BY created_at DESC LIMIT ?",
                    (int(passage_id), int(limit)),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM drafts ORDER BY created_at DESC LIMIT ?",
                    (int(limit),),
                ).fetchall()
        return [dict(r) for r in rows]

    def get_draft(self, draft_id: int) -> dict[str, Any] | None:
        with self._conn() as conn:
            row = conn.execute("SELECT * FROM drafts WHERE draft_id = ?", (int(draft_id),)).fetchone()
        return dict(row) if row else None
