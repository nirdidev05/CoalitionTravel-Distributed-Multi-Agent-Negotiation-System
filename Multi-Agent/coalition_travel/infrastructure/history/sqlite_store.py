"""SQLite history of the runs of the application (final mission, P4): requests, model calls, steps, results.

One run is one thing the person did: a model test or a complete simulation. It holds

* the ``runs`` row: the original request, the model asked for and the model that answered, the status,
  the duration and a short summary;
* its ``events``: every step in order (extraction, grounding, each question and answer, each stage of
  the planning with its real duration, errors), each with a JSON payload;
* its ``artifacts``: named JSON documents (the raw model answer, the validation, the reports, the
  proposal).

The request text is kept because the history shows it; it is the person's own data, stored locally,
and ``delete_run`` removes a run with everything that belongs to it. Nothing else personal is stored,
no secret exists to store. Each call opens its own short connection (the API serves requests from
several threads); the database runs in WAL mode so a reader never blocks the writer.
"""

import csv
import io
import json
import sqlite3
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    finished_at TEXT,
    kind TEXT NOT NULL,
    status TEXT NOT NULL,
    request_text TEXT,
    reference_date TEXT,
    model_requested TEXT,
    model_served TEXT,
    duration_ms REAL,
    summary_json TEXT,
    error TEXT
);
CREATE TABLE IF NOT EXISTS events (
    run_id TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
    seq INTEGER NOT NULL,
    at TEXT NOT NULL,
    step TEXT NOT NULL,
    status TEXT NOT NULL,
    duration_ms REAL,
    payload_json TEXT,
    PRIMARY KEY (run_id, seq)
);
CREATE TABLE IF NOT EXISTS artifacts (
    run_id TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
    name TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    PRIMARY KEY (run_id, name)
);
CREATE INDEX IF NOT EXISTS runs_created ON runs(created_at DESC);
"""
RUN_STATUSES = ("running", "ok", "needs_clarification", "rejected", "error", "abandoned")
KINDS = ("llm_test", "simulation")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def _dump(value) -> str:
    return json.dumps(value, ensure_ascii=False, default=str, sort_keys=True)


class HistoryStore:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as connection:
            connection.executescript(SCHEMA)
            connection.execute("PRAGMA journal_mode=WAL")

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        connection = sqlite3.connect(self.path, timeout=30)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys=ON")
        try:
            with connection:  # one transaction: commit on success, rollback on error
                yield connection
        finally:
            connection.close()

    # --- writing ----------------------------------------------------------------------------

    def create_run(
        self,
        kind: str,
        request_text: str | None = None,
        *,
        reference_date: str | None = None,
        model_requested: str | None = None,
    ) -> str:
        if kind not in KINDS:
            raise ValueError(f"kind must be one of {KINDS}")
        run_id = uuid.uuid4().hex[:12]
        with self._connect() as db:
            db.execute(
                "INSERT INTO runs (run_id, created_at, kind, status, request_text, reference_date,"
                " model_requested) VALUES (?, ?, ?, 'running', ?, ?, ?)",
                (run_id, _now(), kind, request_text, reference_date, model_requested),
            )
        return run_id

    def add_event(
        self,
        run_id: str,
        step: str,
        *,
        status: str = "ok",
        duration_ms: float | None = None,
        payload: dict | None = None,
    ) -> int:
        with self._connect() as db:
            db.execute(
                "BEGIN IMMEDIATE"
            )  # the write lock first: two writers never read the same seq
            row = db.execute(
                "SELECT COALESCE(MAX(seq), 0) + 1 FROM events WHERE run_id = ?", (run_id,)
            ).fetchone()
            seq = int(row[0])
            db.execute(
                "INSERT INTO events (run_id, seq, at, step, status, duration_ms, payload_json)"
                " VALUES (?, ?, ?, ?, ?, ?, ?)",
                (run_id, seq, _now(), step, status, duration_ms, _dump(payload or {})),
            )
        return seq

    def add_artifact(self, run_id: str, name: str, payload) -> None:
        with self._connect() as db:
            db.execute(
                "INSERT INTO artifacts (run_id, name, payload_json) VALUES (?, ?, ?)"
                " ON CONFLICT(run_id, name) DO UPDATE SET payload_json = excluded.payload_json",
                (run_id, name, _dump(payload)),
            )

    def finish_run(
        self,
        run_id: str,
        status: str,
        *,
        summary: dict | None = None,
        duration_ms: float | None = None,
        model_served: str | None = None,
        error: str | None = None,
    ) -> None:
        if status not in RUN_STATUSES:
            raise ValueError(f"status must be one of {RUN_STATUSES}")
        with self._connect() as db:
            db.execute(
                "UPDATE runs SET status = ?, finished_at = ?, duration_ms = ?, summary_json = ?,"
                " model_served = COALESCE(?, model_served), error = ? WHERE run_id = ?",
                (status, _now(), duration_ms, _dump(summary or {}), model_served, error, run_id),
            )

    def delete_run(self, run_id: str) -> bool:
        with self._connect() as db:
            return db.execute("DELETE FROM runs WHERE run_id = ?", (run_id,)).rowcount > 0

    # --- reading ----------------------------------------------------------------------------

    @staticmethod
    def _run(row: sqlite3.Row) -> dict:
        run = dict(row)
        run["summary"] = json.loads(run.pop("summary_json") or "{}")
        return run

    def get_run(self, run_id: str, *, artifacts: bool = True) -> dict | None:
        with self._connect() as db:
            row = db.execute("SELECT * FROM runs WHERE run_id = ?", (run_id,)).fetchone()
            if row is None:
                return None
            run = self._run(row)
            run["events"] = [
                {
                    "seq": e["seq"],
                    "at": e["at"],
                    "step": e["step"],
                    "status": e["status"],
                    "duration_ms": e["duration_ms"],
                    "payload": json.loads(e["payload_json"] or "{}"),
                }
                for e in db.execute("SELECT * FROM events WHERE run_id = ? ORDER BY seq", (run_id,))
            ]
            if artifacts:
                run["artifacts"] = {
                    a["name"]: json.loads(a["payload_json"])
                    for a in db.execute("SELECT * FROM artifacts WHERE run_id = ?", (run_id,))
                }
        return run

    def get_artifact(self, run_id: str, name: str):
        with self._connect() as db:
            row = db.execute(
                "SELECT payload_json FROM artifacts WHERE run_id = ? AND name = ?", (run_id, name)
            ).fetchone()
        return None if row is None else json.loads(row[0])

    def list_runs(self, *, limit: int = 50, kind: str | None = None) -> list[dict]:
        query = "SELECT * FROM runs"
        args: list = []
        if kind is not None:
            query += " WHERE kind = ?"
            args.append(kind)
        query += " ORDER BY created_at DESC, rowid DESC LIMIT ?"
        args.append(int(limit))
        with self._connect() as db:
            return [self._run(row) for row in db.execute(query, args)]

    def stats(self) -> dict:
        with self._connect() as db:
            runs = db.execute("SELECT kind, status, COUNT(*) AS n FROM runs GROUP BY kind, status")
            by_kind: dict = {}
            for row in runs:
                by_kind.setdefault(row["kind"], {})[row["status"]] = row["n"]
            last = db.execute("SELECT * FROM runs ORDER BY created_at DESC, rowid DESC LIMIT 1")
            last_row = last.fetchone()
            totals = db.execute(
                "SELECT (SELECT COUNT(*) FROM runs), (SELECT COUNT(*) FROM events)"
            ).fetchone()
        return {
            "runs": totals[0],
            "events": totals[1],
            "by_kind": by_kind,
            "last_run": None if last_row is None else self._run(last_row),
        }

    # --- export -----------------------------------------------------------------------------

    def export_json(self, run_ids: list[str] | None = None) -> str:
        ids = run_ids or [run["run_id"] for run in self.list_runs(limit=10_000)]
        runs = [run for run in (self.get_run(run_id) for run_id in ids) if run is not None]
        return json.dumps({"exported_at": _now(), "runs": runs}, ensure_ascii=False, indent=2)

    def export_csv(self, what: str = "runs") -> str:
        """``runs`` (one row per run) or ``events`` (one row per step of every run)."""
        out = io.StringIO()
        if what == "runs":
            columns = ["run_id", "created_at", "kind", "status", "model_requested", "model_served",
                       "duration_ms", "request_text", "error"]  # fmt: skip
            query = f"SELECT {', '.join(columns)} FROM runs ORDER BY created_at"
        elif what == "events":
            columns = ["run_id", "seq", "at", "step", "status", "duration_ms", "payload_json"]
            query = f"SELECT {', '.join(columns)} FROM events ORDER BY run_id, seq"
        else:
            raise ValueError("what must be 'runs' or 'events'")
        writer = csv.writer(out)
        writer.writerow(columns)
        with self._connect() as db:
            for row in db.execute(query):
                writer.writerow(list(row))
        return out.getvalue()
