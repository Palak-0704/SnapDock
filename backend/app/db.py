"""SQLite storage. API keys are never stored."""
import sqlite3
from contextlib import closing
from datetime import datetime, timezone

COLUMNS = {"model_id", "commit_sha", "llm_model", "status", "stage", "stage_note",
           "error", "report_md", "notebook_json", "requirements_txt", "rea_raw"}


class Database:
    def __init__(self, path):
        self.path = str(path)
        self._run("""CREATE TABLE IF NOT EXISTS analyses (
            id INTEGER PRIMARY KEY AUTOINCREMENT, model_id TEXT, commit_sha TEXT,
            llm_model TEXT, status TEXT, stage TEXT, stage_note TEXT,
            error TEXT, report_md TEXT, notebook_json TEXT,
            requirements_txt TEXT, rea_raw TEXT, created_at TEXT)""")
        for col in ("stage", "stage_note"):
            try:
                self._run(f"ALTER TABLE analyses ADD COLUMN {col} TEXT")
            except sqlite3.OperationalError:
                pass
        self._run("""CREATE TABLE IF NOT EXISTS deployments (
            deployment_id TEXT PRIMARY KEY, analysis_id INTEGER, model_id TEXT,
            mode TEXT, folder TEXT, state TEXT, stage TEXT, progress INTEGER,
            local_url TEXT, public_url TEXT, colab_session TEXT, gpu TEXT,
            outcome TEXT, outcome_reason TEXT, error TEXT, warnings TEXT,
            created_at TEXT)""")

    def _run(self, sql, args=()):
        with closing(sqlite3.connect(self.path)) as conn:
            conn.row_factory = sqlite3.Row
            with conn:
                cursor = conn.execute(sql, args)
                return cursor.lastrowid, cursor.fetchall()

    def create(self, model_id: str, llm_model: str) -> int:
        return self._run(
            "INSERT INTO analyses (model_id, llm_model, status, created_at) "
            "VALUES (?, ?, 'queued', ?)",
            (model_id, llm_model, datetime.now(timezone.utc).isoformat()))[0]

    def update(self, analysis_id: int, **values) -> None:
        if not values or not set(values) <= COLUMNS:
            raise ValueError("Unknown column")
        assignments = ", ".join(f"{name} = ?" for name in values)
        self._run(f"UPDATE analyses SET {assignments} WHERE id = ?",
                  (*values.values(), analysis_id))

    def get(self, analysis_id: int) -> dict | None:
        rows = self._run("SELECT * FROM analyses WHERE id = ?", (analysis_id,))[1]
        return dict(rows[0]) if rows else None

    def list_recent(self, limit: int = 50) -> list[dict]:
        rows = self._run(
            "SELECT id, model_id, commit_sha, llm_model, status, error, created_at "
            "FROM analyses ORDER BY id DESC LIMIT ?", (limit,))[1]
        return [dict(r) for r in rows]

    def delete(self, analysis_id: int) -> None:
        self._run("DELETE FROM analyses WHERE id = ?", (analysis_id,))

    def save_deployment(self, d: dict) -> None:
        self._run(
            "INSERT OR REPLACE INTO deployments "
            "(deployment_id, analysis_id, model_id, mode, folder, state, stage, "
            "progress, local_url, public_url, colab_session, gpu, outcome, "
            "outcome_reason, error, warnings, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (d["deployment_id"], d["analysis_id"], d["model_id"], d["mode"],
             d["folder"], d["state"], d["stage"], d["progress"],
             d["local_url"], d["public_url"], d["colab_session"], d["gpu"],
             d["outcome"], d["outcome_reason"], d["error"], d["warnings"],
             d["created_at"]))

    def list_deployments(self) -> list[dict]:
        rows = self._run("SELECT * FROM deployments ORDER BY created_at DESC")[1]
        return [dict(r) for r in rows]

    def delete_deployment(self, dep_id: str) -> None:
        self._run("DELETE FROM deployments WHERE deployment_id = ?", (dep_id,))

    def fail_unfinished(self) -> None:
        """Jobs do not survive a restart."""
        self._run("UPDATE analyses SET status = 'failed', error = 'Server restarted' "
                  "WHERE status IN ('queued', 'running')")
