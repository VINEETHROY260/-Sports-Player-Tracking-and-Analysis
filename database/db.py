"""Thread-safe SQLite database layer for video tracking jobs."""

from __future__ import annotations

import json
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat()


class JobDatabase:
    """SQLite persistence store for uploaded videos, settings, status, and analytics."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        return conn

    def _init_schema(self) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS jobs (
                    job_id TEXT PRIMARY KEY,
                    original_filename TEXT NOT NULL,
                    stored_filename TEXT NOT NULL,
                    upload_path TEXT NOT NULL,
                    file_size INTEGER NOT NULL,
                    file_format TEXT NOT NULL,
                    video_info_json TEXT,
                    upload_timestamp TEXT NOT NULL,
                    selected_sport TEXT NOT NULL DEFAULT 'general',
                    status TEXT NOT NULL DEFAULT 'uploaded',
                    settings_json TEXT,
                    output_dir TEXT,
                    progress_json TEXT,
                    results_json TEXT,
                    error_message TEXT,
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_jobs_upload_ts ON jobs(upload_timestamp DESC)"
            )
            conn.commit()

    @staticmethod
    def _parse_json(raw: Optional[str], default: Any = None) -> Any:
        if not raw:
            return default
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            return default

    def _row_to_dict(self, row: sqlite3.Row) -> Dict[str, Any]:
        return {
            "job_id": row["job_id"],
            "original_filename": row["original_filename"],
            "stored_filename": row["stored_filename"],
            "upload_path": row["upload_path"],
            "file_size": row["file_size"],
            "file_format": row["file_format"],
            "video_info": self._parse_json(row["video_info_json"], {}),
            "upload_timestamp": row["upload_timestamp"],
            "selected_sport": row["selected_sport"],
            "status": row["status"],
            "settings": self._parse_json(row["settings_json"], {}),
            "output_dir": row["output_dir"],
            "progress": self._parse_json(row["progress_json"], {}),
            "results": self._parse_json(row["results_json"], {}),
            "error_message": row["error_message"],
            "updated_at": row["updated_at"],
        }

    def create_job(
        self,
        job_id: str,
        original_filename: str,
        stored_filename: str,
        upload_path: str,
        file_size: int,
        file_format: str,
        video_info: Dict[str, Any],
        output_dir: str,
        selected_sport: str = "general",
    ) -> Dict[str, Any]:
        """Insert a newly uploaded video job record."""
        now = utc_now_iso()
        initial_progress = {
            "frames_processed": 0,
            "total_frames": video_info.get("total_frames"),
            "percent": 0.0,
            "processing_fps": 0.0,
            "active_tracks": 0,
            "unique_players": 0,
            "stage": "uploaded",
        }
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO jobs (
                    job_id, original_filename, stored_filename, upload_path,
                    file_size, file_format, video_info_json, upload_timestamp,
                    selected_sport, status, settings_json, output_dir,
                    progress_json, results_json, error_message, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    job_id,
                    original_filename,
                    stored_filename,
                    upload_path,
                    int(file_size),
                    file_format,
                    json.dumps(video_info),
                    now,
                    selected_sport,
                    "uploaded",
                    json.dumps({}),
                    output_dir,
                    json.dumps(initial_progress),
                    json.dumps({}),
                    None,
                    now,
                ),
            )
            conn.commit()
        created = self.get_job(job_id)
        assert created is not None
        return created

    def get_job(self, job_id: str) -> Optional[Dict[str, Any]]:
        """Fetch a single job by ID, or None if not found."""
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM jobs WHERE job_id = ?", (job_id,)
            ).fetchone()
        return self._row_to_dict(row) if row is not None else None

    def list_jobs(self, limit: int = 50) -> List[Dict[str, Any]]:
        """List recent jobs ordered newest first."""
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM jobs ORDER BY upload_timestamp DESC LIMIT ?",
                (int(limit),),
            ).fetchall()
        return [self._row_to_dict(r) for r in rows]

    def update_job(
        self,
        job_id: str,
        *,
        selected_sport: Optional[str] = None,
        status: Optional[str] = None,
        settings: Optional[Dict[str, Any]] = None,
        progress: Optional[Dict[str, Any]] = None,
        results: Optional[Dict[str, Any]] = None,
        error_message: Optional[str] = None,
        clear_error: bool = False,
    ) -> Optional[Dict[str, Any]]:
        """Update selected columns of an existing job."""
        fields: List[str] = ["updated_at = ?"]
        params: List[Any] = [utc_now_iso()]

        if selected_sport is not None:
            fields.append("selected_sport = ?")
            params.append(selected_sport)
        if status is not None:
            fields.append("status = ?")
            params.append(status)
        if settings is not None:
            fields.append("settings_json = ?")
            params.append(json.dumps(settings))
        if progress is not None:
            fields.append("progress_json = ?")
            params.append(json.dumps(progress))
        if results is not None:
            fields.append("results_json = ?")
            params.append(json.dumps(results))
        if clear_error:
            fields.append("error_message = NULL")
        elif error_message is not None:
            fields.append("error_message = ?")
            params.append(error_message)

        params.append(job_id)
        sql = f"UPDATE jobs SET {', '.join(fields)} WHERE job_id = ?"
        with self._lock, self._connect() as conn:
            conn.execute(sql, tuple(params))
            conn.commit()
        return self.get_job(job_id)

    def delete_job(self, job_id: str) -> bool:
        """Delete a job row from SQLite."""
        with self._lock, self._connect() as conn:
            cur = conn.execute("DELETE FROM jobs WHERE job_id = ?", (job_id,))
            conn.commit()
            return cur.rowcount > 0

    def mark_stale_jobs_failed(self) -> int:
        """Recover from an unexpected shutdown by marking active jobs failed."""
        now = utc_now_iso()
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                """
                UPDATE jobs
                SET status = 'failed',
                    error_message = 'Server stopped before processing finished.',
                    updated_at = ?
                WHERE status IN ('queued', 'processing', 'cancelling')
                """,
                (now,),
            )
            conn.commit()
            return cur.rowcount

    def get_dashboard_stats(self) -> Dict[str, Any]:
        """Compute aggregate statistics across stored jobs."""
        jobs = self.list_jobs(limit=500)
        total_jobs = len(jobs)
        completed_jobs = sum(1 for j in jobs if j["status"] == "completed")
        active_jobs = sum(
            1 for j in jobs if j["status"] in ("queued", "processing", "cancelling")
        )
        total_players = sum(
            int(j.get("results", {}).get("summary", {}).get("total_unique_players", 0))
            for j in jobs
            if j["status"] == "completed"
        )
        total_frames = sum(
            int(j.get("results", {}).get("frames_processed", 0))
            for j in jobs
            if j["status"] == "completed"
        )
        return {
            "total_jobs": total_jobs,
            "completed_jobs": completed_jobs,
            "active_jobs": active_jobs,
            "total_players_tracked": total_players,
            "total_frames_processed": total_frames,
        }
