"""Background job queue manager with safe cancellation and cleanup."""

from __future__ import annotations

import logging
import queue
import shutil
import threading
from pathlib import Path
from typing import Any, Dict, Optional

from database.db import JobDatabase
from .pipeline_runner import execute_tracking_job

logger = logging.getLogger(__name__)


class JobManager:
    """Manages queued background video tracking jobs and safe cancellation."""

    def __init__(self, db: JobDatabase) -> None:
        self.db = db
        self.db.mark_stale_jobs_failed()

        self._queue: queue.Queue[Optional[str]] = queue.Queue()
        self._lock = threading.Lock()
        self._cancel_events: Dict[str, threading.Event] = {}
        self._deleted_jobs: set[str] = set()
        self._running_job_id: Optional[str] = None
        self._stop_worker = threading.Event()

        self._worker = threading.Thread(
            target=self._worker_loop, name="tracking-job-worker", daemon=True
        )
        self._worker.start()

    def submit_job(
        self, job_id: str, sport: str, settings: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Queue a job for background AI processing."""
        job = self.db.get_job(job_id)
        if job is None:
            raise KeyError(f"Job '{job_id}' not found.")

        if job["status"] in ("queued", "processing", "cancelling"):
            raise RuntimeError(f"Job '{job_id}' is already {job['status']}.")

        total_frames = job.get("video_info", {}).get("total_frames")
        frame_skip = int(settings.get("frame_skip", 1))
        max_frames = settings.get("max_frames")
        if total_frames:
            expected = (int(total_frames) + frame_skip - 1) // frame_skip
            if max_frames:
                expected = min(expected, int(max_frames))
        else:
            expected = max_frames

        with self._lock:
            self._cancel_events[job_id] = threading.Event()
            self._deleted_jobs.discard(job_id)

        updated = self.db.update_job(
            job_id,
            selected_sport=sport,
            status="queued",
            settings=settings,
            progress={
                "frames_processed": 0,
                "total_frames": expected,
                "percent": 0.0,
                "processing_fps": 0.0,
                "active_tracks": 0,
                "unique_players": 0,
                "stage": "queued",
            },
            results={},
            clear_error=True,
        )
        self._queue.put(job_id)
        assert updated is not None
        return updated

    def cancel_job(self, job_id: str) -> Optional[Dict[str, Any]]:
        """Request safe cancellation of a queued or running job."""
        job = self.db.get_job(job_id)
        if job is None:
            return None

        with self._lock:
            ev = self._cancel_events.get(job_id)
            if ev is not None:
                ev.set()

        if job["status"] == "queued":
            return self.db.update_job(
                job_id,
                status="cancelled",
                error_message="Cancelled before processing started.",
            )
        if job["status"] == "processing":
            return self.db.update_job(job_id, status="cancelling")
        return job

    def delete_job_and_files(self, job_id: str) -> bool:
        """Cancel any active work for `job_id`, remove its files, and delete DB record."""
        job = self.db.get_job(job_id)
        if job is None:
            return False

        with self._lock:
            self._deleted_jobs.add(job_id)
            ev = self._cancel_events.get(job_id)
            if ev is not None:
                ev.set()
            is_currently_running = self._running_job_id == job_id

        if is_currently_running:
            # Wait briefly for worker loop to break out cleanly before deleting files
            for _ in range(40):
                with self._lock:
                    if self._running_job_id != job_id:
                        break
                threading.Event().wait(0.1)

        upload_path = Path(job["upload_path"])
        if upload_path.exists():
            upload_dir = upload_path.parent
            shutil.rmtree(upload_dir, ignore_errors=True)

        if job.get("output_dir"):
            out_dir = Path(job["output_dir"])
            if out_dir.exists():
                shutil.rmtree(out_dir, ignore_errors=True)

        return self.db.delete_job(job_id)

    def _worker_loop(self) -> None:
        while not self._stop_worker.is_set():
            try:
                job_id = self._queue.get(timeout=0.5)
            except queue.Empty:
                continue

            if job_id is None:
                break

            try:
                self._process_one(job_id)
            except Exception as exc:
                logger.exception("Unhandled error in job worker for %s: %s", job_id, exc)
            finally:
                self._queue.task_done()

    def _process_one(self, job_id: str) -> None:
        job = self.db.get_job(job_id)
        if job is None:
            return

        with self._lock:
            if job_id in self._deleted_jobs:
                return
            cancel_ev = self._cancel_events.setdefault(job_id, threading.Event())
            if cancel_ev.is_set() or job["status"] == "cancelled":
                self.db.update_job(
                    job_id,
                    status="cancelled",
                    error_message="Job cancelled.",
                )
                return
            self._running_job_id = job_id

        try:
            self.db.update_job(
                job_id,
                status="processing",
                progress={
                    **(job.get("progress") or {}),
                    "stage": "loading_models",
                },
            )

            source_path = Path(job["upload_path"])
            output_dir = Path(job["output_dir"])
            settings = job.get("settings") or {}
            sport = job.get("selected_sport", "general")

            def _on_progress(prog: Dict[str, Any]) -> None:
                with self._lock:
                    if job_id in self._deleted_jobs:
                        return
                self.db.update_job(job_id, progress=prog)

            res = execute_tracking_job(
                source_path=source_path,
                output_dir=output_dir,
                sport=sport,
                settings=settings,
                cancel_event=cancel_ev,
                on_progress=_on_progress,
            )

            with self._lock:
                deleted = job_id in self._deleted_jobs
            if deleted:
                return

            if res.get("cancelled"):
                self.db.update_job(
                    job_id,
                    status="cancelled",
                    progress={
                        "frames_processed": res.get("frames_processed", 0),
                        "total_frames": res.get("frames_processed", 0),
                        "percent": 0.0,
                        "processing_fps": res.get("avg_processing_fps", 0.0),
                        "active_tracks": 0,
                        "unique_players": 0,
                        "stage": "cancelled",
                    },
                    error_message="Processing cancelled by user.",
                )
                return

            final_progress = {
                "frames_processed": res["frames_processed"],
                "total_frames": res["frames_processed"],
                "percent": 100.0,
                "processing_fps": res["avg_processing_fps"],
                "active_tracks": 0,
                "unique_players": res.get("summary", {}).get(
                    "total_unique_players", 0
                ),
                "stage": "completed",
            }
            self.db.update_job(
                job_id,
                status="completed",
                progress=final_progress,
                results=res,
                clear_error=True,
            )
            logger.info("Job %s completed successfully.", job_id)
        except Exception as exc:
            logger.exception("Job %s failed: %s", job_id, exc)
            with self._lock:
                deleted = job_id in self._deleted_jobs
            if not deleted:
                self.db.update_job(
                    job_id,
                    status="failed",
                    error_message=str(exc),
                )
        finally:
            with self._lock:
                if self._running_job_id == job_id:
                    self._running_job_id = None
                self._cancel_events.pop(job_id, None)

    def shutdown(self) -> None:
        """Stop worker thread gracefully."""
        self._stop_worker.set()
        with self._lock:
            for ev in self._cancel_events.values():
                ev.set()
        self._queue.put(None)
        if self._worker.is_alive():
            self._worker.join(timeout=3.0)
