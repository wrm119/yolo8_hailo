"""Video upload, analysis, and status management."""
from __future__ import annotations
import os
import time
import uuid
import threading
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Dict, Optional, Callable

import cv2
import numpy as np


class JobStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETE = "complete"
    FAILED = "failed"


@dataclass
class AnalysisJob:
    job_id: str
    input_path: str
    output_path: str
    status: JobStatus = JobStatus.PENDING
    progress: float = 0.0
    fps: float = 0.0
    error: Optional[str] = None
    total_frames: int = 0
    processed_frames: int = 0


class VideoManager:
    def __init__(self, upload_dir: str, result_dir: str):
        self.upload_dir = Path(upload_dir)
        self.result_dir = Path(result_dir)
        self.upload_dir.mkdir(parents=True, exist_ok=True)
        self.result_dir.mkdir(parents=True, exist_ok=True)
        self._jobs: Dict[str, AnalysisJob] = {}
        self._lock = threading.Lock()

    def save_upload(self, filename: str, data: bytes) -> str:
        safe_name = os.path.basename(filename)
        path = self.upload_dir / safe_name
        path.write_bytes(data)
        return str(path)

    def list_videos(self) -> list:
        videos = []
        for f in self.upload_dir.iterdir():
            if f.suffix.lower() in ('.mp4', '.avi', '.mkv', '.mov'):
                videos.append({
                    "filename": f.name,
                    "size_mb": round(f.stat().st_size / 1024 / 1024, 2),
                })
        return videos

    def start_analysis(self, filename: str, detect_fn: Callable,
                       draw_fn: Callable, confidence: float = 0.5) -> str:
        input_path = self.upload_dir / filename
        if not input_path.exists():
            raise FileNotFoundError(f"Video not found: {filename}")

        job_id = uuid.uuid4().hex[:8]
        output_name = f"{input_path.stem}_result{input_path.suffix}"
        output_path = self.result_dir / output_name

        job = AnalysisJob(
            job_id=job_id,
            input_path=str(input_path),
            output_path=str(output_path),
        )
        with self._lock:
            self._jobs[job_id] = job

        t = threading.Thread(
            target=self._run_analysis,
            args=(job, detect_fn, draw_fn, confidence),
            daemon=True,
        )
        t.start()
        return job_id

    def get_status(self, job_id: Optional[str] = None) -> dict:
        with self._lock:
            if job_id:
                job = self._jobs.get(job_id)
                if not job:
                    return {"error": "Job not found"}
                return self._job_to_dict(job)
            return {jid: self._job_to_dict(j) for jid, j in self._jobs.items()}

    def get_result_path(self, filename: str) -> Optional[str]:
        path = self.result_dir / filename
        return str(path) if path.exists() else None

    def list_results(self) -> list:
        results = []
        for f in self.result_dir.iterdir():
            if f.is_file():
                results.append({
                    "filename": f.name,
                    "size_mb": round(f.stat().st_size / 1024 / 1024, 2),
                })
        return results

    def _run_analysis(self, job: AnalysisJob, detect_fn, draw_fn, confidence):
        job.status = JobStatus.RUNNING
        cap = cv2.VideoCapture(job.input_path)
        if not cap.isOpened():
            job.status = JobStatus.FAILED
            job.error = "Cannot open video file"
            return

        fps = cap.get(cv2.CAP_PROP_FPS) or 25
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        job.total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(job.output_path, fourcc, fps, (w, h))

        try:
            frame_count = 0
            t0 = time.time()
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                detections = detect_fn(frame, score_thresh=confidence)
                annotated = draw_fn(frame, detections)
                writer.write(annotated)
                frame_count += 1
                job.processed_frames = frame_count
                elapsed = time.time() - t0
                job.fps = frame_count / elapsed if elapsed > 0 else 0
                job.progress = frame_count / job.total_frames if job.total_frames > 0 else 0
            job.status = JobStatus.COMPLETE
            job.progress = 1.0
        except Exception as e:
            job.status = JobStatus.FAILED
            job.error = str(e)
        finally:
            cap.release()
            writer.release()

    @staticmethod
    def _job_to_dict(job: AnalysisJob) -> dict:
        return {
            "job_id": job.job_id,
            "status": job.status.value,
            "progress": round(job.progress, 3),
            "fps": round(job.fps, 1),
            "processed_frames": job.processed_frames,
            "total_frames": job.total_frames,
            "error": job.error,
            "output_file": os.path.basename(job.output_path) if job.status == JobStatus.COMPLETE else None,
        }
