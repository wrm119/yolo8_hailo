"""Camera capture and MJPEG streaming."""
from __future__ import annotations
import threading
import time
from typing import Optional

import cv2
import numpy as np


class FrameBuffer:
    """Thread-safe single-frame JPEG buffer."""

    def __init__(self, jpeg_quality: int = 70):
        self._lock = threading.Lock()
        self._jpeg: Optional[bytes] = None
        self._encode_params = [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality]

    def update(self, frame: np.ndarray):
        ok, buf = cv2.imencode('.jpg', frame, self._encode_params)
        if ok:
            with self._lock:
                self._jpeg = buf.tobytes()

    def get_jpeg(self) -> Optional[bytes]:
        with self._lock:
            return self._jpeg


class CameraCapture:
    """Background thread camera/video capture."""

    def __init__(self, camera_id=0, width: int = 640, height: int = 480):
        self.camera_id = camera_id
        self.width = width
        self.height = height
        self._is_file = isinstance(camera_id, str) and not camera_id.startswith("/dev/")
        self._lock = threading.Lock()
        self._frame: Optional[np.ndarray] = None
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._cap: Optional[cv2.VideoCapture] = None

    def start(self) -> bool:
        self._cap = cv2.VideoCapture(self.camera_id)
        if not self._cap.isOpened():
            self._cap = None
            return False
        if not self._is_file:
            self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        self._running = True
        self._thread = threading.Thread(target=self._capture_loop, daemon=True)
        self._thread.start()
        return True

    def stop(self):
        self._running = False
        if self._thread:
            self._thread.join(timeout=3)
        if self._cap:
            self._cap.release()
            self._cap = None

    def get_frame(self) -> Optional[np.ndarray]:
        with self._lock:
            return self._frame.copy() if self._frame is not None else None

    @property
    def is_running(self) -> bool:
        return self._running and self._cap is not None

    def _capture_loop(self):
        while self._running:
            if self._cap is None or not self._cap.isOpened():
                time.sleep(1)
                continue
            ret, frame = self._cap.read()
            if ret:
                with self._lock:
                    self._frame = frame
                if self._is_file:
                    fps = self._cap.get(cv2.CAP_PROP_FPS) or 25
                    time.sleep(1.0 / fps)
            else:
                if self._is_file:
                    self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                else:
                    time.sleep(0.01)
