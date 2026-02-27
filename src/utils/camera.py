"""
╔══════════════════════════════════════════════════════════════╗
║  VisionAI Pro - Advanced Camera Manager                     ║
║  Threaded camera capture with auto-reconnect & buffering    ║
╚══════════════════════════════════════════════════════════════╝
"""

import cv2
import numpy as np
import threading
import time
from typing import Optional, Tuple
from loguru import logger


class CameraManager:
    """High-performance threaded camera manager with auto-reconnect."""

    def __init__(
        self,
        device_id: int = 0,
        width: int = 1280,
        height: int = 720,
        fps: int = 30,
        flip_horizontal: bool = True,
        use_threading: bool = True,
    ):
        self.device_id = device_id
        self.width = width
        self.height = height
        self.fps = fps
        self.flip_horizontal = flip_horizontal
        self.use_threading = use_threading

        self._cap: Optional[cv2.VideoCapture] = None
        self._frame: Optional[np.ndarray] = None
        self._ret: bool = False
        self._lock = threading.Lock()
        self._running = False
        self._thread: Optional[threading.Thread] = None

        # Performance metrics
        self._frame_count = 0
        self._fps_timer = time.time()
        self._current_fps = 0.0
        self._reconnect_attempts = 0
        self._max_reconnect = 5

    def start(self) -> bool:
        """Initialize camera and start capture thread."""
        logger.info(f"Initializing camera (device={self.device_id})...")

        self._cap = cv2.VideoCapture(self.device_id)
        if not self._cap.isOpened():
            logger.error(f"Failed to open camera device {self.device_id}")
            return False

        # Configure camera properties
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        self._cap.set(cv2.CAP_PROP_FPS, self.fps)
        self._cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        actual_w = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_h = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        logger.info(f"Camera opened: {actual_w}x{actual_h}")

        self._running = True

        if self.use_threading:
            self._thread = threading.Thread(target=self._capture_loop, daemon=True)
            self._thread.start()
            time.sleep(0.5)  # Allow buffer to fill

        return True

    def _capture_loop(self):
        """Background thread for continuous frame capture."""
        while self._running:
            if self._cap and self._cap.isOpened():
                ret, frame = self._cap.read()
                if ret:
                    if self.flip_horizontal:
                        frame = cv2.flip(frame, 1)
                    with self._lock:
                        self._ret = ret
                        self._frame = frame
                    self._update_fps()
                else:
                    self._handle_reconnect()
            else:
                time.sleep(0.1)

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        """Read the latest frame."""
        if self.use_threading:
            with self._lock:
                if self._frame is not None:
                    return self._ret, self._frame.copy()
                return False, None
        else:
            if self._cap and self._cap.isOpened():
                ret, frame = self._cap.read()
                if ret and self.flip_horizontal:
                    frame = cv2.flip(frame, 1)
                self._update_fps()
                return ret, frame
            return False, None

    def _update_fps(self):
        """Calculate real-time FPS."""
        self._frame_count += 1
        elapsed = time.time() - self._fps_timer
        if elapsed >= 1.0:
            self._current_fps = self._frame_count / elapsed
            self._frame_count = 0
            self._fps_timer = time.time()

    def _handle_reconnect(self):
        """Attempt to reconnect to camera on failure."""
        self._reconnect_attempts += 1
        if self._reconnect_attempts > self._max_reconnect:
            logger.error("Max reconnect attempts reached. Stopping camera.")
            self._running = False
            return

        logger.warning(
            f"Camera disconnected. Reconnecting ({self._reconnect_attempts}/{self._max_reconnect})..."
        )
        time.sleep(2)

        if self._cap:
            self._cap.release()
        self._cap = cv2.VideoCapture(self.device_id)
        if self._cap.isOpened():
            self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
            self._reconnect_attempts = 0
            logger.info("Camera reconnected successfully.")

    @property
    def current_fps(self) -> float:
        return round(self._current_fps, 1)

    @property
    def is_running(self) -> bool:
        return self._running

    @property
    def resolution(self) -> Tuple[int, int]:
        if self._cap:
            return (
                int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            )
        return (0, 0)

    def stop(self):
        """Stop camera capture and release resources."""
        logger.info("Stopping camera...")
        self._running = False
        if self._thread:
            self._thread.join(timeout=3)
        if self._cap:
            self._cap.release()
        logger.info("Camera stopped.")

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *args):
        self.stop()
