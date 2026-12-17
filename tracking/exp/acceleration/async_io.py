"""Lightweight threaded video reader and writer for non-blocking I/O."""

from pathlib import Path
import queue
import threading
from typing import Optional, Union

import cv2
import numpy as np


class AsyncVideoReader:
    """Bounded-queue background video frame prefetcher wrapping cv2.VideoCapture."""

    def __init__(self, video_path: Union[str, Path], queue_size: int = 4) -> None:
        self._cap = cv2.VideoCapture(str(video_path))
        if not self._cap.isOpened():
            raise RuntimeError(f"Failed to open video file: {video_path}")

        self.fps: float = float(self._cap.get(cv2.CAP_PROP_FPS) or 30.0)
        self.width: int = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height: int = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.frame_count: int = int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT))

        self._queue: queue.Queue[Optional[np.ndarray]] = queue.Queue(maxsize=max(1, queue_size))
        self._stop_event = threading.Event()
        self._stopped = False
        self._thread = threading.Thread(target=self._worker, name="AsyncVideoReader", daemon=True)
        self._thread.start()

    @property
    def is_opened(self) -> bool:
        return not self._stopped and self._cap.isOpened()

    def _put_item(self, item: Optional[np.ndarray]) -> bool:
        while not self._stop_event.is_set():
            try:
                self._queue.put(item, timeout=0.05)
                return True
            except queue.Full:
                continue
        return False

    def _worker(self) -> None:
        try:
            while not self._stop_event.is_set():
                ok, frame = self._cap.read()
                if not ok or frame is None:
                    self._put_item(None)
                    return
                if not self._put_item(frame):
                    return
        finally:
            self._cap.release()

    def read(self) -> tuple[bool, Optional[np.ndarray]]:
        """Return the next prefetched frame, or (False, None) on EOF / shutdown."""
        if self._stopped:
            return False, None
        while not self._stop_event.is_set():
            try:
                item = self._queue.get(timeout=0.05)
            except queue.Empty:
                if not self._thread.is_alive():
                    return False, None
                continue
            if item is None:
                return False, None
            return True, item
        return False, None

    def stop(self) -> None:
        """Stop the reader thread cleanly without deadlocking on a full queue."""
        if self._stopped:
            return
        self._stopped = True
        self._stop_event.set()
        while True:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break
        if self._thread.is_alive():
            self._thread.join(timeout=2.0)

    def __enter__(self) -> "AsyncVideoReader":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.stop()


class AsyncVideoWriter:
    """Bounded-queue background video encoder wrapping cv2.VideoWriter."""

    def __init__(
        self,
        output_path: Union[str, Path],
        fps: float,
        frame_size: tuple[int, int],
        fourcc: str = "mp4v",
        queue_size: int = 8,
    ) -> None:
        self._writer = cv2.VideoWriter(
            str(output_path),
            cv2.VideoWriter_fourcc(*fourcc),
            fps,
            frame_size,
        )
        if not self._writer.isOpened():
            raise RuntimeError(f"Failed to open video writer for: {output_path}")

        self._queue: queue.Queue[Optional[np.ndarray]] = queue.Queue(maxsize=max(1, queue_size))
        self._stopped = False
        self._error: Optional[BaseException] = None
        self._thread = threading.Thread(target=self._worker, name="AsyncVideoWriter", daemon=True)
        self._thread.start()

    def _worker(self) -> None:
        try:
            while True:
                frame = self._queue.get()
                if frame is None:
                    return
                self._writer.write(frame)
        except BaseException as exc:  # pragma: no cover - surfaced on stop/write
            self._error = exc
        finally:
            self._writer.release()

    def write(self, frame: np.ndarray) -> None:
        """Enqueue a frame for asynchronous encoding."""
        if self._stopped:
            raise RuntimeError("Cannot write to a stopped AsyncVideoWriter.")
        if self._error is not None:
            raise RuntimeError(f"AsyncVideoWriter worker error: {self._error}") from self._error
        self._queue.put(frame)

    def stop(self) -> None:
        """Flush all pending frames and release the underlying VideoWriter."""
        if self._stopped:
            return
        self._stopped = True
        self._queue.put(None)
        if self._thread.is_alive():
            self._thread.join(timeout=5.0)
        if self._error is not None:
            raise RuntimeError(f"AsyncVideoWriter worker error: {self._error}") from self._error

    def __enter__(self) -> "AsyncVideoWriter":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.stop()
