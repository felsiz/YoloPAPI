"""Frame sources: phone camera (IP Webcam), webcam, video file -> newest frame in a background thread;
still images / image folders -> simple iterator."""
import glob
import os
import threading
import time

import cv2

from .fps import FpsMeter

IMAGE_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def parse_source(s):
    """'0' -> webcam 0, '192.168.1.23:8080' -> IP Webcam MJPEG URL, paths/URLs unchanged."""
    if s.isdigit():
        return int(s)
    if s.startswith(("http://", "https://", "rtsp://")) or os.path.exists(s):
        return s
    return f"http://{s}/video"


def is_image_source(src):
    """True for a single image file or a folder of images."""
    if not isinstance(src, str):
        return False
    return os.path.isdir(src) or src.lower().endswith(IMAGE_EXT)


def iter_images(src):
    """Yields (path, BGR image) for a single image or every image in a folder (sorted)."""
    files = [src] if os.path.isfile(src) else sorted(
        f for f in glob.glob(os.path.join(src, "*")) if f.lower().endswith(IMAGE_EXT))
    for f in files:
        img = cv2.imread(f)
        if img is not None:
            yield f, img


class LatestFrameReader:
    """Reads a camera / stream / video continuously and keeps only the newest frame, so the
    rest of the program never lags behind reality. Video files loop at their own frame rate."""

    def __init__(self, source):
        self.source = source
        self.cap = None
        self.frame = None
        self.frame_id = 0
        self._meter = FpsMeter()
        self.connected = False
        self.running = True
        self._lock = threading.Lock()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _open(self):
        cap = cv2.VideoCapture(self.source)
        try:
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except Exception:
            pass
        return cap

    def _loop(self):
        is_file = isinstance(self.source, str) and os.path.isfile(self.source)
        period = 0.0                             # video files: seconds per frame (pacing)
        while self.running:
            if self.cap is None or not self.cap.isOpened():
                self.connected = False
                self.cap = self._open()
                if not self.cap.isOpened():
                    time.sleep(1.0)              # camera not reachable yet -> retry
                    continue
                if is_file:
                    vfps = self.cap.get(cv2.CAP_PROP_FPS) or 30
                    period = 1.0 / min(max(vfps, 1), 60)
            t0 = time.monotonic()
            ok, frame = self.cap.read()
            if not ok:
                self.connected = False
                self._meter.reset()              # rewind / reconnect gap is not a frame interval
                if is_file:                      # end of video -> loop
                    self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                self.cap.release()
                self.cap = None
                time.sleep(0.5)
                continue
            self.connected = True
            with self._lock:
                self.frame = frame
                self.frame_id += 1
            self._meter.tick()
            if is_file:
                time.sleep(max(0.0, period - (time.monotonic() - t0)))

    @property
    def fps(self):
        return self._meter.fps

    def read(self):
        """(frame, frame_id) of the newest frame, or (None, id) before the first frame."""
        with self._lock:
            return self.frame, self.frame_id

    def stop(self):
        self.running = False
        self._thread.join(timeout=2)
        if self.cap is not None:
            self.cap.release()
