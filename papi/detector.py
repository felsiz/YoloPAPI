"""PAPI detection: YOLO finds the PAPI box, the colour module reads its lights.
`analyse()` handles one frame; `DetectorThread` runs it continuously on the newest camera frame.
Every frame is read on its own (no smoothing over frames)."""
import threading
import time
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

from ultralytics import YOLO

from . import config
from .fps import FpsMeter
from .lights import LightReading, read_box


@dataclass
class FrameResult:
    boxes: List[Tuple[Tuple[float, float, float, float], float]]   # [(xyxy, conf)], best first
    reading: Optional[LightReading]                                # lights of the best box
    white: Optional[int]                                           # whiteLights shown (None = no reading)
    frame_id: int = 0
    time: float = field(default_factory=time.monotonic)   # monotonic clock, not wall time
    infer_ms: float = 0.0
    read_ms: float = 0.0


class PapiDetector:
    def __init__(self, model_path, imgsz=config.IMGSZ, conf=config.CONF):
        self.model = YOLO(config.resolve_model(model_path), task="detect")
        self.imgsz = imgsz
        self.conf = conf

    def detect(self, frame):
        """YOLO on a BGR frame -> [(xyxy, conf)] of PAPI boxes, highest confidence first."""
        res = self.model.predict(frame, imgsz=self.imgsz, conf=self.conf, verbose=False)[0]
        out = []
        if res.boxes is not None and len(res.boxes):
            xyxy = res.boxes.xyxy.cpu().numpy()
            confs = res.boxes.conf.cpu().numpy()
            cls = res.boxes.cls.cpu().numpy() if res.boxes.cls is not None else [config.PAPI_CLASS] * len(confs)
            for i in confs.argsort()[::-1]:
                if int(cls[i]) == config.PAPI_CLASS:
                    out.append((tuple(float(v) for v in xyxy[i]), float(confs[i])))
        return out

    def analyse(self, frame, frame_id=0):
        """One frame: YOLO boxes + light reading of the best box. DetectorThread adds the confirmation gate."""
        t0 = time.perf_counter()
        boxes = self.detect(frame)
        t1 = time.perf_counter()
        reading = read_box(frame, boxes[0][0]) if boxes else None
        t2 = time.perf_counter()
        return FrameResult(boxes, reading, reading.white if reading else None, frame_id, time.monotonic(),
                           (t1 - t0) * 1000, (t2 - t1) * 1000)


class DetectorThread:
    """Runs PapiDetector.analyse() on the newest frame of a LatestFrameReader, as fast as the CPU allows,
    while the display shows every camera frame at full speed.
    Confirmation gate: boxes and lights are reported only once `confirm_frames` consecutive analysed
    frames had a YOLO box; each frame then shows its own reading."""

    def __init__(self, detector, reader, confirm_frames=config.CONFIRM_FRAMES):
        self.detector = detector
        self.reader = reader
        self.confirm_frames = max(1, int(confirm_frames))
        self.streak = 0                      # consecutive analysed frames with a PAPI box
        self._meter = FpsMeter()
        self.running = True
        self._result = None
        self._lock = threading.Lock()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def step(self, frame, fid):
        """Analyse one frame and apply the gate (the loop's body; also usable without the thread)."""
        result = self.detector.analyse(frame, fid)
        self.streak = self.streak + 1 if result.boxes else 0
        if self.streak < self.confirm_frames:
            result.boxes, result.reading, result.white = [], None, None
        return result

    def _loop(self):
        last_id = -1
        while self.running:
            frame, fid = self.reader.read()
            if frame is None or fid == last_id:
                time.sleep(0.002)
                continue
            last_id = fid
            result = self.step(frame, fid)
            with self._lock:
                self._result = result
            self._meter.tick()

    @property
    def fps(self):
        return self._meter.fps

    def latest(self):
        with self._lock:
            return self._result

    def stop(self):
        self.running = False
        self._thread.join(timeout=3)
