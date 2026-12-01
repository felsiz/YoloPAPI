"""Frame-rate meter. Uses time.monotonic(): the wall clock (time.time()) jumps by ~1 s in the
WSL2/Docker container, which froze the video reader and produced FPS spikes in the thousands."""
import time


class FpsMeter:
    """Exponential moving average of the frame INTERVAL; fps = 1 / average interval.
    (Averaging 1/dt instead lets a single tiny interval blow the value up.)"""

    def __init__(self, alpha=0.1):
        self.alpha = alpha
        self.fps = 0.0
        self._avg_dt = None
        self._t_prev = None

    def tick(self):
        """Call once per frame; returns the current fps."""
        now = time.monotonic()
        if self._t_prev is not None:
            dt = max(now - self._t_prev, 1e-3)
            self._avg_dt = dt if self._avg_dt is None else (1 - self.alpha) * self._avg_dt + self.alpha * dt
            self.fps = 1.0 / self._avg_dt
        self._t_prev = now
        return self.fps

    def reset(self):
        """Forget the last timestamp (e.g. after a reconnect / video rewind) so the gap is not counted."""
        self._t_prev = None
