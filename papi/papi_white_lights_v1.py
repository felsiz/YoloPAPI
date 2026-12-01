"""PAPI reader: YOLO box of a 4-light PAPI bar (BGR image) -> whiteLights (0-4), or None if the
4 lights are not found confidently. OpenCV + NumPy, ~3 ms per box.
  1 find the 4 lights   2 circle per light (light + halo)   3 colour per light   4 red / white
Single images: white_lights(box), white_lights_in_frame(frame, xyxy).
Video: PapiTracker().update(frame, xyxy) once per frame -> steadier whiteLights.
"""
import itertools
from collections import Counter, deque
import cv2
import numpy as np

# step 1: find lights (blur sigma = longest box side / BLUR_DIV, at least BLUR_MIN px)
COLOUR_WEIGHT, BLUR_DIV, BLUR_MIN, PEAK_DIV, N_CAND = 255, 60, 0.5, 12, 12
W_SPACING, W_LINE, W_TILT, MIN_MARGIN, SAME_LIGHT = 1.0, 1.0, 0.5, 0.08, 0.5
# step 2: circles (edge = where the glow has faded to EDGE_LEVEL of its peak; radius <= MAX_RADIUS x spacing)
EDGE_LEVEL, MAX_RADIUS = 0.10, 0.5
# step 3: colour (overexposed core weighted down, keeping >= MIN_KEEP of the signal; pure white skipped)
CLIP_START, CLIP_FULL, MIN_KEEP, SKIP_CLIPPED = 200.0, 250.0, 0.5, 245
# step 4: split at biggest redness gap, else all-same rules
SPLIT_RATIO, RED_LEVEL, BG_MARGIN = 1.3, 0.6, 0.05
WARM_VOTES, WARM_HUE_MAX, WARM_HUE_WRAP, WARM_SAT_MIN = 3, 40, 160, 70
# video (PapiTracker)
HISTORY = 5             # shown value = most common of the last HISTORY readings ...
SWITCH_VOTES = 3        # ... and it needs this many votes to replace the shown value,
JUMP_VOTES, MAX_STEP = 4, 1   # or this many for a change of more than MAX_STEP lights
PRIOR_WEIGHT = 0.3      # step-1 bonus for lights where the previous frame had them
PRIOR_SIGMA = 0.25      # ... falls off over this share of the light spacing
REUSE_FRAMES = 8        # frames without a YOLO box on which the last YOLO box is reused, while every
PATTERN_TOL = 0.25      # light is within this share of the spacing of its place in the last YOLO frame
LOST_FRAMES = 5         # memory cleared after this many frames with neither a box nor a matching reuse,
RESET_IOU = 0.2         # or when the box jumps (overlap below this) ...
NEW_BOX_FRAMES = 2      # ... and stays there this many frames (a one-frame false box is ignored)
REUSE_STATS = 10        # avg_reused_frames: averaged over the last this-many YOLO boxes

_COMBOS = {}


def redness(bgr):
    b, g, r = np.asarray(bgr, np.float64) + 1
    return float(np.log(r / ((g + b) / 2)))


def stand_out(box):
    """Brighter than the median background (darker = 0) + colour-balance difference."""
    f = box.astype(np.float32)
    bg = np.median(f.reshape(-1, 3), axis=0)
    bal = (f + 1) / (f.sum(axis=2, keepdims=True) + 3)
    return (np.maximum(f.mean(axis=2) - bg.mean(), 0)
            + COLOUR_WEIGHT * np.sqrt(((bal - (bg + 1) / (bg.sum() + 3)) ** 2).sum(axis=2)))


def find_lights(v, prior=None):
    """Step 1: the 4 blob peaks forming the best evenly spaced row, left to right, or None.
    prior: 4 expected (x, y) positions; sets near them score up to PRIOR_WEIGHT more."""
    h, w = v.shape
    n = max(h, w)
    b = cv2.GaussianBlur(v, (0, 0), max(BLUR_MIN, n / BLUR_DIV))
    k = max(3, int(n / PEAK_DIV)) | 1
    med = float(np.median(b))
    ys, xs = np.nonzero((b >= cv2.dilate(b, np.ones((k, k), np.uint8))) & (b > med))
    if len(xs) < 4:
        return None
    s = b[ys, xs] - med
    keep = np.argsort(s)[::-1][:N_CAND]
    xs, ys, s = xs[keep].astype(float), ys[keep].astype(float), s[keep] / s.max()
    m = len(xs)
    if m not in _COMBOS:
        _COMBOS[m] = np.array(list(itertools.combinations(range(m), 4)))
    c = _COMBOS[m]
    c = np.take_along_axis(c, np.argsort(xs[c], axis=1), axis=1)
    X, Y = xs[c], ys[c]
    gaps = np.diff(X, axis=1)
    g = np.maximum(gaps.mean(axis=1), 1e-9)
    xm, ym = X.mean(axis=1, keepdims=True), Y.mean(axis=1, keepdims=True)
    slope = ((X - xm) * (Y - ym)).sum(axis=1) / np.maximum(((X - xm) ** 2).sum(axis=1), 1e-9)
    line = np.sqrt((((Y - ym) - slope[:, None] * (X - xm)) ** 2).mean(axis=1)) / g
    score = s[c].mean(axis=1) - W_SPACING * gaps.std(axis=1) / g - W_LINE * line - W_TILT * np.abs(slope)
    score[gaps.min(axis=1) < h / 16] = -np.inf
    if prior is not None:
        pr = np.asarray(prior, float)
        psp = max(float(np.hypot(*np.diff(pr, axis=0).T).mean()), 1.0)
        near = np.exp(-0.5 * (np.hypot(X - pr[:, 0], Y - pr[:, 1]) / (PRIOR_SIGMA * psp)) ** 2)
        score = score + PRIOR_WEIGHT * near.mean(axis=1)
    best = int(np.argmax(score))
    if not np.isfinite(score[best]):
        return None
    # confidence: beat every set that names a different light somewhere by MIN_MARGIN
    sp = np.hypot(np.diff(X[best]), np.diff(Y[best])).mean()
    dist = np.hypot(X[:, :, None] - X[best][None, None], Y[:, :, None] - Y[best][None, None])
    rivals = score[(dist.min(axis=2).max(axis=1) > SAME_LIGHT * sp) & np.isfinite(score)]
    if len(rivals) and score[best] - rivals.max() < MIN_MARGIN:
        return None
    return sorted((int(X[best, i]), int(Y[best, i])) for i in range(4))


def window(shape, x, y, r):
    """Slices of the square around (x, y) with half-size r, and the pixel distances to (x, y)."""
    h, w = shape[:2]
    sy, sx = slice(max(0, int(y - r)), min(h, int(y + r) + 2)), slice(max(0, int(x - r)), min(w, int(x + r) + 2))
    yy, xx = np.mgrid[sy, sx]
    return (sy, sx), np.hypot(xx - x, yy - y)


def light_radius(v, pts, floor):
    """Step 2: one common radius = the largest glow reach of the 4 lights (ring-averaged
    stand-out falls to EDGE_LEVEL of its peak), at most MAX_RADIUS x nearest-neighbour distance."""
    P = np.array(pts, float)
    near = [min(np.hypot(*(P[j] - P[i])) for j in range(4) if j != i) for i in range(4)]
    step = max(1.0, min(near) / 60)
    reach = []
    for (x, y), nb in zip(pts, near):
        rmax = MAX_RADIUS * nb
        win, d = window(v.shape, x, y, rmax)
        ins = d <= rmax
        k = (d[ins] / step).astype(int)
        cnt = np.bincount(k)
        prof = np.where(cnt > 0, np.bincount(k, weights=v[win][ins]) / np.maximum(cnt, 1), np.nan)
        peak = np.nanmax(prof[:max(2, len(prof) // 6)])
        below = np.nonzero(prof < floor + EDGE_LEVEL * (peak - floor))[0]
        reach.append(min(max(below[0] * step if len(below) else rmax, step), rmax))
    return min(max(reach), MAX_RADIUS * min(near))


def light_colour(f, v, floor, x, y, r):
    """Step 3: (redness, warm) of one light. Colour = weighted mean in the circle: pixels that are
    both near clipping (2nd-highest channel CLIP_START..CLIP_FULL) and bright in the stand-out map
    are weighted down, but every light keeps >= MIN_KEEP of its signal; pure-white pixels are
    skipped unless nothing else is left. warm = bright part (>= 70% of max) has a
    red/orange/yellow hue and is saturated."""
    win, d = window(f.shape, x, y, r)
    ins, px, vw = d <= r, f[win], v[win]
    clip = np.clip((np.sort(px, axis=2)[..., 1] - CLIP_START) / (CLIP_FULL - CLIP_START), 0.0, 1.0)
    bright = np.clip((vw - floor) / max(float(vw[ins].max()) - floor, 1e-6), 0.0, 1.0)
    sig = np.clip(vw - floor, 0.0, None) * ins
    strength = min(1.0, (1.0 - MIN_KEEP) * float(sig.sum()) / max(float((clip * bright * sig).sum()), 1e-9))
    wt = np.clip(1.0 - strength * clip * bright, 0.0, 1.0) * ins
    not_white = px.min(axis=2) < SKIP_CLIPPED
    if (wt * not_white).sum() > 1e-6:
        wt = wt * not_white
    pv = px.max(axis=2)
    hsv = cv2.cvtColor(px[ins & (pv >= 0.7 * pv[ins].max())].astype(np.uint8).reshape(-1, 1, 3),
                       cv2.COLOR_BGR2HSV).reshape(-1, 3)
    hue, sat = np.median(hsv[:, 0]), np.mean(hsv[:, 1])
    warm = bool((hue <= WARM_HUE_MAX or hue >= WARM_HUE_WRAP) and sat >= WARM_SAT_MIN)
    return redness((px * wt[..., None]).sum(axis=(0, 1)) / wt.sum()), warm


def light_colours(m):
    """Step 4 on a measure() result: split at the biggest redness gap if it is >= SPLIT_RATIO x the
    spread inside the groups (order-free); else all the same: red if mean redness > RED_LEVEL, or
    > BG_MARGIN redder than the background, or >= WARM_VOTES warm lights."""
    red = m["red"]
    s = np.sort(red)
    k = int(np.argmax(np.diff(s)))
    if s[k + 1] - s[k] >= SPLIT_RATIO * (max(s[k] - s[0], s[-1] - s[k + 1]) + 0.02):
        return ''.join('R' if v > (s[k] + s[k + 1]) / 2 else 'W' for v in red)
    mean = float(red.mean())
    is_red = mean > RED_LEVEL or mean - m["bg_red"] > BG_MARGIN or sum(m["warm"]) >= WARM_VOTES
    return ('R' if is_red else 'W') * 4


def measure(box, prior=None):
    """Steps 1-3: dict(pts, r, red, warm, bg_red) for the 4 lights (left to right), or None.
    pts: light centres in box pixels, r: their common circle radius."""
    v = stand_out(box)
    pts = find_lights(v, prior)
    if pts is None:
        return None
    floor = float(np.median(v))
    r = light_radius(v, pts, floor)
    f = box.astype(np.float32)
    red, warm = zip(*(light_colour(f, v, floor, x, y, r) for x, y in pts))
    h, w = box.shape[:2]
    yy, xx = np.mgrid[:h, :w]
    out = np.ones((h, w), bool)
    for x, y in pts:
        out &= np.hypot(xx - x, yy - y) > r
    bg = np.median((box[out] if out.sum() >= 20 else box).reshape(-1, 3), axis=0)
    return dict(pts=pts, r=r, red=np.array(red), warm=warm, bg_red=redness(bg))


def papi_colours(box):
    """'W'/'R' per light, left to right (e.g. 'WWRR'), or None."""
    m = measure(box)
    return None if m is None else light_colours(m)


def white_lights(box):
    """whiteLights for a YOLO box crop (BGR), or None."""
    c = papi_colours(box)
    return None if c is None else c.count('W')


def clamp_box(frame, xyxy):
    """YOLO box -> integer (x1, y1, x2, y2) inside the frame, or None if smaller than 8 x 4 px."""
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = (int(round(float(t))) for t in xyxy)
    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
    return (x1, y1, x2, y2) if x2 - x1 >= 8 and y2 - y1 >= 4 else None


def white_lights_in_frame(frame, xyxy):
    """whiteLights for a YOLO box (x1, y1, x2, y2 in pixels) in a full BGR frame, or None."""
    b = clamp_box(frame, xyxy)
    return None if b is None else white_lights(frame[b[1]:b[3], b[0]:b[2]])


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / max((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter, 1)


class PapiTracker:
    """Video: call update(frame, xyxy) once per frame (xyxy = None when YOLO found no PAPI).
    Returns a steadier whiteLights (0-4), or None while there is no reading. Settings: see top.
    Also kept: .raw (this frame's own reading or None), .colours (e.g. 'WWRR'), .reading (this
    frame's measure() result or None), .box (the box it was read in), .reusing (that box is the
    reused last YOLO box), .avg_reused_frames (average number of reused frames after each of the
    last REUSE_STATS YOLO boxes, or None)."""

    def __init__(self):
        self.reset()

    def reset(self):
        """Start again (e.g. a new video): clears the memory and the reuse statistics."""
        self.reuse_counts = deque(maxlen=REUSE_STATS)
        self.reused_since_box = None
        self._clear()

    @property
    def avg_reused_frames(self):
        return float(np.mean(self.reuse_counts)) if self.reuse_counts else None

    def _clear(self):
        """Track loss / new bar: forget votes, box and light pattern."""
        self.votes = deque(maxlen=HISTORY)
        self.value = self.box = self.prior = self.raw = self.colours = self.pattern = self.reading = None
        self.missing = self.jumped = self.reused = 0
        self.reuse_ok, self.reusing = True, False

    def update(self, frame, xyxy):
        box = None if xyxy is None else clamp_box(frame, xyxy)
        self.reusing, self.raw, self.reading = False, None, None
        if box is None:                                     # no PAPI box this frame
            if not self._reuse(frame):
                self.missing += 1
                if self.missing >= LOST_FRAMES:
                    self._clear()
            return self.value
        if self.box is not None and iou(self.box, box) < RESET_IOU:
            self.jumped += 1                                # a false box or a different bar
            if self.jumped < NEW_BOX_FRAMES:
                return self.value                           # ignore it for now
            self._clear()                                   # it stayed: start again with the new bar
        self.missing, self.jumped, self.reused, self.reuse_ok, self.box = 0, 0, 0, True, box
        if self.reused_since_box is not None:               # reuse period of the previous YOLO box ends
            self.reuse_counts.append(self.reused_since_box)
        self.reused_since_box = 0
        crop = frame[box[1]:box[3], box[0]:box[2]]
        m = measure(crop, None if self.prior is None else self.prior * crop.shape[1::-1])
        self.pattern = None if m is None else np.array(m["pts"], float)   # reference for reuse
        self._add(m, crop)
        return self.value

    def _reuse(self, frame):
        """Read the last YOLO box again if allowed and step 1 (without position bias) finds the
        same light pattern there. True if the reading was used."""
        if self.pattern is None or not self.reuse_ok or self.reused >= REUSE_FRAMES:
            return False
        self.reused += 1
        x1, y1, x2, y2 = self.box
        m = None if frame.shape[0] < y2 or frame.shape[1] < x2 else measure(frame[y1:y2, x1:x2])
        spacing = float(np.hypot(*np.diff(self.pattern, axis=0).T).mean())
        if m is None or np.hypot(*(np.array(m["pts"], float) - self.pattern).T).max() > PATTERN_TOL * spacing:
            self.reuse_ok = False                           # pattern changed: stop reusing
            return False
        self.missing, self.reusing = 0, True
        self.reused_since_box += 1
        self._add(m, frame[y1:y2, x1:x2])
        return True

    def _add(self, m, crop):
        """Store one reading (or None) as a vote and update the shown value."""
        self.reading = m
        if m is not None:
            self.prior = np.array(m["pts"], float) / crop.shape[1::-1]   # positions as a share of the box
            self.colours = light_colours(m)
            self.raw = self.colours.count("W")
        self.votes.append(self.raw)
        counts = Counter(v for v in self.votes if v is not None)
        if not counts:
            self.value = None                               # no reading in the last HISTORY frames
            return
        last = {v: i for i, v in enumerate(self.votes) if v is not None}
        best = max(counts, key=lambda v: (counts[v], last[v]))   # most common, ties -> most recent
        if self.value is not None and best != self.value:
            need = JUMP_VOTES if abs(best - self.value) > MAX_STEP else SWITCH_VOTES
            if counts[best] < need or counts[best] <= counts.get(self.value, 0):
                return
        self.value = best


if __name__ == "__main__":     # python papi_white_lights.py image.png [x1 y1 x2 y2]
    import sys
    img = cv2.imread(sys.argv[1])
    print("whiteLights =", white_lights_in_frame(img, sys.argv[2:6]) if len(sys.argv) >= 6 else white_lights(img))
