"""PAPI light reader: image of a 4-light PAPI bar (BGR) -> whiteLights (0-4) and lightsColourArray
(1 = red, 0 = white, left to right), or None if the 4 lights are not found confidently.

Step 1  find the lights:   1a  the 4 light centres,   1b  one circle radius for all four
Step 2  read the colours:  2a  a redness value per light,   2b  red or white

    white, colours = read_papi(img)          # e.g. 2, [0, 0, 1, 1]
OpenCV + NumPy only; every image is read on its own.
"""
import itertools
import cv2
import numpy as np

MAX_SIDE = 200                      # larger images are read scaled down to this longest side (None = never)
# step 1a: light centres
BLUR_DIV, BLUR_MIN = 60, 0.5        # blur sigma = longest side / BLUR_DIV, at least BLUR_MIN px
PEAK_DIV = 12                       # a peak is the highest pixel within longest side / PEAK_DIV
N_CAND = 12                         # strongest peaks tried in sets of 4
W_SPACING, W_LINE, W_TILT = 1.0, 1.0, 0.5   # score penalties: uneven gaps, off a straight line, tilt
MIN_MARGIN, SAME_LIGHT = 0.08, 0.5  # the best set must beat every set with a different light by MIN_MARGIN
# step 1b: circle radius
EDGE_LEVEL, MAX_RADIUS = 0.10, 0.5  # glow edge = 10 % of its peak; radius <= half the light spacing
# step 2: colours
RED_THRESHOLD = 0.04                # red if redness >= this ...
MAX_SPILL = 0.3                     # ... and >= MAX_SPILL x the reddest light (else it is red glow on a white)


# ----------------------------------------------------------------------------- maps
def stand_out(img):
    """How much each pixel stands out from the background (the median colour):
    brighter than it, plus a different colour mix weighted by the pixel's brightness."""
    f = img.astype(np.float32)
    bg = np.median(f.reshape(-1, 3), axis=0)
    mix = (f + 1) / (f.sum(axis=2, keepdims=True) + 3)        # colour mix, brightness removed
    bg_mix = (bg + 1) / (bg.sum() + 3)
    brighter = np.maximum(f.mean(axis=2) - bg.mean(), 0)
    other_colour = np.sqrt(((mix - bg_mix) ** 2).sum(axis=2)) * f.max(axis=2)
    return brighter + other_colour


def redness(img):
    """(2R - G - B) / (R + G + B) x brightness, minus its mean over the image."""
    f = img.astype(np.float64)
    b, g, r = f[..., 0], f[..., 1], f[..., 2]
    x = (2 * r - g - b) / np.maximum(r + g + b, 1) * f.max(axis=2) / 255
    return x - x.mean()


def around(shape, x, y, r):
    """Slices of the square around (x, y) with half-size r, and each pixel's distance to (x, y)."""
    h, w = shape[:2]
    rows = slice(max(0, int(y - r)), min(h, int(y + r) + 2))
    cols = slice(max(0, int(x - r)), min(w, int(x + r) + 2))
    yy, xx = np.mgrid[rows, cols]
    return rows, cols, np.hypot(xx - x, yy - y)


# ----------------------------------------------------------------------------- step 1
def find_centres(v, peak_box=None):
    """1a: the 4 peaks of map v forming the best evenly spaced row, left to right, or None.
    peak_box: (x1, y1, x2, y2), centres must lie inside it."""
    h, w = v.shape
    n = max(h, w)
    blurred = cv2.GaussianBlur(v, (0, 0), max(BLUR_MIN, n / BLUR_DIV))
    floor = float(np.median(blurred))
    k = max(3, int(n / PEAK_DIV)) | 1
    is_peak = (blurred >= cv2.dilate(blurred, np.ones((k, k), np.uint8))) & (blurred > floor)
    if peak_box is not None:
        x1, y1, x2, y2 = peak_box
        cy, cx = np.arange(h)[:, None] + 0.5, np.arange(w)[None, :] + 0.5
        is_peak &= (cx >= x1) & (cx <= x2) & (cy >= y1) & (cy <= y2)
    ys, xs = np.nonzero(is_peak)
    if len(xs) < 4:
        return None
    strength = blurred[ys, xs] - floor
    top = np.argsort(strength)[::-1][:N_CAND]
    xs, ys, strength = xs[top].astype(float), ys[top].astype(float), strength[top] / strength[top].max()

    sets = np.array(list(itertools.combinations(range(len(xs)), 4)))
    sets = np.take_along_axis(sets, np.argsort(xs[sets], axis=1), axis=1)       # left to right
    X, Y = xs[sets], ys[sets]
    gaps = np.diff(X, axis=1)
    spacing = np.maximum(gaps.mean(axis=1), 1e-9)
    dx, dy = X - X.mean(axis=1, keepdims=True), Y - Y.mean(axis=1, keepdims=True)
    slope = (dx * dy).sum(axis=1) / np.maximum((dx * dx).sum(axis=1), 1e-9)
    off_line = np.sqrt(((dy - slope[:, None] * dx) ** 2).mean(axis=1)) / spacing
    score = (strength[sets].mean(axis=1) - W_SPACING * gaps.std(axis=1) / spacing
             - W_LINE * off_line - W_TILT * np.abs(slope))
    score[gaps.min(axis=1) < h / 16] = -np.inf                                   # lights too close

    best = int(np.argmax(score))
    if not np.isfinite(score[best]):
        return None
    # confident only if every set that names a different light scores at least MIN_MARGIN less
    best_spacing = np.hypot(np.diff(X[best]), np.diff(Y[best])).mean()
    dist = np.hypot(X[:, :, None] - X[best], Y[:, :, None] - Y[best])           # set light -> best light
    other = (dist.min(axis=2).max(axis=1) > SAME_LIGHT * best_spacing) & np.isfinite(score)
    if other.any() and score[best] - score[other].max() < MIN_MARGIN:
        return None
    return sorted(zip(X[best].astype(int).tolist(), Y[best].astype(int).tolist()))


def light_radius(v, pts):
    """1b: one radius for all 4 lights = the widest glow (where the ring-averaged map falls to
    EDGE_LEVEL of its peak), at most MAX_RADIUS x the closest light spacing."""
    floor = float(np.median(v))
    P = np.array(pts, float)
    nearest = [min(np.hypot(*(P[j] - P[i])) for j in range(4) if j != i) for i in range(4)]
    step = max(1.0, min(nearest) / 60)                                            # ring width
    reaches = []
    for (x, y), near in zip(pts, nearest):
        r_max = MAX_RADIUS * near
        rows, cols, d = around(v.shape, x, y, r_max)
        inside = d <= r_max
        ring = (d[inside] / step).astype(int)
        count = np.bincount(ring)
        profile = np.where(count > 0, np.bincount(ring, v[rows, cols][inside]) / np.maximum(count, 1), np.nan)
        peak = np.nanmax(profile[:max(2, len(profile) // 6)])
        faded = np.nonzero(profile < floor + EDGE_LEVEL * (peak - floor))[0]
        reaches.append(min(max(faded[0] * step if len(faded) else r_max, step), r_max))
    return min(max(reaches), MAX_RADIUS * min(nearest))


def locate_lights(img, peak_box=None):
    """Step 1: (centres, radius) or None."""
    v = stand_out(img)
    pts = find_centres(v, peak_box)
    return None if pts is None else (pts, float(light_radius(v, pts)))


# ----------------------------------------------------------------------------- step 2
def circle_mean(values, x, y, r, sub=8):
    """Mean of values inside the circle; edge pixels count by the share of them inside
    (each pixel tested at sub x sub points)."""
    rows, cols, _ = around(values.shape, x, y, r + 1)
    yy, xx = np.mgrid[rows, cols]
    weight = np.zeros(xx.shape)
    for oy in (np.arange(sub) + 0.5) / sub - 0.5:
        for ox in (np.arange(sub) + 0.5) / sub - 0.5:
            weight += (xx + ox - x) ** 2 + (yy + oy - y) ** 2 <= r * r
    return float((weight * values[rows, cols]).sum() / weight.sum())


def measure(img, peak_box=None):
    """Steps 1 and 2a: dict(pts, r, red) for the 4 lights, left to right, or None.
    Read at most MAX_SIDE px long; pts and r are given in img's own pixels."""
    h, w = img.shape[:2]
    s = 1.0 if MAX_SIDE is None else min(1.0, MAX_SIDE / max(h, w))
    if s < 1:
        img = cv2.resize(img, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA)
    sx, sy = img.shape[1] / w, img.shape[0] / h
    if peak_box is not None:
        peak_box = (peak_box[0] * sx, peak_box[1] * sy, peak_box[2] * sx, peak_box[3] * sy)
    found = locate_lights(img, peak_box)
    if found is None:
        return None
    pts, r = found
    x = redness(img)
    red = [circle_mean(x, px, py, r) for px, py in pts]
    if s < 1:                                                   # back to the original pixels
        pts = [((px + 0.5) / sx - 0.5, (py + 0.5) / sy - 0.5) for px, py in pts]
        r = r / s
    return dict(pts=pts, r=r, red=red)


def light_colours(m):
    """2b: 'R' or 'W' per light (e.g. 'WWRR') from a measure() result."""
    vals = m["red"]
    return "".join("R" if v >= RED_THRESHOLD and v >= MAX_SPILL * max(vals) else "W" for v in vals)


def colour_array(colours):
    """'WWRR' -> [0, 0, 1, 1] (lightsColourArray: 1 = red, 0 = white)."""
    return [int(c == "R") for c in colours]


def read_papi(img, peak_box=None):
    """(whiteLights, lightsColourArray), e.g. (2, [0, 0, 1, 1]), or (None, None) if not found.
    peak_box: (x1, y1, x2, y2) in img's pixels; light centres must lie inside it (None = anywhere)."""
    m = measure(img, peak_box)
    if m is None:
        return None, None
    colours = light_colours(m)
    return colours.count("W"), colour_array(colours)


if __name__ == "__main__":     # python papi_white_lights.py image.png [x1 y1 x2 y2 = where the light centres are]
    import sys
    img = cv2.imread(sys.argv[1])
    box = tuple(float(v) for v in sys.argv[2:6]) if len(sys.argv) >= 6 else None
    white, colours = read_papi(img, box)
    print("whiteLights =", white, " lightsColourArray =", colours)
