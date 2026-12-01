"""All drawing: detection box, light markers, zoomed PAPI view, glide-state panel, info panel."""
import cv2

from . import config
from .glide import glide_state
from .lights import read_area

FONT = cv2.FONT_HERSHEY_SIMPLEX
LIGHT_BGR = {"R": (40, 40, 255), "W": (255, 255, 255)}


def is_regular(pattern):
    """A real PAPI shows whites on one side and reds on the other (e.g. WWRR or RRWW).
    Mixed orders like WRWR or WWRW are physically impossible -> probably a misreading."""
    return pattern in {"W" * (4 - k) + "R" * k for k in range(5)} | {"R" * k + "W" * (4 - k) for k in range(5)}


def _dark_panel(img, x0, y0, x1, y1, alpha=0.4):
    h, w = img.shape[:2]
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
    roi = img[y0:y1, x0:x1]
    roi[:] = (roi * alpha).astype(roi.dtype)


def draw_box(img, xyxy, conf, best=True):
    x0, y0, x1, y1 = map(int, xyxy)
    colour = (0, 255, 0) if best else (0, 200, 255)
    cv2.rectangle(img, (x0, y0), (x1, y1), colour, 2 if best else 1)
    label = f"PAPI {conf:.2f}"
    (tw, th), _ = cv2.getTextSize(label, FONT, 0.6, 2)
    ty = max(y0 - 6, th + 4)
    cv2.rectangle(img, (x0, ty - th - 4), (x0 + tw + 6, ty + 3), colour, -1)
    cv2.putText(img, label, (x0 + 3, ty), FONT, 0.6, (0, 0, 0), 2)


def draw_lights(img, reading, scale=1.0, offset=(0, 0)):
    """Circle per detected light, outlined in its classified colour (red / white)."""
    if reading is None or not reading.circles:
        return
    letters = reading.colours or "????"
    for (x, y, r), c in zip(reading.circles, letters):
        cx, cy = int((x - offset[0]) * scale), int((y - offset[1]) * scale)
        rr = max(int(r * scale), 3)
        cv2.circle(img, (cx, cy), rr + 2, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.circle(img, (cx, cy), rr + 2, LIGHT_BGR.get(c, (0, 255, 255)), 1, cv2.LINE_AA)


def draw_zoom(img, raw, xyxy, reading, size=300):
    """Enlarged view of the PAPI (top-right) with the light markers."""
    h, w = raw.shape[:2]
    cx0, cy0, cx1, cy1 = (int(round(v)) for v in read_area(raw, xyxy))   # = the area the lights are read in
    crop = raw[cy0:cy1, cx0:cx1]
    if crop.size == 0:
        return
    s = size / max(crop.shape[1], 1)
    zh = max(1, min(int(crop.shape[0] * s), h // 2))
    if size + 20 > w or zh + 20 > h:
        return
    zoom = cv2.resize(crop, (size, zh), interpolation=cv2.INTER_NEAREST if s > 4 else cv2.INTER_LINEAR)
    draw_lights(zoom, reading, scale=s, offset=(cx0, cy0))
    img[10:10 + zh, w - size - 10:w - 10] = zoom
    cv2.rectangle(img, (w - size - 11, 9), (w - 9, 10 + zh), (0, 255, 0), 1)


def draw_glide_panel(img, white, reading):
    """Large state panel bottom-left: state, angle band, advice, raw light pattern."""
    h, w = img.shape[:2]
    st = glide_state(white)
    if st is None:
        lines = [("NO READING", config.LEVEL_COLOURS["none"], 1.0, 2)]
    else:
        col = config.LEVEL_COLOURS[st["level"]]
        lines = [(st["name"], col, 1.1, 3),
                 (f"approach angle {st['angle']}", (235, 235, 235), 0.6, 1),
                 (f"advice: {st['advice']}", (235, 235, 235), 0.6, 1)]
    pattern = (reading.colours if reading and reading.colours else None)
    irregular = pattern is not None and not is_regular(pattern)
    array = reading.colour_array if reading and reading.colour_array else None
    lines.append((f"lights: {' '.join(pattern) if pattern else '-'}   (white = {pattern.count('W') if pattern else '-'}"
                  f", array {array if array else '-'})"
                  + ("   irregular pattern!" if irregular else ""),
                  (0, 200, 255) if irregular else (200, 200, 200), 0.55, 1))
    widths = [cv2.getTextSize(t, FONT, s, th)[0][0] for t, _, s, th in lines]
    ph = sum(int(34 * s) + 8 for _, _, s, _ in lines) + 12
    pw = max(widths) + 30
    y0 = h - ph - 10
    _dark_panel(img, 10, y0, 10 + pw, h - 10, 0.35)
    y = y0 + 8
    for t, col, s, th in lines:
        y += int(34 * s)
        cv2.putText(img, t, (22, y), FONT, s, col, th, cv2.LINE_AA)
        y += 8


def draw_info(img, lines):
    """Small technical panel top-left (FPS, timings, keys)."""
    widths = [cv2.getTextSize(t, FONT, 0.5, 1)[0][0] for t in lines]
    _dark_panel(img, 0, 0, max(widths) + 24, 20 * len(lines) + 14)
    y = 22
    for t in lines:
        cv2.putText(img, t, (12, y), FONT, 0.5, (235, 235, 235), 1, cv2.LINE_AA)
        y += 20


def render(frame, result, show_all=False, info_lines=None):
    """Complete overlay for one frame. `result` is a detector.FrameResult or None."""
    vis = frame.copy()
    boxes = result.boxes if result else []
    if boxes:
        for k, (b, c) in enumerate(boxes if show_all else boxes[:1]):
            draw_box(vis, b, c, best=(k == 0))
        draw_lights(vis, result.reading)
        draw_zoom(vis, frame, boxes[0][0], result.reading)
    draw_glide_panel(vis, result.white if result else None, result.reading if result else None)
    if info_lines:
        draw_info(vis, info_lines)
    return vis
