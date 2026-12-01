"""Light reading on a detected PAPI box, using the colour module papi_white_lights.py.
The lights are read in the reading area (the YOLO box grown, see config READ_PAD_*); light centres are only
accepted inside the YOLO box itself. All colour logic lives in papi_white_lights.py."""
from dataclasses import dataclass
from typing import List, Optional, Tuple

from . import config
from . import papi_white_lights as pwl


@dataclass
class LightReading:
    colours: Optional[str]                         # e.g. 'WWRR' (left to right), None = unreadable
    white: Optional[int]                           # whiteLights: number of white lights 0..4, None = unreadable
    colour_array: Optional[List[int]]              # lightsColourArray: 1 = red, 0 = white, e.g. [0, 0, 1, 1]
    circles: List[Tuple[float, float, float]]      # (x, y, r) per light in FULL-FRAME pixels


def read_area(frame, xyxy):
    """The area the lights are read in: the YOLO box (x1, y1, x2, y2 in pixels) grown by
    config.READ_PAD_X / READ_PAD_Y / READ_PAD_PX on each side, clipped to the frame."""
    x1, y1, x2, y2 = (float(v) for v in xyxy)
    px = config.READ_PAD_X * (x2 - x1) + config.READ_PAD_PX
    py = config.READ_PAD_Y * (y2 - y1) + config.READ_PAD_PX
    h, w = frame.shape[:2]
    return max(0.0, x1 - px), max(0.0, y1 - py), min(float(w), x2 + px), min(float(h), y2 + py)


def pixel_box(xyxy):
    """Box -> whole pixels, or None if smaller than 8 x 4 px."""
    x1, y1, x2, y2 = (int(round(v)) for v in xyxy)
    return (x1, y1, x2, y2) if x2 - x1 >= 8 and y2 - y1 >= 4 else None


def read_box(frame, xyxy):
    """Reads the PAPI of a YOLO box (x1, y1, x2, y2 in pixels) in a full BGR frame.
    colours / white / colour_array are None if the 4 lights were not found confidently."""
    area = pixel_box(read_area(frame, xyxy))
    if area is None:
        return LightReading(None, None, None, [])
    ax, ay = area[0], area[1]
    yolo = tuple(float(v) - o for v, o in zip(xyxy, (ax, ay, ax, ay)))      # in reading-area pixels
    m = pwl.measure(frame[ay:area[3], ax:area[2]], peak_box=yolo)
    if m is None:
        return LightReading(None, None, None, [])
    colours = pwl.light_colours(m)
    return LightReading(colours, colours.count("W"), pwl.colour_array(colours),
                        [(x + ax, y + ay, m["r"]) for x, y in m["pts"]])
