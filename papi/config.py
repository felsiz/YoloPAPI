"""Central settings for the PAPI demonstrator. Change values here, not in the modules."""
import os

# ---------------------------------------------------------------- detector (YOLO)
# Final model: YOLO26n run y26n_v4 (trained on dataset/data.yaml), stored in model/ next to main.py.
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))     # the YoloPAPI_final folder
# PyTorch model by default: in controlled tests the OpenVINO export (model/best_openvino_model, use with
# --model) gave equal accuracy and equal live FPS, only ~15% less CPU, so the simpler format is used.
MODEL_PATH = os.path.join(ROOT, "model", "best.pt")
MODEL_FALLBACK = os.path.join(ROOT, "model", "best.pt") 
IMGSZ = 640
CONF = 0.4                 # minimum YOLO confidence for a PAPI box
PAPI_CLASS = 0

# ---------------------------------------------------------------- live loop
CONFIRM_FRAMES = 3         # live: show a PAPI only after this many consecutive detection frames had one
MAX_BOX_AGE = 0.6          # s: hide a detection older than this (detector stalled / PAPI lost)
DISPLAY_WIDTH = 1280       # window width; the frame is scaled down if wider
START_FULLSCREEN = True    # window opens full screen; [f] toggles windowed (top-left corner)
SNAPSHOT_DIR = "snapshots"

# ---------------------------------------------------------------- light reading
# Reading area = the YOLO box grown on each side by READ_PAD_X x box width (left/right) and READ_PAD_Y x box
# height (top/bottom), plus READ_PAD_PX pixels; the zoom view shows the same area. Light centres must still
# lie inside the YOLO box itself. The colour-reading settings are the constants at the top of
# papi/papi_white_lights.py.
READ_PAD_X = 0.25
READ_PAD_Y = 0.6
READ_PAD_PX = 4

# ---------------------------------------------------------------- glide states
# Standard 3.00 deg PAPI: the four units are set at 2.50 / 2.83 / 3.17 / 3.50 deg, so each state
# corresponds to a band of approach angles. Index = number of WHITE lights (0..4).
GLIDE_STATES = {
    4: {"name": "TOO HIGH",       "angle": "> 3.5 deg",        "advice": "Descend",            "level": "bad"},
    3: {"name": "SLIGHTLY HIGH",  "angle": "~3.2 - 3.5 deg",   "advice": "Descend slightly",   "level": "warn"},
    2: {"name": "ON GLIDE SLOPE", "angle": "~2.8 - 3.2 deg",   "advice": "Hold",               "level": "ok"},
    1: {"name": "SLIGHTLY LOW",   "angle": "~2.5 - 2.8 deg",   "advice": "Climb slightly",     "level": "warn"},
    0: {"name": "TOO LOW",        "angle": "< 2.5 deg",        "advice": "Climb",              "level": "bad"},
}
LEVEL_COLOURS = {"ok": (0, 220, 0), "warn": (0, 210, 255), "bad": (0, 0, 255), "none": (200, 200, 200)}  # BGR


def resolve_model(path):
    """Use the given model if it exists, else the .pt fallback (e.g. OpenVINO not installed / exported)."""
    if os.path.exists(path):
        if path.endswith("_openvino_model"):
            try:
                import openvino  # noqa: F401
            except ImportError:
                print(f"[config] openvino not installed -> using {MODEL_FALLBACK}")
                return MODEL_FALLBACK
        return path
    if path == MODEL_PATH and os.path.exists(MODEL_FALLBACK):
        print(f"[config] {path} not found -> using {MODEL_FALLBACK}")
        return MODEL_FALLBACK
    return path
