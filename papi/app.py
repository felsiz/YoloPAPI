"""Run modes: live (camera / stream / video, threaded) and still images (single file or folder)."""
import os
import time

import cv2
import numpy as np

from . import config
from .camera import LatestFrameReader, iter_images
from .detector import DetectorThread, PapiDetector
from .display import render
from .fps import FpsMeter

WINDOW = "PAPI demonstrator"


_sized = False


def _open_window():
    """Resizable window. The title-bar maximise button is not always offered under WSLg/XWayland,
    so full screen is toggled with the [f] key instead (see _toggle_fullscreen)."""
    global _sized
    _sized = False
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO | cv2.WINDOW_GUI_EXPANDED)


_win_size = (1280, 720)                  # windowed size = shown frame size (set on first show)


def _toggle_fullscreen():
    if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_FULLSCREEN) >= 1:
        cv2.setWindowProperty(WINDOW, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_NORMAL)
        cv2.waitKey(1)                   # let the window manager restore it, then place it fully on screen
        cv2.resizeWindow(WINDOW, *_win_size)
        cv2.moveWindow(WINDOW, 0, 0)
    else:
        cv2.setWindowProperty(WINDOW, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)


def _show(img, width):
    global _sized, _win_size
    h, w = img.shape[:2]
    if w > width:
        img = cv2.resize(img, (width, int(h * width / w)), interpolation=cv2.INTER_LINEAR)
    cv2.imshow(WINDOW, img)
    if not _sized:                       # WINDOW_NORMAL opens tiny (400x225) and off-centre
        _win_size = (img.shape[1], img.shape[0])
        cv2.resizeWindow(WINDOW, *_win_size)
        cv2.moveWindow(WINDOW, 0, 0)
        if config.START_FULLSCREEN:
            cv2.setWindowProperty(WINDOW, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
        _sized = True


def _snapshot(raw, vis):
    os.makedirs(config.SNAPSHOT_DIR, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    cv2.imwrite(os.path.join(config.SNAPSHOT_DIR, f"{stamp}_raw.jpg"), raw)
    cv2.imwrite(os.path.join(config.SNAPSHOT_DIR, f"{stamp}_annotated.jpg"), vis)
    print(f"Saved {config.SNAPSHOT_DIR}/{stamp}_*.jpg")


def run_live(detector: PapiDetector, source, show_all=False, save=None, width=config.DISPLAY_WIDTH,
             confirm_frames=config.CONFIRM_FRAMES):
    """Camera / stream / video: camera thread + detector thread + display at camera speed."""
    reader = LatestFrameReader(source)
    worker = DetectorThread(detector, reader, confirm_frames)
    _open_window()
    writer, last_shown, pending_key = None, -1, 255
    disp_meter = FpsMeter()
    try:
        while True:
            frame, fid = reader.read()
            if frame is None:
                wait = np.full((360, 640, 3), 255, np.uint8)
                cv2.putText(wait, "Waiting for camera...", (120, 180), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                cv2.putText(wait, str(source), (20, 230), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
                cv2.imshow(WINDOW, wait)
                if (cv2.waitKey(30) & 0xFF) in (ord("q"), 27):
                    break
                continue
            if fid == last_shown:                   # no new frame yet: wait, but keep any key pressed now
                k = cv2.waitKey(2) & 0xFF
                if k in (ord("q"), 27):
                    break
                if k != 255:
                    pending_key = k
                continue
            last_shown = fid

            res = worker.latest()
            if res is not None and time.monotonic() - res.time > config.MAX_BOX_AGE:
                res = None                                   # stale -> show nothing
            disp_fps = disp_meter.tick()
            info = [f"display {disp_fps:4.1f} | camera {reader.fps:4.1f} | detection {worker.fps:4.1f} fps",
                    (f"YOLO {res.infer_ms:3.0f} ms | lights {res.read_ms:3.1f} ms | box age {fid - res.frame_id} fr"
                     if res else "YOLO - | lights - | box age -"),
                    f"imgsz {detector.imgsz} | conf >= {detector.conf:.2f} | {'all boxes' if show_all else 'best box'}",
                    "[q]uit [a]ll [+/-]conf [s]napshot [f]ullscreen"]
            vis = render(frame, res, show_all, info)

            if save:
                if writer is None:
                    h, w = vis.shape[:2]
                    writer = cv2.VideoWriter(save, cv2.VideoWriter_fourcc(*"mp4v"), 20, (w, h))
                writer.write(vis)
            _show(vis, width)

            key = cv2.waitKey(1) & 0xFF
            if key == 255:                          # none now -> the one pressed while waiting for this frame
                key, pending_key = pending_key, 255
            if key in (ord("q"), 27):
                break
            elif key == ord("a"):
                show_all = not show_all
            elif key in (ord("+"), ord("=")):
                detector.conf = min(0.95, detector.conf + 0.05)
            elif key in (ord("-"), ord("_")):
                detector.conf = max(0.05, detector.conf - 0.05)
            elif key == ord("s"):
                _snapshot(frame, vis)
            elif key == ord("f"):
                _toggle_fullscreen()
    finally:
        worker.stop()
        reader.stop()
        if writer is not None:
            writer.release()
        cv2.destroyAllWindows()


def run_images(detector: PapiDetector, source, show_all=False, save_dir=None, width=config.DISPLAY_WIDTH, show=True):
    """Single image or folder: analyse each image. Any key = next, q = quit."""
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
    if show:
        _open_window()
    results = []
    for path, img in iter_images(source):
        res = detector.analyse(img)
        name = os.path.basename(path)
        r = res.reading
        print(f"{name}: " + (f"PAPI {res.boxes[0][1]:.2f}  lights {r.colours if r and r.colours else 'unreadable'}"
                             f"  white={r.white if r else None}  colours={r.colour_array if r else None}" if res.boxes else "no PAPI")
              + f"  ({res.infer_ms:.0f} + {res.read_ms:.1f} ms)")
        results.append((path, res))
        vis = render(img, res, show_all, [name, f"YOLO {res.infer_ms:.0f} ms | lights {res.read_ms:.1f} ms",
                                          "any key: next   q: quit   f: fullscreen"])
        if save_dir:
            cv2.imwrite(os.path.join(save_dir, name), vis)
        if show:
            _show(vis, width)
            key = cv2.waitKey(0) & 0xFF
            while key == ord("f"):               # toggle full screen, stay on this image
                _toggle_fullscreen()
                key = cv2.waitKey(0) & 0xFF
            if key in (ord("q"), 27):
                break
    if show:
        cv2.destroyAllWindows()
    return results
