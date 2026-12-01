#!/usr/bin/env python3
"""
PAPI demonstrator - common entry point
======================================
Camera -> YOLO finds the PAPI -> OpenCV reads red/white per light -> glide state on screen.

Run inside the AI container:
    cd /workspace/YoloPAPI_final
    python main.py --source 192.168.1.23:8080                   # phone (IP Webcam app)
    python main.py --source 0                                   # USB / laptop webcam
    python main.py --source my_video.mp4                           
    python main.py --source dataset/test_pictures                       # folder of images
    python main.py --source image.jpg --save-dir out/ --no-window           # batch, write results

Options: --model (.pt or OpenVINO folder), --imgsz, --conf, --all, --save (video), --width.
Keys (live): q quit, a all boxes, +/- confidence, s snapshot, f full screen.  Images: any key next, q quit, f full screen.
Defaults live in papi/config.py.
"""
import argparse

from papi import config
from papi.app import run_images, run_live
from papi.camera import is_image_source, parse_source
from papi.detector import PapiDetector


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", required=True,
                    help="ip:port of IP Webcam, full URL, webcam index, video file, image file or image folder")
    ap.add_argument("--model", default=config.MODEL_PATH, help="YOLO model: .pt file or exported OpenVINO folder")
    ap.add_argument("--imgsz", type=int, default=config.IMGSZ, help="inference size (OpenVINO export: 640 only)")
    ap.add_argument("--conf", type=float, default=config.CONF, help="minimum YOLO confidence")
    ap.add_argument("--confirm", type=int, default=config.CONFIRM_FRAMES,
                    help="live: show a PAPI only after this many consecutive frames detected it")
    ap.add_argument("--all", action="store_true", help="draw all PAPI boxes, not only the best one")
    ap.add_argument("--save", default=None, help="live/video: record the annotated view to this .mp4")
    ap.add_argument("--save-dir", default=None, help="images: write annotated images to this folder")
    ap.add_argument("--no-window", action="store_true", help="images: no window, just print / save")
    ap.add_argument("--width", type=int, default=config.DISPLAY_WIDTH, help="window width in pixels")
    args = ap.parse_args()

    print(f"Loading model {args.model} ...")
    detector = PapiDetector(args.model, args.imgsz, args.conf)
    source = parse_source(args.source)

    if is_image_source(source):
        run_images(detector, source, args.all, args.save_dir, args.width, show=not args.no_window)
    else:
        run_live(detector, source, args.all, args.save, args.width, args.confirm)


if __name__ == "__main__":
    main()
