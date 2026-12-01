# YoloPAPI — PAPI glide-slope demonstrator (final version)

Camera → **YOLO26n** finds the PAPI (4 lights) → **OpenCV** reads red/white per light → **glide state** on screen.
AI & Machine Vision final assignment, Inholland Aeronautical Engineering, 2026.

## Run detection
Needs Python 3.12 (or the course Docker container). In the repository folder:

```bash
pip install -r requirements.txt
python main.py --source path/to/pictures                 # folder of pictures (any key = next, q = quit)
python main.py --source 192.168.1.23:8080                # live: phone with the IP Webcam app
python main.py --source 0                                # live: USB / laptop webcam
python main.py --source video.mp4 --save demo.mp4        # video file, record the view
python main.py --source path/to/pictures --no-window --save-dir out/   # no GUI, write results
```
Options: `--model`, `--imgsz`, `--conf`, `--all` (all boxes), `--confirm N`, `--width`. All defaults: `papi/config.py`.
Live keys: `q` quit · `a` all boxes · `+`/`-` confidence · `s` snapshot · `f` full screen on/off.


## Folder contents
```
YoloPAPI/
├── main.py                    entry point (command line)
├── papi/                      the detection program
│   ├── config.py              ALL settings: model path, imgsz, confidence, reading area, glide-state table
│   ├── camera.py              frame sources (IP Webcam / webcam / video: newest-frame thread; images)
│   ├── detector.py            YOLO detection + light reading per frame, detector thread
│   ├── lights.py              reading area (YOLO box grown) -> colour module -> pattern + light circles
│   ├── papi_white_lights.py   OpenCV colour module: whiteLights + lightsColourArray
│   ├── glide.py               white lights -> glide state / approach-angle band / advice
│   ├── display.py             drawing: box, light markers, zoom view, state panel
│   ├── app.py                 run modes: live (threaded) and still images
│   └── fps.py                 FPS meter
├── model/                     final trained model (YOLO26n, run y26n_v4)
│   ├── best.pt                PyTorch weights
│   ├── best_openvino_model/   same model exported to OpenVINO (fixed 640 px input)
│   └── train_args.yaml, results.csv, results.png    training settings and curves
├── dataset/
│   ├── data.yaml, holdout.yaml    dataset definitions (the pictures are not published)
│   └── test_pictures_dark/    make_dark_tests.py: generates patterns to show on a phone and film live
├── CREDITS.md, LICENSE
└── requirements.txt
```

## Glide states (number of white lights, standard 3° PAPI)
| White | State | Approach angle | Advice |
|---|---|---|---|
| 4 | TOO HIGH | > 3.5° | Descend |
| 3 | SLIGHTLY HIGH | ~3.2–3.5° | Descend slightly |
| 2 | ON GLIDE SLOPE | ~2.8–3.2° | Hold |
| 1 | SLIGHTLY LOW | ~2.5–2.8° | Climb slightly |
| 0 | TOO LOW | < 2.5° | Climb |

Physically impossible patterns (e.g. `WRWR`) are flagged "irregular pattern!" on screen.

## Known limits
On our 6 test pictures (not published) at the default confidence (0.4), 4 are read correctly; a dusk picture and a
real photo (Tallinn) are not detected.

## Training data
The model was trained on 160 real photos / simulator screenshots and 540 synthetic images, and validated on 40 real
images. These images are not part of this repository, so the training run cannot be repeated from it alone.

## Safety and licence
Student demonstrator, not for real flight use. Licensed under AGPL-3.0 (`LICENSE`); credits in `CREDITS.md`.
