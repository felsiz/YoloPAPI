"""PAPI demonstrator package.

camera.py            frame sources (IP Webcam / webcam / video, newest-frame thread; images)
detector.py          YOLO PAPI detection + light reading per frame, detector thread
lights.py            reads the lights of a YOLO box: reading area (config READ_PAD_*) -> pattern + full-frame light circles
papi_white_lights.py OpenCV colour module (step 1 find the lights, step 2 colours): whiteLights + lightsColourArray
glide.py             white lights -> glide state / angle band / advice
display.py           all drawing and overlays
app.py               run modes: live and still images
fps.py               FPS meter (monotonic clock)
config.py            all settings
"""
