import sys, platform
import numpy as np
import cv2
from ultralytics import YOLO
from vision.zones.geo import which_zones

print("Python:", sys.version)
print("Platform:", platform.platform())
print("NumPy:", np.__version__)
print("OpenCV:", cv2.__version__)

# Sanity call
print("which_zones([]) empty test:", which_zones((0,0), []))

# Don’t load a model here (slow); just prove import path works.
print("Ultralytics YOLO import OK:", YOLO is not None)
