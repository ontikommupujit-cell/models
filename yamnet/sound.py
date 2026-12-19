import os
import subprocess
import sys
PACKAGES = ["numpy", "onnxruntime", "opencv-python", "soundfile", "sounddevice"]
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--disable-pip-version-check", *PACKAGES])
import csv, queue, threading, time
import cv2
import numpy as np
import onnxruntime
import soundfile
HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.join(HERE, "models", "yamnet")
HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.join(HERE, "models", "yamnet")
RATE, STEP = 16000, 8000
SURE = 0.3
FILE = sys.argv[sys.argv.index("--file") + 1] if "--file" in sys.argv else None
TEST = "--test" in sys.argv
options = onnxruntime.SessionOptions()
options.intra_op_num_threads = max(1, (os.cpu_count() or 2) // 2)
options.add_session_config_entry("session.intra_op.allow_spinning", "0")
options = onnxruntime.SessionOptions()
options.intra_op_num_threads = max(1, (os.cpu_count() or 2) // 2)
options.add_session_config_entry("session.intra_op.allow_spinning", "0")
options.log_severity_level = 3
yamnet = onnxruntime.InferenceSession(os.path.join(MODEL, "yamnet.onnx"), options)
with open(os.path.join(MODEL, "yamnet_class_map.csv")) as file:
    LABELS = [row [2] for row in csv.reader(file)][1:] 
state = {"top": [], "verdict": "Not sure...", "picture": np.full((150, 64), -6.9), "running": True}