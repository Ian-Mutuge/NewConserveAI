import ultralytics
import matplotlib.pyplot as plt
from ultralytics import YOLO
import os
import cv2
import shutil
import pandas as pd
from pathlib import Path

model = YOLO("yolov8n-oiv7.pt")

model.train(
    data = "myyolo.yaml",
    epochs = 10,
    imgsz = 640,
    patience = 10
)

model.export(format = "torchscript")