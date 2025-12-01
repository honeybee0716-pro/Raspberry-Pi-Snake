# train_yolo.py
from ultralytics import YOLO

# Load YOLOv8 Nano (best for CPU + Raspberry Pi)
model = YOLO("yolov8n.pt")

model.train(
    data="snake_dataset/data.yaml",
    epochs=100,
    imgsz=640,
    batch=16,
    patience=30,
    device="cpu",     # your PC has no GPU
    workers=2,
)

#  pip install ultralytics