# test_model.py
from ultralytics import YOLO
import os

# Load trained model
model = YOLO("runs/detect/train/weights/best.pt")

# Path to folder containing test images
test_folder = "snake_dataset/test/images"

# Output folder
output_folder = "test_results"
os.makedirs(output_folder, exist_ok=True)

# Run inference on all images
results = model.predict(
    source=test_folder,
    save=True,          # saves images with boxes
    save_txt=True,      # saves YOLO txt outputs
    project=output_folder,
    name="predictions",
    imgsz=640
)

print("Inference complete. Results saved to:", output_folder)
