# evaluate_model.py
from ultralytics import YOLO
import os
import cv2

model = YOLO("runs/detect/train/weights/best.pt")

test_img_dir = "snake_dataset/test/images"
test_lbl_dir = "snake_dataset/test/labels"

correct = 0
total = 0

for img_name in os.listdir(test_img_dir):
    if not img_name.endswith((".jpg", ".png", ".jpeg")):
        continue

    img_path = os.path.join(test_img_dir, img_name)
    lbl_path = os.path.join(test_lbl_dir, img_name.replace(".jpg", ".txt").replace(".png", ".txt"))

    total += 1

    # Has ground truth?
    has_gt = os.path.exists(lbl_path) and os.path.getsize(lbl_path) > 0

    # Run prediction
    results = model(img_path)[0]
    has_pred = len(results.boxes.cls) > 0

    # Decision logic
    if has_gt and has_pred:
        correct += 1
    elif not has_gt and not has_pred:
        correct += 1

print(f"Correct detections: {correct}/{total}")
print(f"Accuracy: {correct/total:.2f}")
