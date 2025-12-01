# inference_pi.py

import cv2
import torch
import time
from ultralytics import YOLO

def select_device():
    """Choose CPU for Pi (fastest available), fallback for GPU if present."""
    if torch.cuda.is_available():
        print("✔ Using GPU (CUDA)")
        return torch.device("cuda")
    try:
        if torch.backends.mps.is_available():
            print("✔ Using Apple MPS GPU (not typical on Pi)")
            return torch.device("mps")
    except:
        pass
    print("✔ Using CPU")
    return torch.device("cpu")

def load_model(weights_path, device):
    """Load YOLOv8n model and move to device."""
    print(f"Loading model: {weights_path} on {device} ...")
    model = YOLO(weights_path)
    model.to(device)
    print("✔ Model loaded.")
    return model

def main():
    WEIGHTS = "best.pt"  
    DEVICE = select_device()
    MODEL = load_model(WEIGHTS, DEVICE)

    # Open USB camera
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 320)  # 640×480, 480×360, 320×240
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 240)
    cap.set(cv2.CAP_PROP_FPS, 15)         

    if not cap.isOpened():
        print("❌ ERROR: Cannot open camera!")
        return
    print("✔ Camera initialized. Press 'q' to quit.")

    prev_time = time.time()
    fps_smooth = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            print("❌ Camera frame read failed")
            break

        # YOLO inference
        results = MODEL.predict(frame, device=DEVICE, imgsz=320, conf=0.5, verbose=False)

        # Draw bounding boxes
        annotated_frame = results[0].plot()

        # FPS calculation (smoothed)
        current_time = time.time()
        fps = 1 / (current_time - prev_time)
        fps_smooth = 0.9 * fps_smooth + 0.1 * fps if fps_smooth else fps
        prev_time = current_time

        cv2.putText(
            annotated_frame,
            f"FPS: {fps_smooth:.2f}",
            (10, 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 0),
            2
        )

        # Display frame
        cv2.imshow("YOLOv8 Snake Detector - Pi 5 Optimized", annotated_frame)

        # Quit with Q
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()

# sudo apt update
# sudo apt install python3-pip python3
# pip install -r requirements.txt

