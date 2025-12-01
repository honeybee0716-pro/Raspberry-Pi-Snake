# train_yolo.py
from ultralytics import YOLO
import torch

def main():
    print("CUDA available:", torch.cuda.is_available())
    print("Number of CUDA devices:", torch.cuda.device_count())

    if torch.cuda.is_available():
        print("GPU Name:", torch.cuda.get_device_name(0))

    model = YOLO("yolov8n.pt")

    model.train(
        data="snake_dataset/data.yaml",
        epochs=100,
        imgsz=640,
        batch=16,
        patience=30,
        device=0,   # GPU
        workers=4,  # recommended
    )


if __name__ == "__main__":
    main()


#  pip install ultralytics
#  cuda toolkit
#  pip install torch torchvision torchaudio --extra-index-url https://download.pytorch.org/whl/cu130
 