
from pathlib import Path
from ultralytics import YOLO
import torch
import time

BASE_DIR = Path(__file__).resolve().parents[1]

MODEL_PATH = BASE_DIR / "models" / "yolo11n-seg.pt"

if not torch.cuda.is_available():
    raise RuntimeError("CUDA GPU is not available")

print("ReBuild - AI Inference Test")
print("GPU:", torch.cuda.get_device_name(0))

model = YOLO(str(MODEL_PATH))

start_time = time.perf_counter()

results = model.predict(
    source="https://ultralytics.com/images/bus.jpg",
    device=0,
    imgsz=640,
    conf=0.25,
    save=True,
    project=str(BASE_DIR / "runs"),
    name="first_inference",
    exist_ok=True
)

torch.cuda.synchronize()

elapsed_time = time.perf_counter() - start_time

for result in results:
    print("\nDetected objects:")

    for box in result.boxes:
        class_id = int(box.cls.item())
        confidence = float(box.conf.item())

        print(
            f"{model.names[class_id]}: "
            f"{confidence:.2%}"
        )

    if result.masks is not None:
        print("Segmentation masks:", len(result.masks.data))

    print("Inference speed:", result.speed)

print(f"\nTotal elapsed time: {elapsed_time:.2f} seconds")
print("Inference completed successfully.")
