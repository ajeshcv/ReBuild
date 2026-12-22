
from pathlib import Path
import json

import torch
from ultralytics import YOLO


ROOT = Path(__file__).resolve().parents[2]

AI_DIR = ROOT / "ai-service"

MODEL_PATH = (
    AI_DIR / "models/trained/rebuild_material_v1.pt"
)

SOURCE = (
    ROOT / "datasets/raw/custom/real_world_test"
)

OUTPUT = AI_DIR / "runs/real_world_testing"


def main():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(MODEL_PATH)

    if not SOURCE.is_dir():
        raise FileNotFoundError(SOURCE)

    images = sorted(
        path for path in SOURCE.iterdir()
        if path.is_file()
        and path.suffix.lower() in {
            ".jpg", ".jpeg", ".png", ".webp"
        }
    )

    if not images:
        raise RuntimeError("No test images found")

    device = 0 if torch.cuda.is_available() else "cpu"

    model = YOLO(str(MODEL_PATH))

    report = []

    results = model.predict(
        source=[str(path) for path in images],
        imgsz=640,
        conf=0.25,
        iou=0.5,
        device=device,
        save=True,
        retina_masks=True,
        project=str(OUTPUT),
        name="material_v1",
        exist_ok=False,
        stream=True
    )

    for result in results:

        detections = []

        if result.boxes is not None:

            for box in result.boxes:

                class_id = int(box.cls.item())

                detections.append({
                    "class_id": class_id,
                    "material": model.names[class_id],
                    "confidence": round(
                        float(box.conf.item()), 4
                    ),
                    "bounding_box": box.xyxy[0].tolist()
                })

        report.append({
            "image": Path(result.path).name,
            "object_count": len(detections),
            "detections": detections
        })

        print(f"\nImage: {Path(result.path).name}")
        print(f"Detected objects: {len(detections)}")

        for detection in detections:

            print(
                f"  {detection['material']}: "
                f"{detection['confidence']:.2%}"
            )

    save_dir = Path(model.predictor.save_dir)

    report_path = save_dir / "predictions.json"

    report_path.write_text(
        json.dumps(report, indent=4),
        encoding="utf-8"
    )

    print("\nReal-world testing completed.")
    print("Results:", save_dir)
    print("Report:", report_path)


if __name__ == "__main__":
    main()
