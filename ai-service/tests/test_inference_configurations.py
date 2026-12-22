
from pathlib import Path
from collections import Counter
import json

import torch
from ultralytics import YOLO


ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = (
    ROOT / "ai-service/models/trained/rebuild_material_v1.pt"
)

SOURCE = (
    ROOT / "datasets/raw/custom/real_world_test"
)

OUTPUT = (
    ROOT / "ai-service/runs/inference_diagnostics"
)

CONFIGURATIONS = [
    {
        "name": "baseline",
        "conf": 0.25,
        "iou": 0.50,
        "imgsz": 640
    },
    {
        "name": "experiment_a",
        "conf": 0.50,
        "iou": 0.50,
        "imgsz": 640
    },
    {
        "name": "experiment_b",
        "conf": 0.50,
        "iou": 0.30,
        "imgsz": 640
    },
    {
        "name": "experiment_c",
        "conf": 0.50,
        "iou": 0.30,
        "imgsz": 960
    },
    {
        "name": "experiment_d",
        "conf": 0.70,
        "iou": 0.30,
        "imgsz": 960
    }
]


def main():

    device = 0 if torch.cuda.is_available() else "cpu"

    model = YOLO(str(MODEL_PATH))

    OUTPUT.mkdir(parents=True, exist_ok=True)

    print("Model classes:", model.names)

    images = sorted(
        p for p in SOURCE.iterdir()
        if p.is_file()
        and p.suffix.lower() in {
            ".jpg", ".jpeg", ".png", ".webp"
        }
    )

    if not images:
        raise RuntimeError("No test images found")

    report = []

    for config in CONFIGURATIONS:

        print("\n" + "=" * 60)
        print("Running:", config["name"])
        print("=" * 60)

        class_counts = Counter()
        total_objects = 0
        total_images = 0
        image_results = []

        results = model.predict(
            source=[str(p) for p in images],
            conf=config["conf"],
            iou=config["iou"],
            imgsz=config["imgsz"],
            device=device,
            batch=1,
            save=True,
            retina_masks=True,
            project=str(OUTPUT),
            name=config["name"],
            exist_ok=True,
            stream=True
        )

        for result in results:

            total_images += 1
            detections = []

            if result.boxes is not None:

                for box in result.boxes:

                    class_id = int(box.cls.item())
                    material = model.names[class_id]

                    class_counts[material] += 1
                    total_objects += 1

                    detections.append({
                        "material": material,
                        "confidence": round(
                            float(box.conf.item()), 4
                        )
                    })

            image_results.append({
                "image": Path(result.path).name,
                "detections": detections
            })

        summary = {
            "configuration": config,
            "total_images": total_images,
            "total_detections": total_objects,
            "class_distribution": dict(class_counts),
            "image_results": image_results
        }

        report.append(summary)

        print("Total detections:", total_objects)
        print("Class distribution:", dict(class_counts))

    report_path = OUTPUT / "diagnostic_report.json"

    report_path.write_text(
        json.dumps(report, indent=4),
        encoding="utf-8"
    )

    print("\nDiagnostic testing completed.")
    print("Report:", report_path)


if __name__ == "__main__":
    main()
