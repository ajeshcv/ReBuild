
import sys
import io
import json
import time
import random
import hashlib
import logging

from pathlib import Path
from collections import Counter

from PIL import Image


AI_SERVICE_ROOT = Path(__file__).resolve().parents[1]

PROJECT_ROOT = AI_SERVICE_ROOT.parent

sys.path.insert(0, str(AI_SERVICE_ROOT))


from app.core.config import get_settings

from app.core.exceptions import (
    EmptyImageError,
    ImageDecodeError,
)

from app.services.material_detector import (
    MaterialDetector,
)


DATASET = (
    PROJECT_ROOT
    / "datasets/processed"
    / "material-segmentation-filtered-evaluation"
    / "group_filtered/images/test"
)

OUTPUT = (
    AI_SERVICE_ROOT
    / "runs/material_detector_test"
)

REPORT = OUTPUT / "detector_test_report.json"

SAMPLE_COUNT = 5

SEED = 42


def sha256(path):

    digest = hashlib.sha256()

    with path.open("rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b"",
        ):

            digest.update(chunk)

    return digest.hexdigest()


def describe_result(result):

    prediction = result.prediction

    detections = []

    if prediction.boxes is not None:

        for index in range(len(prediction.boxes)):

            class_id = int(
                prediction.boxes.cls[index].item()
            )

            confidence = float(
                prediction.boxes.conf[index].item()
            )

            coordinates = (
                prediction.boxes.xyxy[index]
                .tolist()
            )

            detections.append({
                "detection_id": index + 1,
                "class_id": class_id,
                "material": prediction.names[class_id],
                "confidence": confidence,
                "bounding_box_xyxy": coordinates,
            })

    counts = Counter(
        item["material"]
        for item in detections
    )

    return {
        "request_id": str(result.request_id),

        "image": result.image.metadata(),

        "detection_count": result.detection_count,

        "material_counts": dict(counts),

        "detections": detections,

        "mask_shape": (
            list(prediction.masks.data.shape)
            if prediction.masks is not None
            else None
        ),

        "timings": {
            "image_preprocessing_ms": (
                result.image_preprocessing_ms
            ),

            "model_execution_ms": (
                result.model_execution_ms
            ),

            **result.get_model_timings(),

            "total_processing_ms": (
                result.total_processing_ms
            ),
        },
    }


def main():

    start = time.perf_counter()

    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s | %(message)s",
    )

    print("=" * 70)
    print("ReBuild - Material Detector Integration Test")
    print("=" * 70)

    if OUTPUT.exists():

        raise RuntimeError(
            f"Test output already exists: {OUTPUT}"
        )

    if not DATASET.is_dir():

        raise FileNotFoundError(DATASET)

    images = sorted(
        path
        for path in DATASET.iterdir()
        if path.suffix.lower() in {
            ".jpg", ".jpeg", ".png", ".webp"
        }
    )

    if len(images) < SAMPLE_COUNT:

        raise RuntimeError(
            "Insufficient evaluation images."
        )

    selected = random.Random(SEED).sample(
        images,
        SAMPLE_COUNT,
    )

    settings = get_settings()

    weights = settings.material_model.weights

    protected = {
        path: sha256(path)
        for path in [weights, *selected]
    }

    detector = MaterialDetector()

    # Load the model before the image tests.
    detector.model_manager.load_material_model()

    records = []

    total_detections = 0

    all_materials = Counter()

    print("\nTEST 1: FILE-BASED INFERENCE")
    print("-" * 70)

    for index, path in enumerate(selected, start=1):

        print(
            f"\nImage {index}/{SAMPLE_COUNT}: "
            f"{path.name}"
        )

        result = detector.detect_from_path(path)

        record = describe_result(result)

        records.append(record)

        total_detections += result.detection_count

        all_materials.update(
            record["material_counts"]
        )

        print(
            f"Dimensions: "
            f"{result.image.width}x"
            f"{result.image.height}"
        )

        print(
            f"Detections: {result.detection_count}"
        )

        print(
            f"Materials: "
            f"{record['material_counts']}"
        )

        print(
            f"Mask shape: "
            f"{record['mask_shape']}"
        )

        print(
            f"Total processing: "
            f"{result.total_processing_ms:.2f} ms"
        )

        if result.prediction.boxes is not None:

            assert (
                result.prediction.boxes.data
                .device.type == "cpu"
            )

        if result.prediction.masks is not None:

            assert (
                result.prediction.masks.data
                .device.type == "cpu"
            )

        del result

    print("\n[PASS] File-based inference")

    # ========================================================
    # TEST 2: BYTE-BASED INFERENCE
    # ========================================================

    print("\nTEST 2: BYTE-BASED INFERENCE")
    print("-" * 70)

    sample = selected[0]

    byte_result = detector.detect_from_bytes(
        sample.read_bytes(),
        filename=sample.name,
    )

    byte_record = describe_result(byte_result)

    first_record = records[0]

    assert (
        byte_record["image"]["sha256"]
        == first_record["image"]["sha256"]
    )

    assert (
        byte_record["detection_count"]
        == first_record["detection_count"]
    )

    assert (
        byte_record["material_counts"]
        == first_record["material_counts"]
    )

    assert (
        byte_record["request_id"]
        != first_record["request_id"]
    )

    print("[PASS] Byte-based inference")
    print("[PASS] Input method consistency")
    print("[PASS] Unique request identifiers")

    del byte_result

    # ========================================================
    # TEST 3: BLANK IMAGE
    # ========================================================

    print("\nTEST 3: BLANK IMAGE INFERENCE")
    print("-" * 70)

    buffer = io.BytesIO()

    Image.new(
        "RGB",
        (640, 640),
        "white",
    ).save(
        buffer,
        format="PNG",
    )

    blank_result = detector.detect_from_bytes(
        buffer.getvalue(),
        filename="blank.png",
    )

    blank_record = describe_result(blank_result)

    print(
        f"Blank image detections: "
        f"{blank_result.detection_count}"
    )

    if blank_result.detection_count == 0:

        print("[PASS] No-detection response observed")

    else:

        print(
            "[WARNING] Model returned detections "
            "on a blank image."
        )

    print("[PASS] Blank image inference completed")

    del blank_result

    # ========================================================
    # TEST 4: EMPTY INPUT
    # ========================================================

    print("\nTEST 4: INVALID INPUT HANDLING")
    print("-" * 70)

    try:

        detector.detect_from_bytes(b"")

    except EmptyImageError:

        print("[PASS] Empty input rejected")

    else:

        raise AssertionError(
            "Empty input was not rejected."
        )

    # ========================================================
    # TEST 5: CORRUPTED INPUT
    # ========================================================

    try:

        detector.detect_from_bytes(
            b"invalid image content"
        )

    except ImageDecodeError:

        print("[PASS] Corrupted input rejected")

    else:

        raise AssertionError(
            "Corrupted input was not rejected."
        )

    # ========================================================
    # TEST 6: MODEL REUSE
    # ========================================================

    first_model = (
        detector.model_manager.load_material_model()
    )

    second_model = (
        detector.model_manager.load_material_model()
    )

    assert first_model is second_model

    print("[PASS] Model reuse verified")

    # ========================================================
    # TEST 7: SOURCE INTEGRITY
    # ========================================================

    for path, original_hash in protected.items():

        if sha256(path) != original_hash:

            raise RuntimeError(
                f"Protected file modified: {path}"
            )

    print("[PASS] Source integrity verified")

    # ========================================================
    # GENERATE REPORT
    # ========================================================

    mean_processing_ms = sum(
        item["timings"]["total_processing_ms"]
        for item in records
    ) / len(records)

    mean_inference_ms = sum(
        item["timings"]["inference_ms"]
        for item in records
    ) / len(records)

    report = {
        "test_status": "PASSED",

        "dataset": str(DATASET),

        "sample_seed": SEED,

        "sample_images": SAMPLE_COUNT,

        "total_detections": total_detections,

        "material_counts": dict(all_materials),

        "unique_detected_materials": len(
            all_materials
        ),

        "mean_processing_ms": mean_processing_ms,

        "mean_inference_ms": mean_inference_ms,

        "model_status": (
            detector.model_manager.get_status()
        ),

        "file_inference_results": records,

        "byte_inference_result": byte_record,

        "blank_image_result": blank_record,

        "input_method_consistency": "PASSED",

        "invalid_input_handling": "PASSED",

        "model_reuse": "PASSED",

        "protected_files": len(protected),

        "source_integrity": "PASSED",

        "model_training_performed": False,

        "accuracy_evaluation_performed": False,

        "structured_prediction_processing": False,

        "execution_seconds": (
            time.perf_counter() - start
        ),
    }

    OUTPUT.mkdir(
        parents=True,
        exist_ok=False,
    )

    REPORT.write_text(
        json.dumps(report, indent=4),
        encoding="utf-8",
    )

    print("\n" + "=" * 70)
    print("MATERIAL DETECTOR TEST SUMMARY")
    print("=" * 70)

    print(f"Construction images tested: {SAMPLE_COUNT}")

    print(f"Total detections: {total_detections}")

    print(
        f"Unique detected materials: "
        f"{len(all_materials)}"
    )

    print("\nDETECTED MATERIAL DISTRIBUTION")
    print("-" * 70)

    for material, count in (
        all_materials.most_common()
    ):

        print(f"{material:<20}: {count}")

    print("\nPERFORMANCE")
    print("-" * 70)

    print(
        f"Mean inference time: "
        f"{mean_inference_ms:.2f} ms"
    )

    print(
        f"Mean total processing time: "
        f"{mean_processing_ms:.2f} ms"
    )

    print("\nVALIDATION")
    print("-" * 70)

    print("File-based inference: PASSED")
    print("Byte-based inference: PASSED")
    print("Prediction validation: PASSED")
    print("Invalid input handling: PASSED")
    print("Model reuse: PASSED")
    print("Source integrity: PASSED")
    print("Model training performed: NO")
    print("Accuracy evaluation performed: NO")

    print(f"\nReport: {REPORT}")

    print(
        f"Execution time: "
        f"{time.perf_counter() - start:.2f}s"
    )

    print("=" * 70)
    print("MATERIAL DETECTOR TEST COMPLETED")
    print("=" * 70)


if __name__ == "__main__":
    main()
