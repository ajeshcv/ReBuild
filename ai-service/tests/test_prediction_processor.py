
import sys
import io
import json
import time
import logging

from pathlib import Path
from uuid import uuid4
from collections import Counter

import numpy as np
import torch

from PIL import Image

from ultralytics.engine.results import Results


AI_SERVICE_ROOT = Path(__file__).resolve().parents[1]

PROJECT_ROOT = AI_SERVICE_ROOT.parent

sys.path.insert(0, str(AI_SERVICE_ROOT))


from app.core.config import get_settings

from app.schemas.prediction import (
    MaterialDetectionResponse,
)

from app.services.material_detector import (
    MaterialDetector,
    RawMaterialResult,
)

from app.services.prediction_processor import (
    PredictionProcessor,
)


DATASET = (
    PROJECT_ROOT
    / "datasets/processed"
    / "material-segmentation-filtered-evaluation"
    / "group_filtered/images/test"
)

PREVIOUS_REPORT = (
    AI_SERVICE_ROOT
    / "runs/material_detector_test"
    / "detector_test_report.json"
)

OUTPUT = (
    AI_SERVICE_ROOT
    / "runs/prediction_processor_test"
)


def create_image_bytes(
    width=100,
    height=100,
):

    buffer = io.BytesIO()

    Image.new(
        "RGB",
        (width, height),
        "white",
    ).save(
        buffer,
        format="PNG",
    )

    return buffer.getvalue()


def synthetic_result(
    detector,
    masks,
    boxes,
):

    image = (
        detector.image_processor.from_bytes(
            create_image_bytes(),
            filename="synthetic.png",
        )
    )

    prediction = Results(
        orig_img=image.bgr,
        path="synthetic.png",
        names=detector.material_classes,
        boxes=torch.tensor(
            boxes,
            dtype=torch.float32,
        ).reshape(-1, 6),
        masks=(
            torch.tensor(
                masks,
                dtype=torch.uint8,
            )
            if masks is not None
            else None
        ),
    )

    return RawMaterialResult(
        request_id=uuid4(),
        image=image,
        prediction=prediction,
        model_status=(
            detector.model_manager.get_status()
        ),
        image_preprocessing_ms=0.0,
        model_execution_ms=0.0,
        total_processing_ms=0.0,
    )


def main():

    start = time.perf_counter()

    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s | %(message)s",
    )

    print("=" * 70)
    print("ReBuild - Prediction Processor Test")
    print("=" * 70)

    if OUTPUT.exists():

        raise RuntimeError(
            f"Output already exists: {OUTPUT}"
        )

    if not PREVIOUS_REPORT.is_file():

        raise FileNotFoundError(
            PREVIOUS_REPORT
        )

    settings = get_settings()

    assert settings.inference.retina_masks

    assert settings.output.include_pixel_area

    assert settings.output.include_area_percentage

    assert settings.output.include_bounding_boxes

    assert (
        settings.output.include_segmentation_polygons
    )

    detector = MaterialDetector()

    detector.model_manager.load_material_model()

    processor = PredictionProcessor()

    passed = 0

    # ========================================================
    # TEST 1: EXACT MASK AREA
    # ========================================================

    mask_a = np.zeros(
        (100, 100),
        dtype=np.uint8,
    )

    mask_a[10:50, 10:60] = 1

    raw = synthetic_result(
        detector,
        np.stack([mask_a]),
        [
            [10, 10, 60, 50, 0.90, 1],
        ],
    )

    response = processor.process(raw)

    assert len(response.detections) == 1

    assert response.detections[0].pixel_area == 2000

    assert (
        response.detections[0].area_percentage
        == 20.0
    )

    assert (
        response.summary.total_visible_pixel_area
        == 2000
    )

    print("\n[PASS] Exact mask pixel area")

    passed += 1

    # ========================================================
    # TEST 2: SAME-CLASS OVERLAP
    # ========================================================

    mask_b = np.zeros(
        (100, 100),
        dtype=np.uint8,
    )

    mask_b[30:70, 30:80] = 1

    raw = synthetic_result(
        detector,
        np.stack([mask_a, mask_b]),
        [
            [10, 10, 60, 50, 0.90, 1],
            [30, 30, 80, 70, 0.80, 1],
        ],
    )

    response = processor.process(raw)

    summary = response.summary.materials[0]

    assert summary.instance_count == 2

    assert summary.summed_pixel_area == 4000

    assert summary.visible_pixel_area == 3400

    assert summary.visible_area_percentage == 34.0

    print("[PASS] Same-class mask union")

    passed += 1

    # ========================================================
    # TEST 3: CROSS-CLASS OVERLAP
    # ========================================================

    raw = synthetic_result(
        detector,
        np.stack([mask_a, mask_b]),
        [
            [10, 10, 60, 50, 0.90, 1],
            [30, 30, 80, 70, 0.80, 2],
        ],
    )

    response = processor.process(raw)

    assert response.summary.unique_materials == 2

    assert (
        response.summary.total_visible_pixel_area
        == 3400
    )

    assert (
        response.summary.total_visible_area_percentage
        == 34.0
    )

    assert (
        response.summary.uncovered_area_percentage
        == 66.0
    )

    print("[PASS] Cross-class mask union")

    passed += 1

    # ========================================================
    # TEST 4: MASK WITH A HOLE
    # ========================================================

    hole_mask = np.zeros(
        (100, 100),
        dtype=np.uint8,
    )

    hole_mask[10:90, 10:90] = 1

    hole_mask[30:70, 30:70] = 0

    raw = synthetic_result(
        detector,
        np.stack([hole_mask]),
        [
            [10, 10, 90, 90, 0.95, 0],
        ],
    )

    response = processor.process(raw)

    assert (
        response.detections[0].pixel_area
        == 4800
    )

    assert (
        response.detections[0].area_percentage
        == 48.0
    )

    print("[PASS] Mask hole area preservation")

    passed += 1

    # ========================================================
    # TEST 5: DISCONNECTED MASK REGIONS
    # ========================================================

    disconnected = np.zeros(
        (100, 100),
        dtype=np.uint8,
    )

    disconnected[10:20, 10:20] = 1

    disconnected[70:80, 70:80] = 1

    raw = synthetic_result(
        detector,
        np.stack([disconnected]),
        [
            [10, 10, 80, 80, 0.90, 2],
        ],
    )

    response = processor.process(raw)

    assert (
        response.detections[0].pixel_area
        == 200
    )

    assert len(
        response.detections[0]
        .segmentation_polygons
    ) == 2

    print("[PASS] Disconnected mask regions")

    passed += 1

    # ========================================================
    # TEST 6: EMPTY DETECTION RESPONSE
    # ========================================================

    raw = synthetic_result(
        detector,
        None,
        [],
    )

    response = processor.process(raw)

    assert response.summary.total_detections == 0

    assert (
        response.summary.total_visible_pixel_area
        == 0
    )

    assert (
        response.summary.uncovered_area_percentage
        == 100.0
    )

    print("[PASS] Empty detection response")

    passed += 1

    # ========================================================
    # TEST 7: EMPTY MASK
    # ========================================================

    raw = synthetic_result(
        detector,
        np.zeros(
            (1, 100, 100),
            dtype=np.uint8,
        ),
        [
            [10, 10, 50, 50, 0.90, 1],
        ],
    )

    response = processor.process(raw)

    assert response.summary.total_detections == 0

    assert any(
        "empty" in warning.lower()
        for warning in response.warnings
    )

    print("[PASS] Empty mask handling")

    passed += 1

    # ========================================================
    # TEST 8: BOUNDING BOX CLIPPING
    # ========================================================

    box = processor._process_box(
        [-5, -10, 110, 120],
        100,
        100,
    )

    assert box.x_min == 0
    assert box.y_min == 0
    assert box.x_max == 100
    assert box.y_max == 100

    print("[PASS] Bounding box clipping")

    passed += 1

    # ========================================================
    # ACTUAL CONSTRUCTION IMAGE TESTS
    # ========================================================

    previous = json.loads(
        PREVIOUS_REPORT.read_text(
            encoding="utf-8"
        )
    )

    filenames = [
        item["image"]["filename"]
        for item in previous[
            "file_inference_results"
        ]
    ]

    OUTPUT.mkdir(
        parents=True,
        exist_ok=False,
    )

    response_directory = OUTPUT / "responses"

    response_directory.mkdir()

    records = []

    all_materials = Counter()

    print("\nREAL CONSTRUCTION IMAGE TESTS")
    print("-" * 70)

    for filename in filenames:

        path = DATASET / filename

        raw = detector.detect_from_path(path)

        response = processor.process(raw)

        # Verify total union area independently.
        if raw.detection_count > 0:

            masks = (
                raw.prediction.masks.data.numpy()
                > 0.5
            )

            expected_union = int(
                np.count_nonzero(
                    np.any(masks, axis=0)
                )
            )

        else:

            expected_union = 0

        assert (
            response.summary.total_visible_pixel_area
            == expected_union
        )

        # Verify individual mask areas.
        accepted_masks = []

        if raw.detection_count > 0:

            accepted_masks = [
                int(np.count_nonzero(mask))
                for mask in masks
                if np.any(mask)
            ]

        assert [
            item.pixel_area
            for item in response.detections
        ] == accepted_masks

        # JSON round-trip validation.
        serialized = response.model_dump_json(
            indent=2
        )

        restored = (
            MaterialDetectionResponse
            .model_validate_json(serialized)
        )

        assert restored == response

        response_path = (
            response_directory
            / f"{path.stem}.json"
        )

        response_path.write_text(
            serialized,
            encoding="utf-8",
        )

        for item in response.summary.materials:

            all_materials[item.material] += (
                item.instance_count
            )

        records.append({
            "image": filename,
            "raw_detections": raw.detection_count,
            "processed_detections": (
                response.summary.total_detections
            ),
            "visible_pixel_area": (
                response.summary.total_visible_pixel_area
            ),
            "visible_area_percentage": (
                response.summary
                .total_visible_area_percentage
            ),
            "prediction_processing_ms": (
                response.performance
                .prediction_processing_ms
            ),
            "total_processing_ms": (
                response.performance
                .total_processing_ms
            ),
            "response_size_bytes": (
                response_path.stat().st_size
            ),
            "mask_union_verified": True,
            "json_round_trip_verified": True,
        })

        print(f"\nImage: {filename}")

        print(
            "Detections:",
            response.summary.total_detections,
        )

        print(
            "Visible coverage: "
            f"{response.summary.total_visible_area_percentage:.2f}%"
        )

        for item in response.summary.materials:

            print(
                f"  {item.material:<18}"
                f"count={item.instance_count:<3}"
                f"coverage="
                f"{item.visible_area_percentage:.2f}%"
            )

        print(
            "Prediction processing: "
            f"{response.performance.prediction_processing_ms:.2f} ms"
        )

        print(
            "JSON response size: "
            f"{response_path.stat().st_size:,} bytes"
        )

        print("[PASS] Mask area and JSON validation")

        del raw, response, restored

        if "masks" in locals():
            del masks

    print("\n[PASS] Real image prediction processing")

    passed += 1

    # ========================================================
    # TEST 10: REAL BLANK IMAGE
    # ========================================================

    raw = detector.detect_from_bytes(
        create_image_bytes(640, 640),
        filename="blank.png",
    )

    response = processor.process(raw)

    blank_path = (
        response_directory / "blank.json"
    )

    blank_path.write_text(
        response.model_dump_json(indent=2),
        encoding="utf-8",
    )

    assert (
        response.summary.total_detections
        == len(response.detections)
    )

    print(
        "\nBlank image detections:",
        response.summary.total_detections,
    )

    print("[PASS] Real blank image processing")

    passed += 1

    # ========================================================
    # FINAL REPORT
    # ========================================================

    mean_processing = sum(
        item["prediction_processing_ms"]
        for item in records
    ) / len(records)

    report = {
        "test_status": "PASSED",
        "tests_passed": passed,
        "total_tests": 10,
        "construction_images": len(records),
        "total_processed_detections": sum(
            item["processed_detections"]
            for item in records
        ),
        "material_distribution": dict(
            all_materials
        ),
        "mean_prediction_processing_ms": (
            mean_processing
        ),
        "mean_total_processing_ms": sum(
            item["total_processing_ms"]
            for item in records
        ) / len(records),
        "mean_response_size_bytes": sum(
            item["response_size_bytes"]
            for item in records
        ) / len(records),
        "blank_image_detections": (
            response.summary.total_detections
        ),
        "mask_area_validation": "PASSED",
        "mask_union_validation": "PASSED",
        "json_serialization": "PASSED",
        "model_training_performed": False,
        "accuracy_evaluation_performed": False,
        "records": records,
        "execution_seconds": (
            time.perf_counter() - start
        ),
    }

    report_path = (
        OUTPUT / "prediction_processor_report.json"
    )

    report_path.write_text(
        json.dumps(report, indent=4),
        encoding="utf-8",
    )

    print("\n" + "=" * 70)
    print("PREDICTION PROCESSOR TEST SUMMARY")
    print("=" * 70)

    print(f"Tests passed: {passed}/10")

    print(
        "Construction images processed:",
        len(records),
    )

    print(
        "Total processed detections:",
        report["total_processed_detections"],
    )

    print(
        "Mean prediction processing: "
        f"{mean_processing:.2f} ms"
    )

    print(
        "Mean total processing: "
        f"{report['mean_total_processing_ms']:.2f} ms"
    )

    print(
        "Mean JSON response size: "
        f"{report['mean_response_size_bytes']:,.0f} bytes"
    )

    print("Mask area validation: PASSED")
    print("Mask union validation: PASSED")
    print("JSON serialization: PASSED")
    print("Model training performed: NO")
    print("Accuracy evaluation performed: NO")

    print(f"\nReport: {report_path}")

    print(f"Responses: {response_directory}")

    print(
        f"Execution time: "
        f"{time.perf_counter() - start:.2f}s"
    )

    print("=" * 70)
    print("PREDICTION PROCESSOR TEST COMPLETED")
    print("=" * 70)


if __name__ == "__main__":
    main()
