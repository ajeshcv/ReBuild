
import sys
import io
import json
import time
import hashlib
import logging

from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np
import torch

from PIL import Image


AI_SERVICE_ROOT = Path(__file__).resolve().parents[1]

PROJECT_ROOT = AI_SERVICE_ROOT.parent

sys.path.insert(0, str(AI_SERVICE_ROOT))


from ultralytics.engine.results import Results

from app.core.config import get_settings

from app.services.material_detector import (
    MaterialDetector,
    RawMaterialResult,
)

from app.services.prediction_processor import (
    PredictionProcessor,
)

from app.services.visualization_service import (
    VisualizationService,
)


DATASET = (
    PROJECT_ROOT
    / "datasets/processed"
    / "material-segmentation-filtered-evaluation"
    / "group_filtered/images/test"
)

PREVIOUS_REPORT = (
    AI_SERVICE_ROOT
    / "runs/prediction_processor_test"
    / "prediction_processor_report.json"
)

OUTPUT = (
    AI_SERVICE_ROOT
    / "runs/visualization_service_test"
)


def sha256(path):

    digest = hashlib.sha256()

    with path.open("rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b"",
        ):

            digest.update(chunk)

    return digest.hexdigest()


def create_blank_bytes(
    width=640,
    height=640,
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


def create_synthetic_result(
    detector,
    masks,
    boxes,
):

    image = detector.image_processor.from_bytes(
        create_blank_bytes(100, 100),
        filename="synthetic.png",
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
    print("ReBuild - Visualization Service Test")
    print("=" * 70)

    if OUTPUT.exists():

        raise RuntimeError(
            f"Output already exists: {OUTPUT}"
        )

    previous = json.loads(
        PREVIOUS_REPORT.read_text(
            encoding="utf-8"
        )
    )

    selected = [
        DATASET / item["image"]
        for item in previous["records"]
    ]

    weights = (
        get_settings().material_model.weights
    )

    protected = {
        path: sha256(path)
        for path in [weights, *selected]
    }

    detector = MaterialDetector()

    detector.model_manager.load_material_model()

    processor = PredictionProcessor()

    visualizer = VisualizationService()

    passed = 0

    # ========================================================
    # TEST 1: COLOUR MAPPING
    # ========================================================

    assert len(visualizer.colors) == 10

    assert (
        visualizer._hex_to_bgr("#FF0000")
        == (0, 0, 255)
    )

    print("\n[PASS] Material colour mapping")

    passed += 1

    # ========================================================
    # SYNTHETIC MASKS
    # ========================================================

    mask_a = np.zeros(
        (100, 100),
        dtype=np.uint8,
    )

    mask_b = np.zeros(
        (100, 100),
        dtype=np.uint8,
    )

    mask_a[10:50, 10:60] = 1

    mask_b[30:70, 30:80] = 1

    raw = create_synthetic_result(
        detector,
        np.stack([mask_a, mask_b]),
        [
            [10, 10, 60, 50, 0.80, 1],
            [30, 30, 80, 70, 0.95, 2],
        ],
    )

    original = raw.image.bgr.copy()

    visualization = visualizer.render(raw)

    # ========================================================
    # TEST 2: OUTPUT DIMENSIONS
    # ========================================================

    assert (
        visualization.overlay.shape
        == original.shape
    )

    assert (
        visualization.material_mask.shape
        == original.shape
    )

    assert visualization.rendered_detections == 2

    print("[PASS] Visualization dimensions")

    passed += 1

    # ========================================================
    # TEST 3: OVERLAP COUNT
    # ========================================================

    assert (
        visualization.overlapping_pixels
        == 600
    )

    print("[PASS] Overlapping pixel calculation")

    passed += 1

    # ========================================================
    # TEST 4: CONFIDENCE PRIORITY
    # ========================================================

    overlap_color = tuple(
        visualization.material_mask[
            35, 35
        ].tolist()
    )

    assert (
        overlap_color
        == visualizer.colors["wood"]
    )

    print("[PASS] Confidence-based mask priority")

    passed += 1

    # ========================================================
    # TEST 5: MASK COVERAGE
    # ========================================================

    coloured_pixels = int(
        np.count_nonzero(
            np.any(
                visualization.material_mask != 0,
                axis=2,
            )
        )
    )

    assert coloured_pixels == 3400

    print("[PASS] Material mask coverage")

    passed += 1

    # ========================================================
    # TEST 6: ORIGINAL IMAGE INTEGRITY
    # ========================================================

    assert np.array_equal(
        raw.image.bgr,
        original,
    )

    print("[PASS] Original image preserved")

    passed += 1

    # ========================================================
    # TEST 7: EMPTY DETECTION
    # ========================================================

    empty_raw = create_synthetic_result(
        detector,
        None,
        [],
    )

    empty_visualization = visualizer.render(
        empty_raw
    )

    assert (
        empty_visualization.rendered_detections
        == 0
    )

    assert not np.any(
        empty_visualization.material_mask
    )

    assert np.array_equal(
        empty_visualization.overlay,
        empty_raw.image.bgr,
    )

    print("[PASS] Empty detection visualization")

    passed += 1

    # ========================================================
    # REAL CONSTRUCTION IMAGE TESTS
    # ========================================================

    OUTPUT.mkdir(
        parents=True,
        exist_ok=False,
    )

    images_directory = OUTPUT / "images"

    records = []

    print("\nREAL CONSTRUCTION IMAGE TESTS")
    print("-" * 70)

    for path in selected:

        raw = detector.detect_from_path(path)

        response = processor.process(raw)

        original_hash = hashlib.sha256(
            raw.image.bgr.tobytes()
        ).hexdigest()

        render_start = time.perf_counter()

        visualization = visualizer.render(raw)

        rendering_ms = (
            time.perf_counter() - render_start
        ) * 1000

        assert (
            visualization.rendered_detections
            == response.summary.total_detections
        )

        coloured_pixels = int(
            np.count_nonzero(
                np.any(
                    visualization.material_mask != 0,
                    axis=2,
                )
            )
        )

        assert (
            coloured_pixels
            == response.summary.total_visible_pixel_area
        )

        assert hashlib.sha256(
            raw.image.bgr.tobytes()
        ).hexdigest() == original_hash

        paths = visualizer.save(
            visualization,
            images_directory,
            path.name,
        )

        # Verify generated files can be decoded.
        for name, output_path in paths.items():

            decoded = cv2.imread(output_path)

            assert decoded is not None

            expected = getattr(
                visualization,
                name,
            )

            assert (
                decoded.shape == expected.shape
            )

            if name == "material_mask":

                assert np.array_equal(
                    decoded,
                    expected,
                )

        records.append({
            "image": path.name,
            "rendered_detections": (
                visualization.rendered_detections
            ),
            "visible_pixels": coloured_pixels,
            "overlapping_pixels": (
                visualization.overlapping_pixels
            ),
            "rendering_ms": rendering_ms,
            "output_files": paths,
            "mask_coverage_verified": True,
            "original_image_preserved": True,
        })

        print(f"\nImage: {path.name}")

        print(
            "Rendered detections:",
            visualization.rendered_detections,
        )

        print(
            "Overlapping pixels:",
            visualization.overlapping_pixels,
        )

        print(
            f"Rendering time: "
            f"{rendering_ms:.2f} ms"
        )

        print("[PASS] Generated images validated")

        del raw, response, visualization

    print("\n[PASS] Real image visualization")

    passed += 1

    # ========================================================
    # TEST 9: REAL BLANK IMAGE
    # ========================================================

    raw = detector.detect_from_bytes(
        create_blank_bytes(),
        filename="blank.png",
    )

    response = processor.process(raw)

    visualization = visualizer.render(raw)

    assert (
        visualization.rendered_detections
        == response.summary.total_detections
    )

    visualizer.save(
        visualization,
        images_directory,
        "blank.png",
    )

    print("[PASS] Real blank image visualization")

    passed += 1

    # ========================================================
    # TEST 10: SOURCE INTEGRITY
    # ========================================================

    for path, original_hash in protected.items():

        assert sha256(path) == original_hash, (
            f"Protected file modified: {path}"
        )

    print("[PASS] Source integrity verification")

    passed += 1

    # ========================================================
    # REPORT
    # ========================================================

    generated_images = list(
        images_directory.iterdir()
    )

    mean_rendering_ms = sum(
        item["rendering_ms"]
        for item in records
    ) / len(records)

    report = {
        "test_status": "PASSED",
        "tests_passed": passed,
        "total_tests": 10,
        "construction_images": len(records),
        "generated_visualizations": len(
            generated_images
        ),
        "total_rendered_detections": sum(
            item["rendered_detections"]
            for item in records
        ),
        "mean_rendering_ms": mean_rendering_ms,
        "blank_image_detections": (
            response.summary.total_detections
        ),
        "mask_coverage_validation": "PASSED",
        "confidence_priority_validation": "PASSED",
        "image_encoding_validation": "PASSED",
        "protected_files": len(protected),
        "source_integrity": "PASSED",
        "model_training_performed": False,
        "accuracy_evaluation_performed": False,
        "records": records,
        "execution_seconds": (
            time.perf_counter() - start
        ),
    }

    report_path = (
        OUTPUT / "visualization_report.json"
    )

    report_path.write_text(
        json.dumps(report, indent=4),
        encoding="utf-8",
    )

    print("\n" + "=" * 70)
    print("VISUALIZATION SERVICE TEST SUMMARY")
    print("=" * 70)

    print(f"Tests passed: {passed}/10")

    print(
        "Construction images:",
        len(records),
    )

    print(
        "Generated visualizations:",
        len(generated_images),
    )

    print(
        "Total rendered detections:",
        report["total_rendered_detections"],
    )

    print(
        f"Mean rendering time: "
        f"{mean_rendering_ms:.2f} ms"
    )

    print("Mask coverage validation: PASSED")
    print("Confidence priority: PASSED")
    print("Original image integrity: PASSED")
    print("Source integrity: PASSED")
    print("Model training performed: NO")
    print("Accuracy evaluation performed: NO")

    print(f"\nReport: {report_path}")

    print(f"Images: {images_directory}")

    print(
        f"Execution time: "
        f"{time.perf_counter() - start:.2f}s"
    )

    print("=" * 70)
    print("VISUALIZATION SERVICE TEST COMPLETED")
    print("=" * 70)


if __name__ == "__main__":
    main()
