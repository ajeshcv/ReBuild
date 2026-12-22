
import hashlib
import io
import json
import logging
import sys
import time

from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from PIL import Image


# ============================================================
# PROJECT PATHS
# ============================================================

AI_SERVICE = Path(__file__).resolve().parents[1]

ROOT = AI_SERVICE.parent

sys.path.insert(0, str(AI_SERVICE))


from app.core.config import get_settings

from app.core.exceptions import ReBuildAIError

from app.schemas.prediction import (
    MaterialDetectionResponse,
)

from app.services.inference_pipeline import (
    InferencePipeline,
    InferencePipelineError,
)

from app.services.visualization_service import (
    VisualizationService,
)


TEST_IMAGES = (
    ROOT
    / "datasets"
    / "processed"
    / "material-segmentation"
    / "images"
    / "test"
)

OUTPUT = (
    AI_SERVICE
    / "runs"
    / "inference_pipeline_test"
)

IMAGE_NAMES = [
    "codd_test_plastic-1265.jpg",
    "codd_test_2870.jpg",
    "codd_test_15.jpg",
    "codd_test_w-411.jpg",
    "codd_test_357.jpg",
]


# ============================================================
# HELPERS
# ============================================================

def sha256(path):

    digest = hashlib.sha256()

    with Path(path).open("rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b"",
        ):

            digest.update(chunk)

    return digest.hexdigest()


def create_blank_image():

    buffer = io.BytesIO()

    Image.new(
        "RGB",
        (640, 640),
        color="white",
    ).save(
        buffer,
        format="PNG",
    )

    return buffer.getvalue()


def validate_result(result):

    payload = result.to_dict()

    serialized = json.dumps(
        payload,
        allow_nan=False,
    )

    restored = json.loads(serialized)

    validated = (
        MaterialDetectionResponse.model_validate(
            restored["response"]
        )
    )

    assert validated.request_id == result.request_id

    assert len(validated.detections) == (
        result.detection_count
    )

    assert result.performance.total_ms >= 0

    assert validated.model.metal_enabled is False

    return payload


def compare_predictions(first, second):

    assert first.detection_count == (
        second.detection_count
    )

    assert first.response.image.sha256 == (
        second.response.image.sha256
    )

    assert first.response.summary == (
        second.response.summary
    )

    for left, right in zip(
        first.response.detections,
        second.response.detections,
    ):

        assert left.class_id == right.class_id

        assert left.material == right.material

        assert np.isclose(
            left.confidence,
            right.confidence,
            atol=1e-6,
        )

        assert left.pixel_area == right.pixel_area

        if left.bounding_box is not None:

            assert right.bounding_box is not None

            assert np.allclose(
                list(left.bounding_box.model_dump().values()),
                list(right.bounding_box.model_dump().values()),
                atol=1e-4,
            )


# ============================================================
# MAIN TEST
# ============================================================

def main():

    start = time.perf_counter()

    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s | %(message)s",
    )

    print("=" * 70)

    print("ReBuild - End-to-End Inference Pipeline Test")

    print("=" * 70)

    settings = get_settings()

    images = [
        TEST_IMAGES / name
        for name in IMAGE_NAMES
    ]

    for path in images:

        if not path.is_file():

            raise FileNotFoundError(path)

    OUTPUT.mkdir(
        parents=True,
        exist_ok=True,
    )

    protected_files = [
        settings.material_model.weights,
        *images,
    ]

    original_hashes = {
        str(path): sha256(path)
        for path in protected_files
    }

    pipeline = InferencePipeline()

    manager = pipeline.detector.model_manager

    loaded_model = manager.load_material_model()

    passed = []

    records = []

    request_ids = set()

    def mark(name):

        passed.append(name)

        print(f"[PASS] {name}")

    def register(result):

        assert result.request_id not in request_ids

        request_ids.add(result.request_id)

        return validate_result(result)

    # ========================================================
    # TEST 1: JSON-ONLY ANALYSIS
    # ========================================================

    print("\nTEST 1: JSON-ONLY ANALYSIS")

    print("-" * 70)

    with patch.object(
        manager,
        "predict_material",
        wraps=manager.predict_material,
    ) as inference:

        with patch.object(
            VisualizationService,
            "render",
            side_effect=AssertionError(
                "Unexpected visualization call."
            ),
        ):

            first = pipeline.analyze_path(
                images[0]
            )

        assert inference.call_count == 1

    register(first)

    assert first.visualization is None

    assert first.visualization_paths is None

    assert first.performance.visualization_ms == 0

    assert first.performance.visualization_saving_ms == 0

    mark("JSON-only analysis")

    mark("Single inference in JSON-only mode")

    # ========================================================
    # TEST 2: UPLOADED IMAGE BYTES
    # ========================================================

    print("\nTEST 2: BYTE-BASED ANALYSIS")

    print("-" * 70)

    uploaded = pipeline.analyze_bytes(
        images[0].read_bytes(),
        filename=images[0].name,
    )

    register(uploaded)

    compare_predictions(
        first,
        uploaded,
    )

    mark("Byte-based analysis")

    mark("File and byte prediction consistency")

    # ========================================================
    # TEST 3: IN-MEMORY VISUALIZATION
    # ========================================================

    print("\nTEST 3: IN-MEMORY VISUALIZATION")

    print("-" * 70)

    with patch.object(
        manager,
        "predict_material",
        wraps=manager.predict_material,
    ) as inference:

        visual = pipeline.analyze_path(
            images[0],
            generate_visualization=True,
        )

        assert inference.call_count == 1

    register(visual)

    compare_predictions(first, visual)

    assert visual.visualization is not None

    assert visual.visualization_paths is None

    assert (
        visual.visualization.rendered_detections
        == visual.detection_count
    )

    mark("In-memory visualization")

    mark("Single inference with visualization")

    # ========================================================
    # TEST 4: COMPLETE ANALYSIS AND STORAGE
    # ========================================================

    print("\nTEST 4: COMPLETE IMAGE ANALYSIS")

    print("-" * 70)

    for index, path in enumerate(images, start=1):

        print(
            f"\nImage {index}/{len(images)}: "
            f"{path.name}"
        )

        with patch.object(
            manager,
            "predict_material",
            wraps=manager.predict_material,
        ) as inference:

            result = pipeline.analyze_path(
                path,
                generate_visualization=True,
                save_visualization=True,
                output_directory=OUTPUT / "images",
            )

            assert inference.call_count == 1

        payload = register(result)

        assert result.visualization is not None

        assert result.visualization_paths is not None

        assert set(result.visualization_paths) == {
            "overlay",
            "material_mask",
            "comparison",
        }

        for name, value in (
            result.visualization_paths.items()
        ):

            saved_path = Path(value)

            assert saved_path.is_file()

            decoded = cv2.imread(
                str(saved_path)
            )

            assert decoded is not None

            expected = getattr(
                result.visualization,
                name,
            )

            assert decoded.shape == expected.shape

            if name == "material_mask":

                assert np.array_equal(
                    decoded,
                    expected,
                )

        response_directory = (
            OUTPUT
            / "responses"
        )

        response_directory.mkdir(
            parents=True,
            exist_ok=True,
        )

        response_path = (
            response_directory
            / f"{result.request_id}.json"
        )

        response_path.write_text(
            json.dumps(
                payload,
                indent=2,
                allow_nan=False,
            ),
            encoding="utf-8",
        )

        record = {
            "image": path.name,

            "request_id": str(
                result.request_id
            ),

            "detections": (
                result.detection_count
            ),

            "materials": {
                item.material: item.instance_count

                for item in (
                    result.response.summary.materials
                )
            },

            "coverage_percentage": (
                result.response.summary
                .total_visible_area_percentage
            ),

            "performance": (
                result.performance.to_dict()
            ),

            "response_path": str(response_path),

            "visualization_paths": (
                result.visualization_paths
            ),
        }

        records.append(record)

        print(
            f"Detections: {result.detection_count}"
        )

        print(
            f"Materials: {record['materials']}"
        )

        print(
            "Coverage: "
            f"{record['coverage_percentage']:.2f}%"
        )

        print(
            "Pipeline time: "
            f"{result.performance.total_ms:.2f} ms"
        )

    mark("Complete construction image analysis")

    mark("Visualization storage and decoding")

    mark("JSON response storage and validation")

    # ========================================================
    # TEST 5: BLANK IMAGE
    # ========================================================

    print("\nTEST 5: BLANK IMAGE")

    print("-" * 70)

    blank = pipeline.analyze_bytes(
        create_blank_image(),
        filename="blank.png",
        generate_visualization=True,
    )

    register(blank)

    assert blank.visualization is not None

    if not blank.has_detections:

        assert blank.detection_count == 0

        assert (
            blank.response.summary.unique_materials
            == 0
        )

        assert (
            blank.response.summary.total_visible_pixel_area
            == 0
        )

        assert not np.any(
            blank.visualization.material_mask
        )

        print("No-detection response verified.")

    else:

        print(
            "WARNING: Model predicted materials "
            "on the blank image."
        )

    mark("Blank image analysis")

    # ========================================================
    # TEST 6: INVALID IMAGE HANDLING
    # ========================================================

    print("\nTEST 6: INVALID INPUT")

    print("-" * 70)

    for data in [
        b"",
        b"not a valid image",
    ]:

        with patch.object(
            manager,
            "predict_material",
            wraps=manager.predict_material,
        ) as inference:

            try:

                pipeline.analyze_bytes(
                    data,
                    filename="invalid.jpg",
                )

            except ReBuildAIError as error:

                print(
                    "Rejected input:",
                    error.code,
                )

            else:

                raise AssertionError(
                    "Invalid image was accepted."
                )

            assert inference.call_count == 0

    mark("Invalid image rejection")

    # ========================================================
    # TEST 7: INVALID PIPELINE OPTIONS
    # ========================================================

    print("\nTEST 7: INVALID OPTIONS")

    print("-" * 70)

    invalid_options = [
        {
            "generate_visualization": False,
            "save_visualization": True,
            "output_directory": OUTPUT,
        },
        {
            "generate_visualization": True,
            "save_visualization": True,
            "output_directory": None,
        },
    ]

    with patch.object(
        manager,
        "predict_material",
        wraps=manager.predict_material,
    ) as inference:

        for options in invalid_options:

            try:

                pipeline.analyze_path(
                    images[0],
                    **options,
                )

            except InferencePipelineError:

                pass

            else:

                raise AssertionError(
                    "Invalid options were accepted."
                )

        assert inference.call_count == 0

    mark("Invalid pipeline option rejection")

    # ========================================================
    # TEST 8: MODEL AND SOURCE INTEGRITY
    # ========================================================

    assert manager.load_material_model() is loaded_model

    mark("Model reuse")

    assert len(request_ids) == (
        len(images) + 4
    )

    mark("Unique request identifiers")

    for path, expected in original_hashes.items():

        assert sha256(path) == expected

    mark("Source integrity")

    # ========================================================
    # FINAL REPORT
    # ========================================================

    total_detections = sum(
        item["detections"]
        for item in records
    )

    mean_pipeline_ms = sum(
        item["performance"]["total_ms"]
        for item in records
    ) / len(records)

    report = {
        "status": "PASSED",

        "tests_passed": len(passed),

        "passed_tests": passed,

        "construction_images": len(records),

        "total_detections": total_detections,

        "unique_requests": len(request_ids),

        "mean_pipeline_ms": mean_pipeline_ms,

        "blank_image_detections": (
            blank.detection_count
        ),

        "single_inference_verified": True,

        "model_reuse_verified": True,

        "source_integrity_verified": True,

        "metal_enabled": False,

        "training_performed": False,

        "accuracy_evaluation_performed": False,

        "records": records,

        "execution_seconds": (
            time.perf_counter() - start
        ),
    }

    report_path = (
        OUTPUT
        / "inference_pipeline_report.json"
    )

    report_path.write_text(
        json.dumps(
            report,
            indent=2,
            allow_nan=False,
        ),
        encoding="utf-8",
    )

    print("\n" + "=" * 70)

    print("INFERENCE PIPELINE TEST SUMMARY")

    print("=" * 70)

    print(f"Tests passed: {len(passed)}/15")

    print(
        f"Construction images: {len(records)}"
    )

    print(
        f"Total detections: {total_detections}"
    )

    print(
        f"Unique requests: {len(request_ids)}"
    )

    print(
        "Mean pipeline time: "
        f"{mean_pipeline_ms:.2f} ms"
    )

    print("File-based analysis: PASSED")

    print("Byte-based analysis: PASSED")

    print("Single inference verification: PASSED")

    print("JSON serialization: PASSED")

    print("Visualization generation: PASSED")

    print("Visualization storage: PASSED")

    print("Invalid input handling: PASSED")

    print("Model reuse: PASSED")

    print("Source integrity: PASSED")

    print("Metal specialist enabled: NO")

    print("Model training performed: NO")

    print("Accuracy evaluation performed: NO")

    print(f"\nReport: {report_path}")

    print(
        f"Execution time: "
        f"{time.perf_counter() - start:.2f}s"
    )

    print("=" * 70)

    print("INFERENCE PIPELINE TEST COMPLETED")

    print("=" * 70)


if __name__ == "__main__":

    main()
