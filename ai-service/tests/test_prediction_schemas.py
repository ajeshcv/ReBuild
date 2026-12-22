
import sys
import json
import time

from copy import deepcopy
from pathlib import Path

from pydantic import ValidationError


AI_SERVICE_ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(AI_SERVICE_ROOT))


from app.schemas.prediction import (
    MaterialDetectionResponse,
    BoundingBox,
    SegmentationPolygon,
    ErrorResponse,
    ErrorDetails,
)


def create_sample_response():

    return {
        "image": {
            "filename": "sample_construction.jpg",
            "width": 1000,
            "height": 800,
            "original_width": 1000,
            "original_height": 800,
            "format": "JPEG",
            "original_mode": "RGB",
            "file_size_bytes": 150000,
            "total_pixels": 800000,
            "sha256": "a" * 64,
            "exif_orientation": 1,
            "orientation_corrected": False,
        },

        "model": {
            "model_name": "rebuild_material_v1",
            "model_version": "1.0.0",
            "architecture": "yolo11n-seg",
            "device": "cuda:0",
            "checkpoint_sha256": "b" * 64,
            "image_size": 640,
            "confidence_threshold": 0.25,
            "iou_threshold": 0.50,
            "max_detections": 100,
            "retina_masks": True,
            "metal_enabled": False,
        },

        "detections": [
            {
                "detection_id": 1,
                "class_id": 1,
                "material": "brick",
                "confidence": 0.94,
                "source_model": "rebuild_material_v1",

                "bounding_box": {
                    "x_min": 100,
                    "y_min": 100,
                    "x_max": 400,
                    "y_max": 300,
                },

                "segmentation_polygons": [
                    {
                        "points": [
                            {"x": 100, "y": 100},
                            {"x": 400, "y": 100},
                            {"x": 400, "y": 300},
                            {"x": 100, "y": 300},
                        ]
                    }
                ],

                "pixel_area": 60000,
                "area_percentage": 7.5,
            }
        ],

        "summary": {
            "total_detections": 1,
            "unique_materials": 1,

            "materials": [
                {
                    "class_id": 1,
                    "material": "brick",
                    "instance_count": 1,
                    "mean_confidence": 0.94,
                    "maximum_confidence": 0.94,
                    "summed_pixel_area": 60000,
                    "visible_pixel_area": 60000,
                    "visible_area_percentage": 7.5,
                }
            ],

            "total_visible_pixel_area": 60000,
            "total_visible_area_percentage": 7.5,
            "uncovered_area_percentage": 92.5,
        },

        "performance": {
            "image_preprocessing_ms": 4.0,
            "model_preprocessing_ms": 1.0,
            "inference_ms": 6.0,
            "model_postprocessing_ms": 2.0,
            "prediction_processing_ms": 3.0,
            "total_processing_ms": 16.0,
        },

        "warnings": [
            "Synthetic schema test data."
        ],
    }


def expect_validation_error(name, operation):

    try:

        operation()

    except ValidationError:

        print(f"[PASS] {name}")

        return

    raise AssertionError(
        f"{name}: expected ValidationError."
    )


def main():

    start = time.perf_counter()

    passed = 0

    print("=" * 70)
    print("ReBuild - Prediction Schema Tests")
    print("=" * 70)

    # TEST 1: VALID RESPONSE

    sample = create_sample_response()

    response = MaterialDetectionResponse.model_validate(
        sample
    )

    assert response.status == "success"
    assert len(response.detections) == 1

    print("\n[PASS] Valid prediction response")

    passed += 1

    # TEST 2: JSON SERIALIZATION

    serialized = response.model_dump_json()

    restored = MaterialDetectionResponse.model_validate_json(
        serialized
    )

    assert restored == response

    print("[PASS] JSON serialization and round trip")

    passed += 1

    # TEST 3: INVALID CONFIDENCE

    invalid = deepcopy(sample)

    invalid["detections"][0]["confidence"] = 1.5

    expect_validation_error(
        "Invalid confidence rejection",
        lambda: MaterialDetectionResponse.model_validate(
            invalid
        ),
    )

    passed += 1

    # TEST 4: INVALID BOUNDING BOX

    expect_validation_error(
        "Invalid bounding box rejection",
        lambda: BoundingBox(
            x_min=300,
            y_min=100,
            x_max=100,
            y_max=200,
        ),
    )

    passed += 1

    # TEST 5: DEGENERATE POLYGON

    expect_validation_error(
        "Degenerate polygon rejection",
        lambda: SegmentationPolygon(
            points=[
                {"x": 10, "y": 10},
                {"x": 20, "y": 20},
                {"x": 30, "y": 30},
            ]
        ),
    )

    passed += 1

    # TEST 6: INVALID IMAGE PIXEL COUNT

    invalid = deepcopy(sample)

    invalid["image"]["total_pixels"] = 100

    expect_validation_error(
        "Image pixel count validation",
        lambda: MaterialDetectionResponse.model_validate(
            invalid
        ),
    )

    passed += 1

    # TEST 7: OUT-OF-BOUNDS BOX

    invalid = deepcopy(sample)

    invalid["detections"][0][
        "bounding_box"
    ]["x_max"] = 2000

    expect_validation_error(
        "Bounding box boundary validation",
        lambda: MaterialDetectionResponse.model_validate(
            invalid
        ),
    )

    passed += 1

    # TEST 8: OUT-OF-BOUNDS POLYGON

    invalid = deepcopy(sample)

    invalid["detections"][0][
        "segmentation_polygons"
    ][0]["points"][0]["x"] = 2000

    expect_validation_error(
        "Polygon boundary validation",
        lambda: MaterialDetectionResponse.model_validate(
            invalid
        ),
    )

    passed += 1

    # TEST 9: DETECTION COUNT MISMATCH

    invalid = deepcopy(sample)

    invalid["detections"] = []

    expect_validation_error(
        "Detection count consistency",
        lambda: MaterialDetectionResponse.model_validate(
            invalid
        ),
    )

    passed += 1

    # TEST 10: AREA PERCENTAGE MISMATCH

    invalid = deepcopy(sample)

    invalid["detections"][0][
        "area_percentage"
    ] = 50.0

    expect_validation_error(
        "Detection area consistency",
        lambda: MaterialDetectionResponse.model_validate(
            invalid
        ),
    )

    passed += 1

    # TEST 11: IMPOSSIBLE UNION AREA

    invalid = deepcopy(sample)

    invalid["summary"]["materials"][0][
        "visible_pixel_area"
    ] = 70000

    expect_validation_error(
        "Union area consistency",
        lambda: MaterialDetectionResponse.model_validate(
            invalid
        ),
    )

    passed += 1

    # TEST 12: INVALID TOTAL COVERAGE

    invalid = deepcopy(sample)

    invalid["summary"][
        "total_visible_area_percentage"
    ] = 80.0

    expect_validation_error(
        "Total coverage consistency",
        lambda: MaterialDetectionResponse.model_validate(
            invalid
        ),
    )

    passed += 1

    # TEST 13: DUPLICATE DETECTION IDS

    invalid = deepcopy(sample)

    invalid["detections"].append(
        deepcopy(invalid["detections"][0])
    )

    invalid["summary"]["total_detections"] = 2

    invalid["summary"]["materials"][0][
        "instance_count"
    ] = 2

    expect_validation_error(
        "Duplicate detection ID rejection",
        lambda: MaterialDetectionResponse.model_validate(
            invalid
        ),
    )

    passed += 1

    # TEST 14: EMPTY DETECTION RESPONSE

    empty = deepcopy(sample)

    empty["detections"] = []

    empty["summary"] = {
        "total_detections": 0,
        "unique_materials": 0,
        "materials": [],
        "total_visible_pixel_area": 0,
        "total_visible_area_percentage": 0.0,
        "uncovered_area_percentage": 100.0,
    }

    empty_response = (
        MaterialDetectionResponse.model_validate(empty)
    )

    assert empty_response.summary.total_detections == 0

    print("[PASS] Empty detection response")

    passed += 1

    # TEST 15: OPTIONAL OUTPUT FIELDS

    optional = deepcopy(sample)

    detection = optional["detections"][0]

    detection["bounding_box"] = None
    detection["segmentation_polygons"] = None
    detection["pixel_area"] = None
    detection["area_percentage"] = None

    optional_response = (
        MaterialDetectionResponse.model_validate(
            optional
        )
    )

    assert (
        optional_response.detections[0].bounding_box
        is None
    )

    print("[PASS] Optional output fields")

    passed += 1

    # TEST 16: STANDARD ERROR RESPONSE

    error = ErrorResponse(
        error=ErrorDetails(
            code="INVALID_IMAGE",
            message="Image validation failed.",
        )
    )

    assert error.status == "error"

    print("[PASS] Standard error response")

    passed += 1

    # TEST 17: UNKNOWN FIELD REJECTION

    invalid = deepcopy(sample)

    invalid["unexpected_field"] = True

    expect_validation_error(
        "Unknown field rejection",
        lambda: MaterialDetectionResponse.model_validate(
            invalid
        ),
    )

    passed += 1

    # TEST 18: NON-FINITE VALUE REJECTION

    invalid = deepcopy(sample)

    invalid["detections"][0]["confidence"] = float(
        "nan"
    )

    expect_validation_error(
        "Non-finite value rejection",
        lambda: MaterialDetectionResponse.model_validate(
            invalid
        ),
    )

    passed += 1

    # SAVE SYNTHETIC RESPONSE

    output = (
        AI_SERVICE_ROOT
        / "runs/schema_validation"
    )

    output.mkdir(
        parents=True,
        exist_ok=True,
    )

    response_path = output / "sample_prediction.json"

    response_path.write_text(
        response.model_dump_json(indent=4),
        encoding="utf-8",
    )

    schema_path = output / "prediction_schema.json"

    schema_path.write_text(
        json.dumps(
            MaterialDetectionResponse.model_json_schema(),
            indent=4,
        ),
        encoding="utf-8",
    )

    print("\n" + "=" * 70)
    print("PREDICTION SCHEMA TEST SUMMARY")
    print("=" * 70)

    print(f"Tests passed: {passed}/18")
    print("Response validation: PASSED")
    print("JSON serialization: PASSED")
    print("Coordinate validation: PASSED")
    print("Area consistency checks: PASSED")
    print("Empty detection handling: PASSED")
    print("Error response validation: PASSED")
    print("Model training performed: NO")
    print("Model inference performed: NO")

    print(f"\nSample response: {response_path}")
    print(f"JSON schema: {schema_path}")

    print(
        f"Execution time: "
        f"{time.perf_counter() - start:.2f}s"
    )

    print("=" * 70)
    print("PREDICTION SCHEMA TEST COMPLETED")
    print("=" * 70)


if __name__ == "__main__":
    main()
