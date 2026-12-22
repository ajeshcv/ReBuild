
import sys
import json
import logging
import time

from pathlib import Path


AI_SERVICE_ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(AI_SERVICE_ROOT))


from app.core.config import (
    get_settings,
    load_material_classes,
)

from app.core.model_manager import (
    get_model_manager,
)


def main():

    start = time.perf_counter()

    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s | %(message)s",
    )

    print("=" * 70)
    print("ReBuild - Model Manager Smoke Test")
    print("=" * 70)

    print("\nVALIDATING CONFIGURATION")
    print("-" * 70)

    settings = get_settings()

    print(f"Application: {settings.application.name}")
    print(f"Version: {settings.application.version}")
    print(f"Environment: {settings.application.environment}")
    print(f"Model: {settings.material_model.name}")
    print(f"Weights: {settings.material_model.weights}")
    print(f"Image size: {settings.inference.image_size}")
    print(
        "Confidence threshold:",
        settings.inference.confidence_threshold
    )

    print("\nVALIDATING MATERIAL CLASSES")
    print("-" * 70)

    classes = load_material_classes()

    for class_id, name in classes.items():
        print(f"{class_id}: {name}")

    assert len(classes) == 10

    print("\nINITIALIZING MODEL MANAGER")
    print("-" * 70)

    manager = get_model_manager()

    assert manager is get_model_manager()

    print("Shared manager verification: PASSED")

    print("\nLOADING MATERIAL MODEL")
    print("-" * 70)

    model = manager.load_material_model()

    assert model.task == "segment"

    assert model.names == classes

    print("\nVERIFYING MODEL REUSE")
    print("-" * 70)

    second_model = manager.load_material_model()

    assert model is second_model

    print("Model reuse: PASSED")

    status = manager.get_status()

    assert status["loaded"] is True

    assert status["metal_enabled"] is False

    print("\nMODEL STATUS")
    print("-" * 70)

    print(json.dumps(status, indent=4))

    print("\n" + "=" * 70)
    print("MODEL MANAGER TEST SUMMARY")
    print("=" * 70)

    print("Configuration validation: PASSED")
    print("Class mapping validation: PASSED")
    print("Model loading: PASSED")
    print("Shared manager: PASSED")
    print("Model reuse: PASSED")
    print("Metal specialist enabled: NO")
    print("Model training performed: NO")
    print("Image inference performed: NO")

    print(
        f"Execution time: "
        f"{time.perf_counter() - start:.2f}s"
    )

    print("=" * 70)
    print("MODEL MANAGER TEST COMPLETED")
    print("=" * 70)


if __name__ == "__main__":
    main()
