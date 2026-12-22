
import hashlib
import logging

from threading import RLock

import torch

from ultralytics import YOLO

from app.core.config import (
    get_settings,
    load_material_classes,
)

import os

os.environ["YOLO_AUTOINSTALL"] = "false"

logger = logging.getLogger(__name__)


class ModelManager:

    def __init__(self):

        self.settings = get_settings()

        self.device = self._resolve_device()

        self._material_model = None

        self._checkpoint_sha256 = None

        self._lock = RLock()

    # ========================================================
    # DEVICE SELECTION
    # ========================================================

    def _resolve_device(self) -> str:

        configured = self.settings.runtime.device

        if configured == "cpu":
            return "cpu"

        if torch.cuda.is_available():
            return "cuda:0"

        if self.settings.runtime.allow_cpu_fallback:

            logger.warning(
                "CUDA unavailable. Using CPU."
            )

            return "cpu"

        raise RuntimeError(
            "CUDA unavailable and CPU fallback disabled."
        )

    # ========================================================
    # CHECKPOINT HASH
    # ========================================================

    @staticmethod
    def _sha256(path) -> str:

        digest = hashlib.sha256()

        with path.open("rb") as file:

            for chunk in iter(
                lambda: file.read(1024 * 1024),
                b""
            ):
                digest.update(chunk)

        return digest.hexdigest()

    # ========================================================
    # LOAD MATERIAL MODEL
    # ========================================================

    def load_material_model(self):

        with self._lock:

            if self._material_model is not None:
                return self._material_model

            config = self.settings.material_model

            logger.info(
                "Loading material model: %s",
                config.name
            )

            model = YOLO(
                str(config.weights),
                task="segment"
            )

            if model.task != "segment":
                raise RuntimeError(
                    "Expected a segmentation model."
                )

            expected_classes = load_material_classes()

            actual_classes = {
                int(key): str(value)
                for key, value in model.names.items()
            }

            if actual_classes != expected_classes:
                raise RuntimeError(
                    "Checkpoint class mapping does not "
                    "match material_classes.yaml."
                )

            model.to(self.device)

            self._checkpoint_sha256 = self._sha256(
                config.weights
            )

            self._material_model = model

            logger.info(
                "Material model loaded on %s",
                self.device
            )

            return self._material_model

    # ========================================================
    # THREAD-SAFE PREDICTION
    # ========================================================

    def predict_material(self, image):

        with self._lock:

            model = self.load_material_model()

            config = self.settings.inference

            with torch.inference_mode():

                results = model.predict(
                    source=image,
                    imgsz=config.image_size,
                    conf=config.confidence_threshold,
                    iou=config.iou_threshold,
                    max_det=config.max_detections,
                    retina_masks=config.retina_masks,
                    device=self.device,
                    save=False,
                    verbose=False,
                    stream=False,
                )

            return results

    # ========================================================
    # MODEL STATUS
    # ========================================================

    def get_status(self) -> dict:

        with self._lock:

            config = self.settings.material_model

            return {
                "model_name": config.name,
                "model_version": config.version,
                "architecture": config.architecture,
                "task": "instance_segmentation",
                "loaded": self._material_model is not None,
                "device": self.device,
                "cuda_available": torch.cuda.is_available(),
                "gpu_name": (
                    torch.cuda.get_device_name(0)
                    if self.device.startswith("cuda")
                    else None
                ),
                "weights": str(config.weights),
                "checkpoint_sha256": self._checkpoint_sha256,
                "classes": load_material_classes(),
                "metal_enabled": (
                    self.settings.metal_model.enabled
                ),
            }


# ============================================================
# SHARED MODEL MANAGER
# ============================================================

_manager = None

_manager_lock = RLock()


def get_model_manager() -> ModelManager:

    global _manager

    with _manager_lock:

        if _manager is None:
            _manager = ModelManager()

        return _manager
