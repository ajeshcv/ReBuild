
import logging
import time

from dataclasses import dataclass
from pathlib import Path
from uuid import UUID, uuid4

import torch

from ultralytics.engine.results import Results

from app.core.config import (
    get_settings,
    load_material_classes,
)

from app.core.model_manager import (
    get_model_manager,
)

from app.core.exceptions import (
    ModelInferenceError,
)

from app.services.image_processor import (
    ImageProcessor,
    ProcessedImage,
)


logger = logging.getLogger(__name__)


# ============================================================
# INTERNAL INFERENCE RESULT
# ============================================================

@dataclass(frozen=True)
class RawMaterialResult:

    request_id: UUID

    image: ProcessedImage

    prediction: Results

    model_status: dict

    image_preprocessing_ms: float

    model_execution_ms: float

    total_processing_ms: float

    @property
    def detection_count(self) -> int:

        if self.prediction.boxes is None:
            return 0

        return len(self.prediction.boxes)

    @property
    def has_detections(self) -> bool:

        return self.detection_count > 0

    def get_model_timings(self) -> dict:

        speed = self.prediction.speed or {}

        return {
            "model_preprocessing_ms": float(
                speed.get("preprocess") or 0.0
            ),

            "inference_ms": float(
                speed.get("inference") or 0.0
            ),

            "model_postprocessing_ms": float(
                speed.get("postprocess") or 0.0
            ),
        }


# ============================================================
# MATERIAL DETECTION SERVICE
# ============================================================

class MaterialDetector:

    def __init__(self):

        self.settings = get_settings()

        self.image_processor = ImageProcessor()

        self.model_manager = get_model_manager()

        self.material_classes = load_material_classes()

    # ========================================================
    # VALIDATE RAW PREDICTIONS
    # ========================================================

    def _validate_prediction(
        self,
        prediction: Results,
        image: ProcessedImage,
    ) -> None:

        expected_shape = (
            image.height,
            image.width,
        )

        if tuple(prediction.orig_shape) != expected_shape:

            raise ModelInferenceError(
                "Prediction dimensions do not match "
                "the processed image."
            )

        actual_classes = {
            int(key): str(value)
            for key, value in prediction.names.items()
        }

        if actual_classes != self.material_classes:

            raise ModelInferenceError(
                "Prediction class mapping mismatch."
            )

        boxes = prediction.boxes
        masks = prediction.masks

        if boxes is None:

            if masks is not None and len(masks) > 0:

                raise ModelInferenceError(
                    "Masks returned without bounding boxes."
                )

            return

        count = len(boxes)

        if count > self.settings.inference.max_detections:

            raise ModelInferenceError(
                "Maximum detection count exceeded."
            )

        if count == 0:

            if masks is not None and len(masks) > 0:

                raise ModelInferenceError(
                    "Unexpected masks for empty predictions."
                )

            return

        if masks is None:

            raise ModelInferenceError(
                "Segmentation model returned "
                "detections without masks."
            )

        if len(masks) != count:

            raise ModelInferenceError(
                "Bounding box and mask count mismatch."
            )

        coordinates = boxes.xyxy
        confidences = boxes.conf
        class_ids = boxes.cls

        if coordinates.shape != (count, 4):

            raise ModelInferenceError(
                "Unexpected bounding box dimensions."
            )

        if not torch.isfinite(coordinates).all().item():

            raise ModelInferenceError(
                "Non-finite bounding box coordinates."
            )

        if not torch.isfinite(confidences).all().item():

            raise ModelInferenceError(
                "Non-finite confidence values."
            )

        if (
            (confidences < 0).any().item()
            or (confidences > 1).any().item()
        ):

            raise ModelInferenceError(
                "Confidence outside valid range."
            )

        if not torch.isfinite(class_ids).all().item():

            raise ModelInferenceError(
                "Non-finite class IDs."
            )

        for value in class_ids.detach().cpu().tolist():

            if (
                not float(value).is_integer()
                or int(value) not in self.material_classes
            ):

                raise ModelInferenceError(
                    f"Unexpected material class ID: {value}"
                )

        if masks.data.ndim != 3:

            raise ModelInferenceError(
                "Unexpected segmentation mask dimensions."
            )

        if self.settings.inference.retina_masks:

            mask_shape = tuple(
                masks.data.shape[-2:]
            )

            if mask_shape != expected_shape:

                raise ModelInferenceError(
                    "Retina mask dimensions do not "
                    "match the original image."
                )

    # ========================================================
    # INTERNAL INFERENCE
    # ========================================================

    def _detect(
        self,
        image: ProcessedImage,
        request_id: UUID,
        preprocessing_ms: float,
        start_time: float,
    ) -> RawMaterialResult:

        logger.info(
            "Starting material inference: %s | %sx%s",
            request_id,
            image.width,
            image.height,
        )

        inference_start = time.perf_counter()

        try:

            predictions = (
                self.model_manager.predict_material(
                    image.bgr
                )
            )

            if len(predictions) != 1:

                raise ModelInferenceError(
                    "Expected exactly one image prediction."
                )

            prediction = predictions[0]

            self._validate_prediction(
                prediction,
                image,
            )

            # Move prediction tensors to CPU for
            # downstream processing.
            prediction = prediction.cpu()

            model_status = (
                self.model_manager.get_status()
            )

        except ModelInferenceError:

            raise

        except Exception as error:

            logger.exception(
                "Material inference failed: %s",
                request_id,
            )

            raise ModelInferenceError(
                "Material inference could not be completed."
            ) from error

        execution_ms = (
            time.perf_counter() - inference_start
        ) * 1000

        result = RawMaterialResult(
            request_id=request_id,
            image=image,
            prediction=prediction,
            model_status=model_status,
            image_preprocessing_ms=preprocessing_ms,
            model_execution_ms=execution_ms,
            total_processing_ms=(
                time.perf_counter() - start_time
            ) * 1000,
        )

        logger.info(
            "Material inference completed: %s | "
            "detections=%s | total=%.2fms",
            request_id,
            result.detection_count,
            result.total_processing_ms,
        )

        return result

    # ========================================================
    # DETECT FROM FILE
    # ========================================================

    def detect_from_path(
        self,
        path: str | Path,
    ) -> RawMaterialResult:

        start = time.perf_counter()

        request_id = uuid4()

        image = self.image_processor.from_path(path)

        preprocessing_ms = (
            time.perf_counter() - start
        ) * 1000

        return self._detect(
            image=image,
            request_id=request_id,
            preprocessing_ms=preprocessing_ms,
            start_time=start,
        )

    # ========================================================
    # DETECT FROM UPLOADED BYTES
    # ========================================================

    def detect_from_bytes(
        self,
        data: bytes,
        filename: str | None = None,
    ) -> RawMaterialResult:

        start = time.perf_counter()

        request_id = uuid4()

        image = self.image_processor.from_bytes(
            data,
            filename=filename,
        )

        preprocessing_ms = (
            time.perf_counter() - start
        ) * 1000

        return self._detect(
            image=image,
            request_id=request_id,
            preprocessing_ms=preprocessing_ms,
            start_time=start,
        )
