
import time

from collections import defaultdict

import cv2
import numpy as np

from app.core.config import (
    get_settings,
    load_material_classes,
)

from app.core.exceptions import (
    PredictionProcessingError,
)

from app.schemas.prediction import (
    ImageMetadata,
    ModelMetadata,
    BoundingBox,
    PolygonPoint,
    SegmentationPolygon,
    MaterialDetection,
    MaterialClassSummary,
    DetectionSummary,
    PerformanceMetadata,
    MaterialDetectionResponse,
)

from app.services.material_detector import (
    RawMaterialResult,
)


class PredictionProcessor:

    def __init__(self):

        self.settings = get_settings()

        self.classes = load_material_classes()

    # ========================================================
    # BOUNDING BOX PROCESSING
    # ========================================================

    @staticmethod
    def _process_box(
        coordinates,
        width,
        height,
    ):

        x1, y1, x2, y2 = map(
            float,
            coordinates,
        )

        x1 = float(np.clip(x1, 0, width))
        x2 = float(np.clip(x2, 0, width))

        y1 = float(np.clip(y1, 0, height))
        y2 = float(np.clip(y2, 0, height))

        if x2 <= x1 or y2 <= y1:

            raise PredictionProcessingError(
                "Degenerate bounding box."
            )

        return BoundingBox(
            x_min=x1,
            y_min=y1,
            x_max=x2,
            y_max=y2,
        )

    # ========================================================
    # BINARY MASK PROCESSING
    # ========================================================

    @staticmethod
    def _process_mask(
        mask,
        width,
        height,
    ):

        array = mask.detach().cpu().numpy()

        if array.ndim != 2:

            raise PredictionProcessingError(
                "Expected a two-dimensional mask."
            )

        if array.shape != (height, width):

            raise PredictionProcessingError(
                "Mask does not match image dimensions. "
                "Original-resolution masks are required."
            )

        if not np.isfinite(array).all():

            raise PredictionProcessingError(
                "Non-finite mask values."
            )

        binary = np.ascontiguousarray(
            array > 0.5,
            dtype=np.uint8,
        )

        return binary

    # ========================================================
    # SEGMENTATION POLYGON EXTRACTION
    # ========================================================

    @staticmethod
    def _extract_polygons(mask):

        contours, _ = cv2.findContours(
            mask.copy(),
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE,
        )

        polygons = []

        for contour in contours:

            if len(contour) < 3:
                continue

            if cv2.contourArea(contour) <= 0:
                continue

            perimeter = cv2.arcLength(
                contour,
                True,
            )

            epsilon = min(
                2.0,
                max(0.5, perimeter * 0.001),
            )

            simplified = cv2.approxPolyDP(
                contour,
                epsilon,
                True,
            )

            if (
                len(simplified) < 3
                or cv2.contourArea(simplified) <= 0
            ):

                simplified = contour

            coordinates = simplified.reshape(-1, 2)

            if len(coordinates) < 3:
                continue

            points = [
                PolygonPoint(
                    x=float(x),
                    y=float(y),
                )
                for x, y in coordinates
            ]

            polygons.append(
                SegmentationPolygon(
                    points=points,
                )
            )

        return polygons

    # ========================================================
    # MODEL METADATA
    # ========================================================

    def _build_model_metadata(self, raw):

        status = raw.model_status

        config = self.settings.inference

        return ModelMetadata(
            model_name=status["model_name"],
            model_version=status["model_version"],
            architecture=status["architecture"],
            device=status["device"],
            checkpoint_sha256=(
                status["checkpoint_sha256"]
            ),
            image_size=config.image_size,
            confidence_threshold=(
                config.confidence_threshold
            ),
            iou_threshold=config.iou_threshold,
            max_detections=config.max_detections,
            retina_masks=config.retina_masks,
            metal_enabled=status["metal_enabled"],
        )

    # ========================================================
    # MAIN PREDICTION PROCESSING
    # ========================================================

    def process(
        self,
        raw: RawMaterialResult,
    ) -> MaterialDetectionResponse:

        start = time.perf_counter()

        if not self.settings.inference.retina_masks:

            raise PredictionProcessingError(
                "Prediction processing currently "
                "requires retina_masks=true."
            )

        image = raw.image

        prediction = raw.prediction

        width = image.width
        height = image.height

        total_pixels = width * height

        output = self.settings.output

        include_area = (
            output.include_pixel_area
            or output.include_area_percentage
        )

        detections = []

        grouped = defaultdict(list)

        class_masks = {}

        total_mask = (
            np.zeros(
                (height, width),
                dtype=np.uint8,
            )
            if include_area
            else None
        )

        warnings = [
            "Predictions are AI-generated estimates.",
            "Model confidence is not a calibrated "
            "probability of correctness.",
            "Visible pixel coverage does not represent "
            "physical area, weight or volume.",
            "Material identification does not establish "
            "structural safety or suitability for reuse.",
        ]

        if output.include_segmentation_polygons:

            warnings.append(
                "Segmentation polygons are simplified "
                "external contours and may omit holes "
                "or very small mask regions."
            )

        boxes = prediction.boxes
        masks = prediction.masks

        count = raw.detection_count

        if count > 0 and masks is None:

            raise PredictionProcessingError(
                "Missing segmentation masks."
            )

        # ====================================================
        # PROCESS INDIVIDUAL DETECTIONS
        # ====================================================

        for index in range(count):

            class_id = int(
                boxes.cls[index].item()
            )

            if class_id not in self.classes:

                raise PredictionProcessingError(
                    f"Unknown class ID: {class_id}"
                )

            material = self.classes[class_id]

            confidence = float(
                boxes.conf[index].item()
            )

            coordinates = (
                boxes.xyxy[index].tolist()
            )

            bounding_box = self._process_box(
                coordinates,
                width,
                height,
            )

            binary = self._process_mask(
                masks.data[index],
                width,
                height,
            )

            pixel_area = int(
                np.count_nonzero(binary)
            )

            if pixel_area == 0:

                warnings.append(
                    f"Prediction {index + 1} was omitted "
                    "because its segmentation mask was empty."
                )

                continue

            area_percentage = (
                pixel_area / total_pixels * 100
            )

            detection_warnings = []

            polygons = None

            if output.include_segmentation_polygons:

                polygons = self._extract_polygons(
                    binary
                )

                if not polygons:

                    detection_warnings.append(
                        "No valid external polygon could "
                        "be extracted from this mask."
                    )

            if material in {
                "stone",
                "plastic",
                "pipes",
            }:

                detection_warnings.append(
                    "This class showed weaker performance "
                    "during previous model evaluation."
                )

            detection = MaterialDetection(
                detection_id=len(detections) + 1,
                class_id=class_id,
                material=material,
                confidence=confidence,
                source_model=(
                    raw.model_status["model_name"]
                ),
                bounding_box=(
                    bounding_box
                    if output.include_bounding_boxes
                    else None
                ),
                segmentation_polygons=polygons,
                pixel_area=(
                    pixel_area
                    if output.include_pixel_area
                    else None
                ),
                area_percentage=(
                    area_percentage
                    if output.include_area_percentage
                    else None
                ),
                warnings=detection_warnings,
            )

            detections.append(detection)

            grouped[class_id].append({
                "confidence": confidence,
                "pixel_area": pixel_area,
            })

            # Union masks without double counting.
            if include_area:

                if class_id not in class_masks:

                    class_masks[class_id] = (
                        binary.copy()
                    )

                else:

                    np.bitwise_or(
                        class_masks[class_id],
                        binary,
                        out=class_masks[class_id],
                    )

                np.bitwise_or(
                    total_mask,
                    binary,
                    out=total_mask,
                )

        # ====================================================
        # PER-MATERIAL SUMMARY
        # ====================================================

        material_summaries = []

        for class_id in sorted(grouped):

            instances = grouped[class_id]

            confidences = [
                item["confidence"]
                for item in instances
            ]

            summed_area = sum(
                item["pixel_area"]
                for item in instances
            )

            visible_area = (
                int(np.count_nonzero(
                    class_masks[class_id]
                ))
                if include_area
                else None
            )

            material_summaries.append(
                MaterialClassSummary(
                    class_id=class_id,
                    material=self.classes[class_id],
                    instance_count=len(instances),
                    mean_confidence=(
                        sum(confidences)
                        / len(confidences)
                    ),
                    maximum_confidence=max(
                        confidences
                    ),
                    summed_pixel_area=(
                        summed_area
                        if output.include_pixel_area
                        else None
                    ),
                    visible_pixel_area=(
                        visible_area
                        if output.include_pixel_area
                        else None
                    ),
                    visible_area_percentage=(
                        visible_area
                        / total_pixels * 100
                        if output.include_area_percentage
                        else None
                    ),
                )
            )

        # ====================================================
        # OVERALL MASK COVERAGE
        # ====================================================

        total_visible_area = (
            int(np.count_nonzero(total_mask))
            if include_area
            else None
        )

        total_coverage = (
            total_visible_area / total_pixels * 100
            if include_area
            else None
        )

        if not detections:

            warnings.append(
                "No materials were detected at the "
                "configured confidence threshold."
            )

        summary = DetectionSummary(
            total_detections=len(detections),
            unique_materials=len(material_summaries),
            materials=material_summaries,
            total_visible_pixel_area=(
                total_visible_area
                if output.include_pixel_area
                else None
            ),
            total_visible_area_percentage=(
                total_coverage
                if output.include_area_percentage
                else None
            ),
            uncovered_area_percentage=(
                100.0 - total_coverage
                if output.include_area_percentage
                else None
            ),
        )

        # ====================================================
        # RESPONSE METADATA
        # ====================================================

        image_metadata = ImageMetadata(
            **image.metadata()
        )

        model_metadata = (
            self._build_model_metadata(raw)
        )

        timings = raw.get_model_timings()

        processing_ms = (
            time.perf_counter() - start
        ) * 1000

        performance = PerformanceMetadata(
            image_preprocessing_ms=(
                raw.image_preprocessing_ms
            ),
            **timings,
            prediction_processing_ms=processing_ms,
            total_processing_ms=(
                raw.total_processing_ms
                + processing_ms
            ),
        )

        # ====================================================
        # FINAL VALIDATED RESPONSE
        # ====================================================

        return MaterialDetectionResponse(
            request_id=raw.request_id,
            image=image_metadata,
            model=model_metadata,
            detections=detections,
            summary=summary,
            performance=performance,
            warnings=warnings,
        )
