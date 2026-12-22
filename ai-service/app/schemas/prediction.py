
from datetime import datetime, timezone
from typing import Literal
from uuid import UUID, uuid4

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    model_validator,
)


# ============================================================
# BASE SCHEMA
# ============================================================

class ReBuildSchema(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        allow_inf_nan=False,
    )


# ============================================================
# IMAGE METADATA
# ============================================================

class ImageMetadata(ReBuildSchema):

    filename: str | None = None

    width: int = Field(gt=0)
    height: int = Field(gt=0)

    original_width: int = Field(gt=0)
    original_height: int = Field(gt=0)

    format: str
    original_mode: str

    file_size_bytes: int = Field(gt=0)
    total_pixels: int = Field(gt=0)

    sha256: str = Field(
        pattern=r"^[a-f0-9]{64}$"
    )

    exif_orientation: int = Field(
        ge=1,
        le=8,
    )

    orientation_corrected: bool

    @model_validator(mode="after")
    def validate_pixel_count(self):

        if self.total_pixels != self.width * self.height:

            raise ValueError(
                "Image pixel count does not match dimensions."
            )

        return self


# ============================================================
# MODEL METADATA
# ============================================================

class ModelMetadata(ReBuildSchema):

    model_name: str = Field(min_length=1)
    model_version: str = Field(min_length=1)

    architecture: str

    task: Literal["instance_segmentation"] = (
        "instance_segmentation"
    )

    device: str

    checkpoint_sha256: str = Field(
        pattern=r"^[a-f0-9]{64}$"
    )

    image_size: int = Field(gt=0)

    confidence_threshold: float = Field(
        gt=0,
        le=1,
    )

    iou_threshold: float = Field(
        gt=0,
        le=1,
    )

    max_detections: int = Field(gt=0)

    retina_masks: bool

    metal_enabled: bool = False


# ============================================================
# BOUNDING BOX
# ============================================================

class BoundingBox(ReBuildSchema):

    x_min: float = Field(ge=0)
    y_min: float = Field(ge=0)

    x_max: float = Field(ge=0)
    y_max: float = Field(ge=0)

    @model_validator(mode="after")
    def validate_coordinates(self):

        if self.x_max <= self.x_min:

            raise ValueError(
                "Bounding box width must be positive."
            )

        if self.y_max <= self.y_min:

            raise ValueError(
                "Bounding box height must be positive."
            )

        return self


# ============================================================
# SEGMENTATION POINT
# ============================================================

class PolygonPoint(ReBuildSchema):

    x: float = Field(ge=0)
    y: float = Field(ge=0)


# ============================================================
# SEGMENTATION POLYGON
# ============================================================

class SegmentationPolygon(ReBuildSchema):

    points: list[PolygonPoint] = Field(
        min_length=3
    )

    @model_validator(mode="after")
    def validate_polygon(self):

        coordinates = [
            (point.x, point.y)
            for point in self.points
        ]

        if len(set(coordinates)) < 3:

            raise ValueError(
                "Polygon requires at least three "
                "distinct vertices."
            )

        area = 0.0

        for index, current in enumerate(coordinates):

            following = coordinates[
                (index + 1) % len(coordinates)
            ]

            area += (
                current[0] * following[1]
                - following[0] * current[1]
            )

        if abs(area) <= 1e-9:

            raise ValueError(
                "Polygon area must be positive."
            )

        return self


# ============================================================
# MATERIAL DETECTION
# ============================================================

class MaterialDetection(ReBuildSchema):

    detection_id: int = Field(ge=1)

    class_id: int = Field(ge=0)

    material: str = Field(min_length=1)

    confidence: float = Field(
        ge=0,
        le=1,
    )

    source_model: str

    bounding_box: BoundingBox | None = None

    segmentation_polygons: (
        list[SegmentationPolygon] | None
    ) = None

    pixel_area: int | None = Field(
        default=None,
        gt=0,
    )

    area_percentage: float | None = Field(
        default=None,
        gt=0,
        le=100,
    )

    warnings: list[str] = Field(
        default_factory=list
    )


# ============================================================
# PER-MATERIAL SUMMARY
# ============================================================

class MaterialClassSummary(ReBuildSchema):

    class_id: int = Field(ge=0)

    material: str = Field(min_length=1)

    instance_count: int = Field(gt=0)

    mean_confidence: float = Field(
        ge=0,
        le=1,
    )

    maximum_confidence: float = Field(
        ge=0,
        le=1,
    )

    # Individual areas can overlap.
    summed_pixel_area: int | None = Field(
        default=None,
        ge=0,
    )

    # Union of all masks for this material.
    visible_pixel_area: int | None = Field(
        default=None,
        ge=0,
    )

    visible_area_percentage: float | None = Field(
        default=None,
        ge=0,
        le=100,
    )

    @model_validator(mode="after")
    def validate_summary(self):

        if self.mean_confidence > self.maximum_confidence:

            raise ValueError(
                "Mean confidence cannot exceed "
                "maximum confidence."
            )

        if (
            self.summed_pixel_area is not None
            and self.visible_pixel_area is not None
            and self.visible_pixel_area
            > self.summed_pixel_area
        ):

            raise ValueError(
                "Union area cannot exceed summed area."
            )

        return self


# ============================================================
# OVERALL DETECTION SUMMARY
# ============================================================

class DetectionSummary(ReBuildSchema):

    total_detections: int = Field(ge=0)

    unique_materials: int = Field(ge=0)

    materials: list[MaterialClassSummary] = Field(
        default_factory=list
    )

    total_visible_pixel_area: int | None = Field(
        default=None,
        ge=0,
    )

    total_visible_area_percentage: float | None = Field(
        default=None,
        ge=0,
        le=100,
    )

    uncovered_area_percentage: float | None = Field(
        default=None,
        ge=0,
        le=100,
    )

    @model_validator(mode="after")
    def validate_counts(self):

        if self.unique_materials != len(self.materials):

            raise ValueError(
                "Unique material count mismatch."
            )

        class_ids = [
            material.class_id
            for material in self.materials
        ]

        if len(set(class_ids)) != len(class_ids):

            raise ValueError(
                "Duplicate material summaries."
            )

        total = sum(
            material.instance_count
            for material in self.materials
        )

        if total != self.total_detections:

            raise ValueError(
                "Total detection count mismatch."
            )

        if (
            self.total_visible_area_percentage is not None
            and self.uncovered_area_percentage is not None
        ):

            combined = (
                self.total_visible_area_percentage
                + self.uncovered_area_percentage
            )

            if abs(combined - 100.0) > 0.01:

                raise ValueError(
                    "Covered and uncovered area "
                    "must total 100 percent."
                )

        return self


# ============================================================
# PERFORMANCE METADATA
# ============================================================

class PerformanceMetadata(ReBuildSchema):

    image_preprocessing_ms: float = Field(ge=0)

    model_preprocessing_ms: float = Field(ge=0)

    inference_ms: float = Field(ge=0)

    model_postprocessing_ms: float = Field(ge=0)

    prediction_processing_ms: float = Field(ge=0)

    total_processing_ms: float = Field(ge=0)


# ============================================================
# FINAL MATERIAL DETECTION RESPONSE
# ============================================================

class MaterialDetectionResponse(ReBuildSchema):

    schema_version: Literal["1.0"] = "1.0"

    request_id: UUID = Field(
        default_factory=uuid4
    )

    timestamp: datetime = Field(
        default_factory=lambda: datetime.now(
            timezone.utc
        )
    )

    status: Literal["success"] = "success"

    image: ImageMetadata

    model: ModelMetadata

    detections: list[MaterialDetection] = Field(
        default_factory=list
    )

    summary: DetectionSummary

    performance: PerformanceMetadata

    warnings: list[str] = Field(
        default_factory=list
    )

    @model_validator(mode="after")
    def validate_response(self):

        if self.summary.total_detections != len(
            self.detections
        ):

            raise ValueError(
                "Detection list and summary count mismatch."
            )

        detection_ids = [
            item.detection_id
            for item in self.detections
        ]

        if len(set(detection_ids)) != len(detection_ids):

            raise ValueError(
                "Duplicate detection IDs."
            )

        if len(self.detections) > self.model.max_detections:

            raise ValueError(
                "Maximum detection count exceeded."
            )

        width = self.image.width
        height = self.image.height
        total_pixels = self.image.total_pixels

        grouped = {}

        for detection in self.detections:

            grouped.setdefault(
                detection.class_id, []
            ).append(detection)

            box = detection.bounding_box

            if box is not None:

                if (
                    box.x_max > width
                    or box.y_max > height
                ):

                    raise ValueError(
                        "Bounding box outside image boundaries."
                    )

            for polygon in (
                detection.segmentation_polygons or []
            ):

                for point in polygon.points:

                    if point.x > width or point.y > height:

                        raise ValueError(
                            "Polygon outside image boundaries."
                        )

            if detection.pixel_area is not None:

                if detection.pixel_area > total_pixels:

                    raise ValueError(
                        "Detection area exceeds image area."
                    )

                if detection.area_percentage is not None:

                    expected = (
                        detection.pixel_area
                        / total_pixels
                        * 100
                    )

                    if abs(
                        expected - detection.area_percentage
                    ) > 0.01:

                        raise ValueError(
                            "Detection area percentage mismatch."
                        )

        if len(grouped) != self.summary.unique_materials:

            raise ValueError(
                "Detected material count mismatch."
            )

        for material in self.summary.materials:

            instances = grouped.get(
                material.class_id, []
            )

            if len(instances) != material.instance_count:

                raise ValueError(
                    "Material instance count mismatch."
                )

            if any(
                item.material != material.material
                for item in instances
            ):

                raise ValueError(
                    "Material class name mismatch."
                )

            if (
                material.visible_pixel_area is not None
                and material.visible_pixel_area > total_pixels
            ):

                raise ValueError(
                    "Material union area exceeds image area."
                )

            if (
                material.visible_pixel_area is not None
                and material.visible_area_percentage is not None
            ):

                expected = (
                    material.visible_pixel_area
                    / total_pixels
                    * 100
                )

                if abs(
                    expected - material.visible_area_percentage
                ) > 0.01:

                    raise ValueError(
                        "Material coverage percentage mismatch."
                    )

        visible = self.summary.total_visible_pixel_area

        if visible is not None:

            if visible > total_pixels:

                raise ValueError(
                    "Total visible area exceeds image area."
                )

            percentage = (
                self.summary.total_visible_area_percentage
            )

            if percentage is not None:

                expected = visible / total_pixels * 100

                if abs(expected - percentage) > 0.01:

                    raise ValueError(
                        "Total coverage percentage mismatch."
                    )

            for material in self.summary.materials:

                if (
                    material.visible_pixel_area is not None
                    and material.visible_pixel_area > visible
                ):

                    raise ValueError(
                        "Material area exceeds total union area."
                    )

        return self


# ============================================================
# STANDARD ERROR RESPONSE
# ============================================================

class ErrorDetails(ReBuildSchema):

    code: str
    message: str


class ErrorResponse(ReBuildSchema):

    schema_version: Literal["1.0"] = "1.0"

    request_id: UUID = Field(
        default_factory=uuid4
    )

    timestamp: datetime = Field(
        default_factory=lambda: datetime.now(
            timezone.utc
        )
    )

    status: Literal["error"] = "error"

    error: ErrorDetails
