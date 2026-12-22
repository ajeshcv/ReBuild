
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import yaml

from app.core.config import (
    AI_SERVICE_ROOT,
    load_material_classes,
)

from app.core.exceptions import ReBuildAIError

from app.services.material_detector import (
    RawMaterialResult,
)


CONFIG_PATH = (
    AI_SERVICE_ROOT
    / "configs/visualization.yaml"
)


class VisualizationError(ReBuildAIError):

    code = "VISUALIZATION_FAILED"


@dataclass(frozen=True)
class VisualizationResult:

    overlay: np.ndarray

    material_mask: np.ndarray

    comparison: np.ndarray

    rendered_detections: int

    overlapping_pixels: int


class VisualizationService:

    def __init__(self):

        with CONFIG_PATH.open(
            "r",
            encoding="utf-8",
        ) as file:

            config = yaml.safe_load(file)

        self.config = config["visualization"]

        self.classes = load_material_classes()

        self.display_names = config["display_names"]

        self.colors = {
            material: self._hex_to_bgr(color)
            for material, color
            in config["colors"].items()
        }

        expected = set(self.classes.values())

        if set(self.colors) != expected:

            raise VisualizationError(
                "Visualization colour mapping mismatch."
            )

        if set(self.display_names) != expected:

            raise VisualizationError(
                "Display name mapping mismatch."
            )

        if not 0 <= self.config["mask_alpha"] <= 1:

            raise VisualizationError(
                "Invalid mask alpha."
            )

        for key in (
            "box_thickness",
            "contour_thickness",
            "font_scale",
            "font_thickness",
            "comparison_max_width",
        ):

            if self.config[key] <= 0:

                raise VisualizationError(
                    f"Invalid visualization setting: {key}"
                )

        if not 1 <= self.config["jpeg_quality"] <= 100:

            raise VisualizationError(
                "Invalid JPEG quality."
            )

    # ========================================================
    # COLOUR CONVERSION
    # ========================================================

    @staticmethod
    def _hex_to_bgr(value):

        value = value.lstrip("#")

        if len(value) != 6:

            raise VisualizationError(
                "Invalid hexadecimal colour."
            )

        try:

            red = int(value[0:2], 16)
            green = int(value[2:4], 16)
            blue = int(value[4:6], 16)

        except ValueError as error:

            raise VisualizationError(
                "Invalid hexadecimal colour."
            ) from error

        return blue, green, red

    # ========================================================
    # LABEL DRAWING
    # ========================================================

    def _draw_label(
        self,
        image,
        text,
        x,
        y,
        color,
    ):

        height, width = image.shape[:2]

        font = cv2.FONT_HERSHEY_SIMPLEX

        scale = self.config["font_scale"]

        thickness = self.config["font_thickness"]

        padding = 5

        (text_width, text_height), baseline = (
            cv2.getTextSize(
                text,
                font,
                scale,
                thickness,
            )
        )

        available_width = max(1, width - 2 * padding)

        if text_width > available_width:

            scale *= available_width / text_width

            (text_width, text_height), baseline = (
                cv2.getTextSize(
                    text,
                    font,
                    scale,
                    thickness,
                )
            )

        label_width = text_width + padding * 2

        label_height = (
            text_height + baseline + padding * 2
        )

        x = max(
            0,
            min(x, width - label_width),
        )

        top = y - label_height

        if top < 0:

            top = y

        top = max(
            0,
            min(top, height - label_height),
        )

        right = min(
            width - 1,
            x + label_width,
        )

        bottom = min(
            height - 1,
            top + label_height,
        )

        cv2.rectangle(
            image,
            (x, top),
            (right, bottom),
            color,
            -1,
        )

        blue, green, red = color

        luminance = (
            0.299 * red
            + 0.587 * green
            + 0.114 * blue
        )

        text_color = (
            (0, 0, 0)
            if luminance > 150
            else (255, 255, 255)
        )

        cv2.putText(
            image,
            text,
            (
                x + padding,
                top + padding + text_height,
            ),
            font,
            scale,
            text_color,
            thickness,
            cv2.LINE_AA,
        )

    # ========================================================
    # COMPARISON IMAGE
    # ========================================================

    def _create_comparison(
        self,
        original,
        overlay,
    ):

        height, width = original.shape[:2]

        maximum_width = (
            self.config["comparison_max_width"]
        )

        target_width = min(
            width,
            max(1, (maximum_width - 8) // 2),
        )

        target_height = max(
            1,
            round(
                height * target_width / width
            ),
        )

        original_resized = cv2.resize(
            original,
            (target_width, target_height),
            interpolation=cv2.INTER_AREA,
        )

        overlay_resized = cv2.resize(
            overlay,
            (target_width, target_height),
            interpolation=cv2.INTER_AREA,
        )

        separator = np.full(
            (target_height, 8, 3),
            255,
            dtype=np.uint8,
        )

        comparison = np.concatenate(
            [
                original_resized,
                separator,
                overlay_resized,
            ],
            axis=1,
        )

        header = np.full(
            (45, comparison.shape[1], 3),
            (30, 30, 30),
            dtype=np.uint8,
        )

        cv2.putText(
            header,
            "Original Image",
            (12, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

        cv2.putText(
            header,
            "ReBuild AI Predictions",
            (target_width + 20, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

        return np.concatenate(
            [header, comparison],
            axis=0,
        )

    # ========================================================
    # MAIN VISUALIZATION
    # ========================================================

    def render(
        self,
        raw: RawMaterialResult,
    ) -> VisualizationResult:

        original = raw.image.bgr

        height, width = original.shape[:2]

        overlay = original.copy()

        material_mask = np.zeros_like(original)

        occupancy = np.zeros(
            (height, width),
            dtype=np.uint16,
        )

        prediction = raw.prediction

        count = raw.detection_count

        rendered = 0

        if count > 0:

            if prediction.masks is None:

                raise VisualizationError(
                    "Missing segmentation masks."
                )

            if len(prediction.masks) != count:

                raise VisualizationError(
                    "Mask and detection count mismatch."
                )

            boxes = prediction.boxes

            masks = prediction.masks.data

            if tuple(masks.shape[-2:]) != (
                height,
                width,
            ):

                raise VisualizationError(
                    "Original-resolution masks required."
                )

            confidences = (
                boxes.conf.detach().cpu().numpy()
            )

            # Lower-confidence masks are drawn first.
            # Higher-confidence masks take visual priority.
            order = np.argsort(
                confidences,
                kind="stable",
            )

            accepted = []

            # ================================================
            # DRAW MATERIAL MASKS
            # ================================================

            for index in order:

                index = int(index)

                binary = (
                    masks[index]
                    .detach()
                    .cpu()
                    .numpy()
                    > 0.5
                )

                if not np.any(binary):

                    continue

                class_id = int(
                    boxes.cls[index].item()
                )

                if class_id not in self.classes:

                    raise VisualizationError(
                        "Unknown material class."
                    )

                material = self.classes[class_id]

                color = self.colors[material]

                occupancy[binary] += 1

                material_mask[binary] = color

                accepted.append(index)

                rendered += 1

            # Blend each covered pixel only once.
            if self.config["draw_masks"]:

                covered = occupancy > 0

                alpha = self.config["mask_alpha"]

                overlay[covered] = np.rint(
                    original[covered].astype(
                        np.float32
                    ) * (1 - alpha)
                    + material_mask[covered].astype(
                        np.float32
                    ) * alpha
                ).clip(0, 255).astype(np.uint8)

            # ================================================
            # DRAW CONTOURS, BOXES AND LABELS
            # ================================================

            for index in accepted:

                class_id = int(
                    boxes.cls[index].item()
                )

                material = self.classes[class_id]

                color = self.colors[material]

                confidence = float(
                    boxes.conf[index].item()
                )

                if self.config["draw_contours"]:

                    binary = np.ascontiguousarray(
                        masks[index]
                        .detach()
                        .cpu()
                        .numpy()
                        > 0.5,
                        dtype=np.uint8,
                    )

                    contours, _ = cv2.findContours(
                        binary,
                        cv2.RETR_LIST,
                        cv2.CHAIN_APPROX_SIMPLE,
                    )

                    cv2.drawContours(
                        overlay,
                        contours,
                        -1,
                        color,
                        self.config[
                            "contour_thickness"
                        ],
                        cv2.LINE_AA,
                    )

                coordinates = (
                    boxes.xyxy[index]
                    .detach()
                    .cpu()
                    .tolist()
                )

                x1, y1, x2, y2 = [
                    round(value)
                    for value in coordinates
                ]

                x1 = int(np.clip(x1, 0, width - 1))
                x2 = int(np.clip(x2, 0, width - 1))

                y1 = int(np.clip(y1, 0, height - 1))
                y2 = int(np.clip(y2, 0, height - 1))

                if self.config["draw_boxes"]:

                    cv2.rectangle(
                        overlay,
                        (x1, y1),
                        (x2, y2),
                        color,
                        self.config["box_thickness"],
                        cv2.LINE_AA,
                    )

                if self.config["draw_labels"]:

                    label = self.display_names[
                        material
                    ]

                    if self.config["draw_confidence"]:

                        label += (
                            f" {confidence:.0%}"
                        )

                    self._draw_label(
                        overlay,
                        label,
                        x1,
                        y1,
                        color,
                    )

        comparison = self._create_comparison(
            original,
            overlay,
        )

        return VisualizationResult(
            overlay=overlay,
            material_mask=material_mask,
            comparison=comparison,
            rendered_detections=rendered,
            overlapping_pixels=int(
                np.count_nonzero(
                    occupancy > 1
                )
            ),
        )

    # ========================================================
    # SAVE GENERATED VISUALIZATIONS
    # ========================================================

    def save(
        self,
        result: VisualizationResult,
        directory: str | Path,
        filename: str,
    ) -> dict:

        directory = Path(directory)

        directory.mkdir(
            parents=True,
            exist_ok=True,
        )

        stem = Path(filename).stem

        if not stem or stem in {".", ".."}:

            raise VisualizationError(
                "Invalid output filename."
            )

        outputs = {
            "overlay": (
                directory
                / f"{stem}_overlay.jpg"
            ),

            "material_mask": (
                directory
                / f"{stem}_mask.png"
            ),

            "comparison": (
                directory
                / f"{stem}_comparison.jpg"
            ),
        }

        for path in outputs.values():

            if path.exists():

                raise FileExistsError(path)

        images = {
            "overlay": result.overlay,
            "material_mask": result.material_mask,
            "comparison": result.comparison,
        }

        for name, path in outputs.items():

            parameters = (
                [
                    cv2.IMWRITE_JPEG_QUALITY,
                    self.config["jpeg_quality"],
                ]
                if path.suffix == ".jpg"
                else [
                    cv2.IMWRITE_PNG_COMPRESSION,
                    3,
                ]
            )

            success = cv2.imwrite(
                str(path),
                images[name],
                parameters,
            )

            if not success:

                raise VisualizationError(
                    f"Could not save image: {path.name}"
                )

        return {
            name: str(path)
            for name, path in outputs.items()
        }
