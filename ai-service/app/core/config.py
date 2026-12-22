
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import yaml


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[3]

AI_SERVICE_ROOT = PROJECT_ROOT / "ai-service"

CONFIG_PATH = AI_SERVICE_ROOT / "configs/inference.yaml"


# ============================================================
# CONFIGURATION SCHEMAS
# ============================================================

@dataclass(frozen=True)
class ApplicationConfig:
    name: str
    version: str
    environment: str


@dataclass(frozen=True)
class RuntimeConfig:
    device: str
    allow_cpu_fallback: bool


@dataclass(frozen=True)
class MaterialModelConfig:
    enabled: bool
    name: str
    version: str
    architecture: str
    weights: Path
    class_mapping: Path
    expected_classes: int


@dataclass(frozen=True)
class MetalModelConfig:
    enabled: bool
    experimental: bool
    name: str
    weights: Path


@dataclass(frozen=True)
class InferenceConfig:
    image_size: int
    confidence_threshold: float
    iou_threshold: float
    max_detections: int
    retina_masks: bool


@dataclass(frozen=True)
class ImageConfig:
    max_upload_size_mb: int
    max_image_pixels: int
    allowed_formats: tuple[str, ...]


@dataclass(frozen=True)
class OutputConfig:
    include_bounding_boxes: bool
    include_segmentation_polygons: bool
    include_pixel_area: bool
    include_area_percentage: bool
    save_visualization: bool


@dataclass(frozen=True)
class Settings:
    application: ApplicationConfig
    runtime: RuntimeConfig
    material_model: MaterialModelConfig
    metal_model: MetalModelConfig
    inference: InferenceConfig
    image: ImageConfig
    output: OutputConfig
    log_level: str


# ============================================================
# UTILITIES
# ============================================================

def resolve_project_path(value: str) -> Path:
    path = Path(value)

    if not path.is_absolute():
        path = PROJECT_ROOT / path

    path = path.resolve()

    if not path.is_relative_to(PROJECT_ROOT):
        raise ValueError(
            f"Path is outside project directory: {path}"
        )

    return path


# ============================================================
# CONFIGURATION VALIDATION
# ============================================================

def validate_settings(settings: Settings) -> None:

    if settings.runtime.device not in {
        "auto", "cpu", "cuda", "cuda:0"
    }:
        raise ValueError("Unsupported runtime device.")

    if not settings.material_model.enabled:
        raise ValueError(
            "Primary material model must be enabled."
        )

    if not settings.material_model.weights.is_file():
        raise FileNotFoundError(
            settings.material_model.weights
        )

    if not settings.material_model.class_mapping.is_file():
        raise FileNotFoundError(
            settings.material_model.class_mapping
        )

    if settings.material_model.expected_classes <= 0:
        raise ValueError("Invalid expected class count.")

    if settings.metal_model.enabled:
        raise ValueError(
            "Metal inference is not implemented in "
            "the current application version."
        )

    inference = settings.inference

    if (
        inference.image_size < 32
        or inference.image_size % 32 != 0
    ):
        raise ValueError(
            "Image size must be a positive multiple of 32."
        )

    if not 0 < inference.confidence_threshold <= 1:
        raise ValueError("Invalid confidence threshold.")

    if not 0 < inference.iou_threshold <= 1:
        raise ValueError("Invalid IoU threshold.")

    if inference.max_detections <= 0:
        raise ValueError("Invalid maximum detections.")

    if settings.image.max_upload_size_mb <= 0:
        raise ValueError("Invalid upload size limit.")

    if settings.image.max_image_pixels <= 0:
        raise ValueError("Invalid image pixel limit.")

    if not settings.image.allowed_formats:
        raise ValueError("No image formats configured.")

    if settings.log_level not in {
        "DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"
    }:
        raise ValueError("Invalid logging level.")


# ============================================================
# CONFIGURATION LOADER
# ============================================================

@lru_cache(maxsize=1)
def get_settings() -> Settings:

    if not CONFIG_PATH.is_file():
        raise FileNotFoundError(CONFIG_PATH)

    with CONFIG_PATH.open(
        "r", encoding="utf-8"
    ) as file:

        raw = yaml.safe_load(file)

    if not isinstance(raw, dict):
        raise ValueError(
            "Invalid inference configuration."
        )

    material = raw["models"]["material"]
    metal = raw["models"]["metal"]

    settings = Settings(
        application=ApplicationConfig(
            **raw["application"]
        ),

        runtime=RuntimeConfig(
            **raw["runtime"]
        ),

        material_model=MaterialModelConfig(
            enabled=material["enabled"],
            name=material["name"],
            version=material["version"],
            architecture=material["architecture"],
            weights=resolve_project_path(
                material["weights"]
            ),
            class_mapping=resolve_project_path(
                material["class_mapping"]
            ),
            expected_classes=material["expected_classes"],
        ),

        metal_model=MetalModelConfig(
            enabled=metal["enabled"],
            experimental=metal["experimental"],
            name=metal["name"],
            weights=resolve_project_path(
                metal["weights"]
            ),
        ),

        inference=InferenceConfig(
            **raw["inference"]
        ),

        image=ImageConfig(
            max_upload_size_mb=(
                raw["image"]["max_upload_size_mb"]
            ),
            max_image_pixels=(
                raw["image"]["max_image_pixels"]
            ),
            allowed_formats=tuple(
                raw["image"]["allowed_formats"]
            ),
        ),

        output=OutputConfig(
            **raw["output"]
        ),

        log_level=raw["logging"]["level"],
    )

    validate_settings(settings)

    return settings


# ============================================================
# MATERIAL CLASS MAPPING
# ============================================================

def load_material_classes() -> dict[int, str]:

    settings = get_settings()

    with settings.material_model.class_mapping.open(
        "r", encoding="utf-8"
    ) as file:

        raw = yaml.safe_load(file)

    if not isinstance(raw.get("names"), dict):
        raise ValueError("Invalid material class mapping.")

    names = {
        int(key): str(value)
        for key, value in raw["names"].items()
    }

    expected = settings.material_model.expected_classes

    if set(names) != set(range(expected)):
        raise ValueError(
            "Material class IDs are not contiguous."
        )

    if len(set(names.values())) != expected:
        raise ValueError("Duplicate material class names.")

    if any(not name.strip() for name in names.values()):
        raise ValueError("Empty material class name.")

    return names
