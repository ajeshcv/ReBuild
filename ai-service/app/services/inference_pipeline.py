
import logging
import time

from dataclasses import dataclass
from pathlib import Path

from app.core.config import get_settings

from app.core.exceptions import ReBuildAIError

from app.schemas.prediction import (
    MaterialDetectionResponse,
)

from app.services.material_detector import (
    MaterialDetector,
    RawMaterialResult,
)

from app.services.prediction_processor import (
    PredictionProcessor,
)

from app.services.visualization_service import (
    VisualizationService,
    VisualizationResult,
)


logger = logging.getLogger(__name__)


# ============================================================
# PIPELINE ERROR
# ============================================================

class InferencePipelineError(ReBuildAIError):

    code = "INFERENCE_PIPELINE_FAILED"


# ============================================================
# PIPELINE PERFORMANCE
# ============================================================

@dataclass(frozen=True)
class PipelinePerformance:

    detection_ms: float

    prediction_processing_ms: float

    visualization_ms: float

    visualization_saving_ms: float

    total_ms: float

    def to_dict(self) -> dict:

        return {
            "detection_ms": round(
                self.detection_ms, 3
            ),
            "prediction_processing_ms": round(
                self.prediction_processing_ms, 3
            ),
            "visualization_ms": round(
                self.visualization_ms, 3
            ),
            "visualization_saving_ms": round(
                self.visualization_saving_ms, 3
            ),
            "total_ms": round(
                self.total_ms, 3
            ),
        }


# ============================================================
# UNIFIED PIPELINE RESULT
# ============================================================

@dataclass(frozen=True)
class PipelineResult:

    response: MaterialDetectionResponse

    performance: PipelinePerformance

    visualization: VisualizationResult | None = None

    visualization_paths: dict[str, str] | None = None

    @property
    def request_id(self):

        return self.response.request_id

    @property
    def detection_count(self) -> int:

        return self.response.summary.total_detections

    @property
    def has_detections(self) -> bool:

        return self.detection_count > 0

    def to_dict(self) -> dict:

        return {
            "response": self.response.model_dump(
                mode="json"
            ),

            "pipeline_performance": (
                self.performance.to_dict()
            ),

            "visualization": {
                "generated": (
                    self.visualization is not None
                ),

                "saved": (
                    self.visualization_paths is not None
                ),

                "paths": self.visualization_paths,

                "rendered_detections": (
                    self.visualization.rendered_detections
                    if self.visualization is not None
                    else None
                ),

                "overlapping_pixels": (
                    self.visualization.overlapping_pixels
                    if self.visualization is not None
                    else None
                ),
            },
        }


# ============================================================
# INFERENCE PIPELINE
# ============================================================

class InferencePipeline:

    def __init__(self):

        self.settings = get_settings()

        self.detector = MaterialDetector()

        self.prediction_processor = (
            PredictionProcessor()
        )

    # ========================================================
    # VALIDATE PIPELINE OPTIONS
    # ========================================================

    @staticmethod
    def _validate_options(
        generate_visualization,
        save_visualization,
        output_directory,
    ):

        if save_visualization:

            if not generate_visualization:

                raise InferencePipelineError(
                    "Saving requires visualization generation."
                )

            if output_directory is None:

                raise InferencePipelineError(
                    "An output directory is required."
                )

    # ========================================================
    # PROCESS RAW INFERENCE RESULT
    # ========================================================

    def _complete_analysis(
        self,
        raw: RawMaterialResult,
        start_time: float,
        generate_visualization: bool,
        save_visualization: bool,
        output_directory: str | Path | None,
    ) -> PipelineResult:

        visualization = None

        visualization_paths = None

        visualization_ms = 0.0

        saving_ms = 0.0

        try:

            # Process the existing predictions.
            # No additional model inference.

            processing_start = time.perf_counter()

            response = (
                self.prediction_processor.process(raw)
            )

            processing_ms = (
                time.perf_counter()
                - processing_start
            ) * 1000

            # Validate request identity.

            if response.request_id != raw.request_id:

                raise InferencePipelineError(
                    "Pipeline request ID mismatch."
                )

            if response.summary.total_detections > (
                raw.detection_count
            ):

                raise InferencePipelineError(
                    "Processed detection count exceeds "
                    "raw detection count."
                )

            # Optional visualization.

            if generate_visualization:

                visualization_start = (
                    time.perf_counter()
                )

                service = VisualizationService()

                visualization = service.render(raw)

                visualization_ms = (
                    time.perf_counter()
                    - visualization_start
                ) * 1000

                if visualization.rendered_detections != (
                    response.summary.total_detections
                ):

                    raise InferencePipelineError(
                        "Visualization and response "
                        "detection counts differ."
                    )

                # Optional disk storage.

                if save_visualization:

                    saving_start = time.perf_counter()

                    request_directory = (
                        Path(output_directory)
                        / str(raw.request_id)
                    )

                    visualization_paths = service.save(
                        result=visualization,
                        directory=request_directory,
                        filename="prediction",
                    )

                    saving_ms = (
                        time.perf_counter()
                        - saving_start
                    ) * 1000

            performance = PipelinePerformance(
                detection_ms=raw.total_processing_ms,

                prediction_processing_ms=processing_ms,

                visualization_ms=visualization_ms,

                visualization_saving_ms=saving_ms,

                total_ms=(
                    time.perf_counter() - start_time
                ) * 1000,
            )

            result = PipelineResult(
                response=response,
                performance=performance,
                visualization=visualization,
                visualization_paths=visualization_paths,
            )

            logger.info(
                "Pipeline completed: %s | "
                "detections=%s | total=%.2fms",
                result.request_id,
                result.detection_count,
                performance.total_ms,
            )

            return result

        except ReBuildAIError:

            raise

        except Exception as error:

            logger.exception(
                "Pipeline failed: %s",
                raw.request_id,
            )

            raise InferencePipelineError(
                "Material analysis could not be completed."
            ) from error

    # ========================================================
    # ANALYZE LOCAL IMAGE
    # ========================================================

    def analyze_path(
        self,
        path: str | Path,
        *,
        generate_visualization: bool = False,
        save_visualization: bool = False,
        output_directory: str | Path | None = None,
    ) -> PipelineResult:

        self._validate_options(
            generate_visualization,
            save_visualization,
            output_directory,
        )

        start = time.perf_counter()

        raw = self.detector.detect_from_path(path)

        return self._complete_analysis(
            raw=raw,
            start_time=start,
            generate_visualization=generate_visualization,
            save_visualization=save_visualization,
            output_directory=output_directory,
        )

    # ========================================================
    # ANALYZE UPLOADED IMAGE
    # ========================================================

    def analyze_bytes(
        self,
        data: bytes,
        filename: str | None = None,
        *,
        generate_visualization: bool = False,
        save_visualization: bool = False,
        output_directory: str | Path | None = None,
    ) -> PipelineResult:

        self._validate_options(
            generate_visualization,
            save_visualization,
            output_directory,
        )

        start = time.perf_counter()

        raw = self.detector.detect_from_bytes(
            data,
            filename=filename,
        )

        return self._complete_analysis(
            raw=raw,
            start_time=start,
            generate_visualization=generate_visualization,
            save_visualization=save_visualization,
            output_directory=output_directory,
        )
