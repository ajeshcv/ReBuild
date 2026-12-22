
class ReBuildAIError(Exception):
    """Base exception for the ReBuild AI service."""

    code = "AI_SERVICE_ERROR"


class ImageValidationError(ReBuildAIError):
    """Base exception for invalid image inputs."""

    code = "INVALID_IMAGE"


class EmptyImageError(ImageValidationError):

    code = "EMPTY_IMAGE"


class ImageTooLargeError(ImageValidationError):

    code = "IMAGE_TOO_LARGE"


class UnsupportedImageFormatError(ImageValidationError):

    code = "UNSUPPORTED_IMAGE_FORMAT"


class InvalidImageDimensionsError(ImageValidationError):

    code = "INVALID_IMAGE_DIMENSIONS"


class ImageDecodeError(ImageValidationError):

    code = "IMAGE_DECODE_FAILED"


class ModelInferenceError(ReBuildAIError):

    code = "MODEL_INFERENCE_FAILED"


class PredictionProcessingError(ReBuildAIError):

    code = "PREDICTION_PROCESSING_FAILED"
