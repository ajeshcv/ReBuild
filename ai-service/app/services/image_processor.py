
import hashlib
import io
import warnings

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from PIL import (
    Image,
    ImageOps,
    UnidentifiedImageError,
)

from app.core.config import get_settings

from app.core.exceptions import (
    EmptyImageError,
    ImageTooLargeError,
    UnsupportedImageFormatError,
    InvalidImageDimensionsError,
    ImageDecodeError,
    ImageValidationError,
)


# ============================================================
# PROCESSED IMAGE
# ============================================================

@dataclass(frozen=True)
class ProcessedImage:

    rgb: np.ndarray
    bgr: np.ndarray

    width: int
    height: int

    original_width: int
    original_height: int

    image_format: str
    original_mode: str

    file_size_bytes: int
    sha256: str

    exif_orientation: int
    orientation_corrected: bool

    filename: str | None = None

    @property
    def total_pixels(self) -> int:

        return self.width * self.height

    def metadata(self) -> dict:

        return {
            "filename": self.filename,
            "width": self.width,
            "height": self.height,
            "original_width": self.original_width,
            "original_height": self.original_height,
            "format": self.image_format,
            "original_mode": self.original_mode,
            "file_size_bytes": self.file_size_bytes,
            "total_pixels": self.total_pixels,
            "sha256": self.sha256,
            "exif_orientation": self.exif_orientation,
            "orientation_corrected": (
                self.orientation_corrected
            ),
        }


# ============================================================
# IMAGE PROCESSOR
# ============================================================

class ImageProcessor:

    def __init__(self):

        self.settings = get_settings().image

        self.max_bytes = (
            self.settings.max_upload_size_mb
            * 1024
            * 1024
        )

        self.allowed_formats = {
            value.upper()
            for value in self.settings.allowed_formats
        }

    # ========================================================
    # VALIDATE INPUT SIZE
    # ========================================================

    def _validate_size(self, size: int) -> None:

        if size == 0:
            raise EmptyImageError(
                "The image is empty."
            )

        if size > self.max_bytes:
            raise ImageTooLargeError(
                f"Image exceeds the maximum upload "
                f"size of "
                f"{self.settings.max_upload_size_mb} MB."
            )

    # ========================================================
    # VALIDATE IMAGE DIMENSIONS
    # ========================================================

    def _validate_dimensions(
        self,
        width: int,
        height: int,
    ) -> None:

        if width <= 0 or height <= 0:
            raise InvalidImageDimensionsError(
                "Image dimensions must be positive."
            )

        if width * height > self.settings.max_image_pixels:

            raise InvalidImageDimensionsError(
                f"Image exceeds the maximum limit of "
                f"{self.settings.max_image_pixels:,} pixels."
            )

    # ========================================================
    # LOAD FROM FILE PATH
    # ========================================================

    def from_path(
        self,
        path: str | Path,
    ) -> ProcessedImage:

        path = Path(path)

        if not path.is_file():
            raise FileNotFoundError(path)

        self._validate_size(path.stat().st_size)

        # Bounded read protects against unexpectedly
        # large files and changes after stat().
        with path.open("rb") as file:

            data = file.read(self.max_bytes + 1)

        return self.from_bytes(
            data,
            filename=path.name,
        )

    # ========================================================
    # LOAD FROM UPLOADED BYTES
    # ========================================================

    def from_bytes(
        self,
        data: bytes,
        filename: str | None = None,
    ) -> ProcessedImage:

        if not isinstance(data, bytes):
            raise TypeError(
                "Image input must be bytes."
            )

        self._validate_size(len(data))

        digest = hashlib.sha256(data).hexdigest()

        if filename is not None:

            filename = (
                filename.replace("\\", "/")
                .rsplit("/", 1)[-1]
            )

        try:

            with warnings.catch_warnings():

                warnings.simplefilter(
                    "error",
                    Image.DecompressionBombWarning,
                )

                # First pass: inspect and verify.
                with Image.open(
                    io.BytesIO(data)
                ) as image:

                    image_format = (
                        image.format or ""
                    ).upper()

                    if image_format not in self.allowed_formats:

                        raise UnsupportedImageFormatError(
                            f"Unsupported image format: "
                            f"{image_format or 'unknown'}"
                        )

                    self._validate_dimensions(
                        image.width,
                        image.height,
                    )

                    if getattr(image, "n_frames", 1) != 1:

                        raise UnsupportedImageFormatError(
                            "Animated or multi-frame "
                            "images are not supported."
                        )

                    image.verify()

                # Second pass: decode image pixels.
                with Image.open(
                    io.BytesIO(data)
                ) as image:

                    original_width = image.width
                    original_height = image.height
                    original_mode = image.mode

                    orientation = image.getexif().get(
                        274, 1
                    )

                    if orientation not in range(1, 9):
                        orientation = 1

                    image.load()

                    corrected = ImageOps.exif_transpose(
                        image
                    )

                    self._validate_dimensions(
                        corrected.width,
                        corrected.height,
                    )

                    # Composite transparent images onto
                    # a white background.
                    if (
                        "A" in corrected.getbands()
                        or "transparency" in corrected.info
                    ):

                        rgba = corrected.convert("RGBA")

                        background = Image.new(
                            "RGBA",
                            rgba.size,
                            (255, 255, 255, 255),
                        )

                        rgb_image = Image.alpha_composite(
                            background,
                            rgba,
                        ).convert("RGB")

                    else:

                        rgb_image = corrected.convert("RGB")

                    rgb = np.array(
                        rgb_image,
                        dtype=np.uint8,
                        copy=True,
                    )

                    width = rgb_image.width
                    height = rgb_image.height

        except ImageValidationError:

            raise

        except (
            Image.DecompressionBombError,
            Image.DecompressionBombWarning,
        ) as error:

            raise InvalidImageDimensionsError(
                "Image exceeds safe decoding limits."
            ) from error

        except (
            UnidentifiedImageError,
            OSError,
            SyntaxError,
            ValueError,
        ) as error:

            raise ImageDecodeError(
                "The image could not be decoded."
            ) from error

        # Ultralytics expects BGR for NumPy image inputs.
        bgr = np.ascontiguousarray(
            rgb[:, :, ::-1]
        )

        if rgb.shape != (height, width, 3):

            raise ImageDecodeError(
                "Unexpected decoded image shape."
            )

        return ProcessedImage(
            rgb=rgb,
            bgr=bgr,
            width=width,
            height=height,
            original_width=original_width,
            original_height=original_height,
            image_format=image_format,
            original_mode=original_mode,
            file_size_bytes=len(data),
            sha256=digest,
            exif_orientation=int(orientation),
            orientation_corrected=orientation != 1,
            filename=filename,
        )
