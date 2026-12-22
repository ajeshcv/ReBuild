
import io
import sys
import json
import time
import hashlib

from pathlib import Path

import numpy as np

from PIL import Image


AI_SERVICE_ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(AI_SERVICE_ROOT))


from app.services.image_processor import ImageProcessor

from app.core.exceptions import (
    EmptyImageError,
    ImageTooLargeError,
    UnsupportedImageFormatError,
    InvalidImageDimensionsError,
    ImageDecodeError,
)


def create_image_bytes(
    size=(320, 240),
    mode="RGB",
    color=(255, 0, 0),
    image_format="PNG",
    **save_options,
):

    image = Image.new(mode, size, color)

    buffer = io.BytesIO()

    image.save(
        buffer,
        format=image_format,
        **save_options,
    )

    return buffer.getvalue()


def expect_error(
    name,
    expected_exception,
    operation,
):

    try:

        operation()

    except expected_exception as error:

        print(f"[PASS] {name}")
        print(f"       Error code: {error.code}")

        return

    raise AssertionError(
        f"{name}: expected "
        f"{expected_exception.__name__}"
    )


def main():

    start = time.perf_counter()

    processor = ImageProcessor()

    print("=" * 70)
    print("ReBuild - Image Processor Test")
    print("=" * 70)

    passed = 0

    # ========================================================
    # TEST 1: VALID PNG
    # ========================================================

    data = create_image_bytes()

    result = processor.from_bytes(
        data,
        filename="sample.png",
    )

    assert result.width == 320
    assert result.height == 240
    assert result.image_format == "PNG"
    assert result.rgb.shape == (240, 320, 3)
    assert result.bgr.shape == (240, 320, 3)
    assert result.rgb.dtype == np.uint8

    print("\n[PASS] Valid PNG image")

    passed += 1

    # ========================================================
    # TEST 2: COLOUR CHANNEL ORDER
    # ========================================================

    assert result.rgb[0, 0].tolist() == [255, 0, 0]
    assert result.bgr[0, 0].tolist() == [0, 0, 255]
    assert result.bgr.flags.c_contiguous

    print("[PASS] RGB/BGR conversion")

    passed += 1

    # ========================================================
    # TEST 3: CHECKSUM
    # ========================================================

    assert result.sha256 == (
        hashlib.sha256(data).hexdigest()
    )

    print("[PASS] Image SHA-256 verification")

    passed += 1

    # ========================================================
    # TEST 4: VALID JPEG
    # ========================================================

    jpeg = create_image_bytes(
        image_format="JPEG"
    )

    result = processor.from_bytes(jpeg)

    assert result.image_format == "JPEG"

    print("[PASS] Valid JPEG image")

    passed += 1

    # ========================================================
    # TEST 5: VALID WEBP
    # ========================================================

    webp = create_image_bytes(
        image_format="WEBP"
    )

    result = processor.from_bytes(webp)

    assert result.image_format == "WEBP"

    print("[PASS] Valid WEBP image")

    passed += 1

    # ========================================================
    # TEST 6: GRAYSCALE IMAGE
    # ========================================================

    grayscale = create_image_bytes(
        mode="L",
        color=128,
    )

    result = processor.from_bytes(grayscale)

    assert result.original_mode == "L"
    assert result.rgb.shape == (240, 320, 3)
    assert result.rgb[0, 0].tolist() == [
        128, 128, 128
    ]

    print("[PASS] Grayscale conversion")

    passed += 1

    # ========================================================
    # TEST 7: TRANSPARENT PNG
    # ========================================================

    transparent = create_image_bytes(
        mode="RGBA",
        color=(255, 0, 0, 0),
    )

    result = processor.from_bytes(transparent)

    assert result.original_mode == "RGBA"
    assert result.rgb[0, 0].tolist() == [
        255, 255, 255
    ]

    print("[PASS] Transparent image compositing")

    passed += 1

    # ========================================================
    # TEST 8: EXIF ORIENTATION
    # ========================================================

    exif = Image.Exif()
    exif[274] = 6

    rotated = create_image_bytes(
        size=(320, 240),
        image_format="JPEG",
        exif=exif,
    )

    result = processor.from_bytes(rotated)

    assert result.original_width == 320
    assert result.original_height == 240

    assert result.width == 240
    assert result.height == 320

    assert result.exif_orientation == 6
    assert result.orientation_corrected is True

    print("[PASS] EXIF orientation correction")

    passed += 1

    # ========================================================
    # TEST 9: EMPTY INPUT
    # ========================================================

    expect_error(
        "Empty image rejection",
        EmptyImageError,
        lambda: processor.from_bytes(b""),
    )

    passed += 1

    # ========================================================
    # TEST 10: CORRUPTED INPUT
    # ========================================================

    expect_error(
        "Invalid image rejection",
        ImageDecodeError,
        lambda: processor.from_bytes(
            b"this is not an image"
        ),
    )

    passed += 1

    # ========================================================
    # TEST 11: UNSUPPORTED FORMAT
    # ========================================================

    bmp = create_image_bytes(
        image_format="BMP"
    )

    expect_error(
        "Unsupported format rejection",
        UnsupportedImageFormatError,
        lambda: processor.from_bytes(bmp),
    )

    passed += 1

    # ========================================================
    # TEST 12: OVERSIZED UPLOAD
    # ========================================================

    oversized = b"x" * (
        processor.max_bytes + 1
    )

    expect_error(
        "Upload size limit",
        ImageTooLargeError,
        lambda: processor.from_bytes(oversized),
    )

    del oversized

    passed += 1

    # ========================================================
    # TEST 13: DIMENSION LIMIT
    # ========================================================

    expect_error(
        "Image pixel limit",
        InvalidImageDimensionsError,
        lambda: processor._validate_dimensions(
            processor.settings.max_image_pixels + 1,
            1,
        ),
    )

    passed += 1

    # ========================================================
    # TEST 14: ANIMATED IMAGE
    # ========================================================

    frame1 = Image.new(
        "RGB", (32, 32), "red"
    )

    frame2 = Image.new(
        "RGB", (32, 32), "blue"
    )

    buffer = io.BytesIO()

    frame1.save(
        buffer,
        format="PNG",
        save_all=True,
        append_images=[frame2],
        duration=100,
        loop=0,
    )

    expect_error(
        "Animated image rejection",
        UnsupportedImageFormatError,
        lambda: processor.from_bytes(
            buffer.getvalue()
        ),
    )

    passed += 1

    # ========================================================
    # TEST 15: FILE PATH INPUT
    # ========================================================

    sample_path = AI_SERVICE_ROOT / "bus.jpg"

    if not sample_path.is_file():

        raise FileNotFoundError(sample_path)

    result = processor.from_path(sample_path)

    assert result.width > 0
    assert result.height > 0
    assert result.filename == "bus.jpg"

    assert result.rgb.shape == (
        result.height,
        result.width,
        3,
    )

    print("[PASS] Local image loading")

    passed += 1

    print("\nSAMPLE IMAGE METADATA")
    print("-" * 70)

    print(
        json.dumps(
            result.metadata(),
            indent=4,
        )
    )

    print("\n" + "=" * 70)
    print("IMAGE PROCESSOR TEST SUMMARY")
    print("=" * 70)

    print(f"Tests passed: {passed}/15")
    print("Image validation: PASSED")
    print("Image decoding: PASSED")
    print("Colour conversion: PASSED")
    print("Orientation correction: PASSED")
    print("Resource limit checks: PASSED")
    print("Original image modified: NO")
    print("Model training performed: NO")
    print("Model inference performed: NO")

    print(
        f"Execution time: "
        f"{time.perf_counter() - start:.2f}s"
    )

    print("=" * 70)
    print("IMAGE PROCESSOR TEST COMPLETED")
    print("=" * 70)


if __name__ == "__main__":
    main()
