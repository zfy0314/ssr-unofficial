import math
from typing import Iterable
from PIL import Image

IMAGE_FACTOR = 32
MIN_PIXELS = 65536
MAX_PIXELS = 8294400
MIN_CROP_SIDE = 28

def _round_by_factor(value: float, factor: int) -> int:
    return round(value / factor) * factor


def _ceil_by_factor(value: float, factor: int) -> int:
    return math.ceil(value / factor) * factor


def _floor_by_factor(value: float, factor: int) -> int:
    return math.floor(value / factor) * factor


def smart_resize(
    height: int,
    width: int,
    *,
    factor: int = IMAGE_FACTOR,
    min_pixels: int = MIN_PIXELS,
    max_pixels: int = MAX_PIXELS,
    truncate_before_rounding: bool = True,
) -> tuple[int, int]:
    """MARS/Qwen smart resize with a factor-32 output grid."""
    if height <= 0 or width <= 0:
        raise ValueError(f"invalid image dimensions: {width}x{height}")
    if max(height, width) / min(height, width) > 200:
        raise ValueError(f"image aspect ratio exceeds 200: {width}x{height}")
    quantize = int if truncate_before_rounding else float
    resized_h = max(factor, _round_by_factor(height, factor))
    resized_w = max(factor, _round_by_factor(width, factor))
    if resized_h * resized_w > max_pixels:
        beta = math.sqrt(height * width / max_pixels)
        resized_h = _floor_by_factor(quantize(height / beta), factor)
        resized_w = _floor_by_factor(quantize(width / beta), factor)
    elif resized_h * resized_w < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        resized_h = _ceil_by_factor(quantize(height * beta), factor)
        resized_w = _ceil_by_factor(quantize(width * beta), factor)
    return resized_h, resized_w


def process_mars_image(image: Image.Image) -> Image.Image:
    image = image.convert("RGB")
    resized_h, resized_w = smart_resize(image.height, image.width)
    if image.size != (resized_w, resized_h):
        image = image.resize((resized_w, resized_h), Image.Resampling.BICUBIC)
    return image


def crop_normalized(image: Image.Image, bbox: Iterable[float]) -> tuple[Image.Image, list[int]]:
    values = [float(value) for value in bbox]
    if len(values) != 4 or not all(math.isfinite(value) for value in values):
        raise ValueError(f"invalid zoom bbox: {values}")
    x1, y1, x2, y2 = [min(1000.0, max(0.0, value)) / 1000.0 for value in values]
    pixel_box = [int(x1 * image.width), int(y1 * image.height), int(x2 * image.width), int(y2 * image.height)]
    if pixel_box[2] <= pixel_box[0] or pixel_box[3] <= pixel_box[1]:
        raise ValueError(f"empty zoom bbox after clamping: {values} -> {pixel_box}")
    cropped = image.convert("RGB").crop(tuple(pixel_box))
    if cropped.width < MIN_CROP_SIDE or cropped.height < MIN_CROP_SIDE:
        cropped = cropped.resize(
            (max(MIN_CROP_SIDE, cropped.width), max(MIN_CROP_SIDE, cropped.height)),
            Image.Resampling.LANCZOS,
        )
    return cropped, pixel_box
