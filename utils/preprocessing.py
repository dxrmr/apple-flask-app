from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
from PIL import Image


def load_rgb_image(image_path: str | Path) -> Image.Image:
    """Load an image as RGB."""
    return Image.open(image_path).convert("RGB")


def preprocess_pil_image(
    image: Image.Image,
    image_size: Tuple[int, int],
    preprocess_mode: str = "rescale",
) -> np.ndarray:
    """Resize and preprocess a PIL image for model inference.

    Args:
        image: Source PIL image.
        image_size: Model input size as (width, height).
        preprocess_mode: One of rescale, none, efficientnet, mobilenet_v2, resnet50.

    Returns:
        A 4D numpy array with shape (1, height, width, 3).
    """
    image = image.convert("RGB").resize(image_size)
    image_array = np.asarray(image).astype("float32")

    mode = (preprocess_mode or "rescale").lower()

    if mode == "rescale":
        image_array = image_array / 255.0
    elif mode == "none":
        pass
    elif mode == "efficientnet":
        from tensorflow.keras.applications.efficientnet import preprocess_input

        image_array = preprocess_input(image_array)
    elif mode == "mobilenet_v2":
        from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

        image_array = preprocess_input(image_array)
    elif mode == "resnet50":
        from tensorflow.keras.applications.resnet50 import preprocess_input

        image_array = preprocess_input(image_array)
    else:
        raise ValueError(
            f"Unsupported PREPROCESS_MODE='{preprocess_mode}'. "
            "Use rescale, none, efficientnet, mobilenet_v2, or resnet50."
        )

    return np.expand_dims(image_array, axis=0)


def preprocess_image_path(
    image_path: str | Path,
    image_size: Tuple[int, int],
    preprocess_mode: str = "rescale",
) -> np.ndarray:
    image = load_rgb_image(image_path)
    return preprocess_pil_image(image, image_size, preprocess_mode)


def crop_region_around_point(
    image: Image.Image,
    normalized_x: float,
    normalized_y: float,
    crop_fraction: float = 0.35,
) -> Image.Image:
    """Crop a square region around a normalized point.

    normalized_x and normalized_y must be between 0 and 1.
    crop_fraction controls the crop size relative to the shorter image side.
    """
    image = image.convert("RGB")
    width, height = image.size

    x = int(max(0.0, min(1.0, normalized_x)) * width)
    y = int(max(0.0, min(1.0, normalized_y)) * height)

    crop_size = int(min(width, height) * crop_fraction)
    crop_size = max(32, crop_size)
    half = crop_size // 2

    left = max(0, x - half)
    top = max(0, y - half)
    right = min(width, x + half)
    bottom = min(height, y + half)

    # Keep the crop roughly square near image edges.
    if right - left < crop_size:
        if left == 0:
            right = min(width, crop_size)
        elif right == width:
            left = max(0, width - crop_size)

    if bottom - top < crop_size:
        if top == 0:
            bottom = min(height, crop_size)
        elif bottom == height:
            top = max(0, height - crop_size)

    return image.crop((left, top, right, bottom))
