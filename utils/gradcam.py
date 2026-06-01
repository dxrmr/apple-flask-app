from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import tensorflow as tf
from PIL import Image
from tensorflow import keras

from .preprocessing import preprocess_image_path


def _output_shape_has_4_dimensions(layer) -> bool:
    try:
        output_shape = layer.output_shape
    except Exception:
        try:
            output_shape = layer.output.shape
        except Exception:
            return False

    if isinstance(output_shape, list):
        output_shape = output_shape[0]

    try:
        return len(output_shape) == 4
    except Exception:
        return False


def find_base_cnn_layer(model):
    """Find the nested EfficientNetB0 or MobileNetV2 base model.

    This mirrors the notebook logic and avoids graph-disconnected errors for
    nested application models.
    """
    for layer in model.layers:
        if isinstance(layer, keras.Model):
            layer_name = layer.name.lower()

            if "augmentation" in layer_name:
                continue

            if _output_shape_has_4_dimensions(layer):
                return layer

    raise ValueError(
        "Could not find the nested base CNN. Expected EfficientNetB0 or MobileNetV2 inside the model."
    )


def get_connected_base_output(model, base_cnn):
    """Get the base CNN output tensor connected to the outer apple model graph."""
    candidates = []

    try:
        for node_idx in range(len(base_cnn._inbound_nodes)):
            try:
                candidates.append(base_cnn.get_output_at(node_idx))
            except Exception:
                pass
    except Exception:
        pass

    try:
        candidates.append(base_cnn.get_output_at(-1))
    except Exception:
        pass

    try:
        candidates.append(base_cnn.output)
    except Exception:
        pass

    seen = set()
    unique_candidates = []
    for candidate in candidates:
        if id(candidate) not in seen:
            unique_candidates.append(candidate)
            seen.add(id(candidate))

    for candidate in reversed(unique_candidates):
        try:
            keras.Model(inputs=model.inputs, outputs=[candidate, model.output])
            return candidate
        except Exception:
            continue

    raise ValueError("Could not find a base CNN output connected to the outer model graph.")


def normalize_heatmap(heatmap: np.ndarray) -> np.ndarray:
    heatmap = np.maximum(heatmap, 0)
    max_value = np.max(heatmap)

    if max_value <= 1e-8:
        return np.zeros_like(heatmap, dtype="float32")

    return (heatmap / max_value).astype("float32")


def _score_for_class(predictions, class_index: int):
    """Get a differentiable class score for binary sigmoid or softmax outputs."""
    output_shape = predictions.shape

    if output_shape.rank is not None and output_shape[-1] == 1:
        sigmoid_score = predictions[:, 0]
        if class_index == 0:
            return 1.0 - sigmoid_score
        return sigmoid_score

    return predictions[:, class_index]


def make_gradcam_heatmap(
    model,
    image_path: str | Path,
    image_size: Tuple[int, int],
    preprocess_mode: str,
    class_index: int,
    layer_name: Optional[str] = None,
) -> np.ndarray:
    """Create a Grad-CAM heatmap for the notebook-style nested Keras models."""
    model_input = preprocess_image_path(image_path, image_size, preprocess_mode)

    if layer_name:
        try:
            target_layer = model.get_layer(layer_name)
            grad_model = keras.Model(inputs=model.inputs, outputs=[target_layer.output, model.output])
        except Exception as error:
            raise ValueError(f"Could not use Grad-CAM layer '{layer_name}': {error}") from error
    else:
        base_cnn = find_base_cnn_layer(model)
        base_cnn_outer_output = get_connected_base_output(model, base_cnn)
        grad_model = keras.Model(inputs=model.inputs, outputs=[base_cnn_outer_output, model.output])

    model_input = tf.cast(model_input, tf.float32)

    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(model_input, training=False)
        class_score = _score_for_class(predictions, class_index)

    grads = tape.gradient(class_score, conv_outputs)

    if grads is None:
        raise ValueError("Gradients are None. The base CNN output may not be connected to the prediction.")

    conv_outputs = conv_outputs[0]
    grads = grads[0]

    pooled_grads = tf.reduce_mean(grads, axis=(0, 1))
    heatmap = tf.reduce_sum(conv_outputs * pooled_grads, axis=-1)

    heatmap = normalize_heatmap(heatmap.numpy())

    img_h = int(model_input.shape[1])
    img_w = int(model_input.shape[2])

    heatmap = (
        tf.image.resize(
            heatmap[..., np.newaxis],
            size=(img_h, img_w),
            method="bilinear",
        )
        .numpy()
        .squeeze()
    )

    return normalize_heatmap(heatmap)


def save_gradcam_overlay(
    image_path: str | Path,
    heatmap: np.ndarray,
    output_path: str | Path,
    alpha: float = 0.45,
) -> Path:
    """Save a simple red-yellow Grad-CAM overlay without OpenCV or matplotlib."""
    image = Image.open(image_path).convert("RGB")
    width, height = image.size

    heatmap_image = Image.fromarray(np.uint8(255 * heatmap)).resize((width, height), Image.Resampling.BILINEAR)
    heatmap_array = np.asarray(heatmap_image).astype("float32") / 255.0

    red = np.full_like(heatmap_array, 255)
    green = np.uint8(255 * (1.0 - heatmap_array))
    blue = np.zeros_like(green)
    alpha_channel = np.uint8(255 * alpha * heatmap_array)

    color_heatmap = np.stack([red.astype("uint8"), green, blue.astype("uint8"), alpha_channel], axis=-1)
    overlay = Image.fromarray(color_heatmap, mode="RGBA")

    base = image.convert("RGBA")
    composed = Image.alpha_composite(base, overlay).convert("RGB")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    composed.save(output_path)
    return output_path


def generate_gradcam_overlay(
    model,
    image_path: str | Path,
    output_path: str | Path,
    image_size: Tuple[int, int],
    preprocess_mode: str,
    class_index: int,
    layer_name: Optional[str] = None,
) -> Path:
    heatmap = make_gradcam_heatmap(
        model=model,
        image_path=image_path,
        image_size=image_size,
        preprocess_mode=preprocess_mode,
        class_index=class_index,
        layer_name=layer_name,
    )
    return save_gradcam_overlay(image_path, heatmap, output_path)
