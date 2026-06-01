from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import numpy as np
from PIL import Image

from .preprocessing import preprocess_pil_image


@dataclass
class PredictionResult:
    label: str
    confidence: float
    class_index: int
    probabilities: list[dict]


def _to_probabilities(raw_prediction: np.ndarray, class_names: List[str]) -> Tuple[int, float, list[dict]]:
    """Convert model output to class index, confidence, and display probabilities.

    Supports:
      - binary sigmoid output with shape (1,) or scalar
      - softmax output with shape (num_classes,)
    """
    prediction = np.asarray(raw_prediction).squeeze()

    if prediction.ndim == 0 or prediction.size == 1:
        # Binary sigmoid assumption: output is probability of class index 1.
        positive_probability = float(prediction.reshape(-1)[0])
        positive_probability = max(0.0, min(1.0, positive_probability))

        negative_probability = 1.0 - positive_probability
        probabilities_array = np.array([negative_probability, positive_probability], dtype="float32")

        if len(class_names) < 2:
            class_names = ["fresh", "rotten"]
    else:
        probabilities_array = prediction.astype("float32")

        # If values do not look normalized, apply softmax.
        if np.any(probabilities_array < 0) or not np.isclose(float(np.sum(probabilities_array)), 1.0, atol=1e-3):
            exp_values = np.exp(probabilities_array - np.max(probabilities_array))
            probabilities_array = exp_values / np.sum(exp_values)

    class_index = int(np.argmax(probabilities_array))
    confidence = float(probabilities_array[class_index])

    probabilities = []
    for index, probability in enumerate(probabilities_array):
        label = class_names[index] if index < len(class_names) else f"class_{index}"
        probabilities.append(
            {
                "label": label,
                "probability": float(probability),
                "percent": round(float(probability) * 100, 2),
            }
        )

    return class_index, confidence, probabilities


def predict_pil_image(
    model,
    image: Image.Image,
    class_names: List[str],
    image_size: Tuple[int, int],
    preprocess_mode: str,
) -> PredictionResult:
    model_input = preprocess_pil_image(image, image_size, preprocess_mode)
    raw_prediction = model.predict(model_input, verbose=0)[0]

    class_index, confidence, probabilities = _to_probabilities(raw_prediction, class_names)
    label = class_names[class_index] if class_index < len(class_names) else f"class_{class_index}"

    return PredictionResult(
        label=label,
        confidence=confidence,
        class_index=class_index,
        probabilities=probabilities,
    )


def predict_image_path(
    model,
    image_path: str | Path,
    class_names: List[str],
    image_size: Tuple[int, int],
    preprocess_mode: str,
) -> PredictionResult:
    image = Image.open(image_path).convert("RGB")
    return predict_pil_image(model, image, class_names, image_size, preprocess_mode)
