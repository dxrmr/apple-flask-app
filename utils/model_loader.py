from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

import tensorflow as tf

from .model_builder import build_model_from_architecture
from .model_registry import ModelConfig, model_config_is_ready, required_files_message

_cached_models: Dict[Tuple[str, str, Tuple[int, int]], object] = {}


def load_labels(labels_path: str | Path) -> List[str]:
    labels_path = Path(labels_path)
    if not labels_path.exists():
        return ["fresh", "rotten"]

    with labels_path.open("r", encoding="utf-8") as file:
        labels = json.load(file)

    if not isinstance(labels, list) or not all(isinstance(item, str) for item in labels):
        raise ValueError("labels.json must contain a JSON list of class names, for example [\"fresh\", \"rotten\"].")

    if len(labels) < 2:
        raise ValueError("labels.json must contain at least two class names.")

    return labels


def load_model_from_config(config: ModelConfig):
    """Load one model from model/model_registry.json.

    Supports both:
      1. full saved Keras models (.keras/.h5) via tf.keras.models.load_model(...)
      2. notebook-style weights via rebuild architecture + model.load_weights(...)
    """
    if not model_config_is_ready(config):
        raise FileNotFoundError(
            "Model weights not found. Expected: "
            f"{required_files_message(config)}. "
            "Copy the weight files from your notebook project into this Flask project, "
            "or update model/model_registry.json."
        )

    architecture = (config.architecture or "full_keras_model").lower()
    cache_key = (architecture, str(config.path.resolve()), tuple(config.image_size))

    if cache_key in _cached_models:
        return _cached_models[cache_key]

    if architecture in {"full_keras_model", "keras", "saved_model"}:
        model = tf.keras.models.load_model(config.path)
    else:
        model = build_model_from_architecture(architecture, config.image_size)
        model.load_weights(str(config.path))

    _cached_models[cache_key] = model
    return model


# Backwards-compatible helper for projects that only use full saved Keras models.
def load_keras_model(model_path: str | Path):
    model_path = Path(model_path).resolve()

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model file not found: {model_path}. Save your trained notebook model as a .keras or .h5 file "
            "and place it in the model folder, or update model/model_registry.json."
        )

    cache_key = ("full_keras_model", str(model_path), (0, 0))
    if cache_key not in _cached_models:
        _cached_models[cache_key] = tf.keras.models.load_model(model_path)

    return _cached_models[cache_key]
