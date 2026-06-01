from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


@dataclass(frozen=True)
class ModelConfig:
    id: str
    display_name: str
    path: Path
    labels_path: Path
    image_size: Tuple[int, int]
    preprocess_mode: str
    gradcam_layer: Optional[str] = None
    architecture: str = "full_keras_model"


def _parse_image_size(value: Any, default: Tuple[int, int]) -> Tuple[int, int]:
    if isinstance(value, str):
        try:
            width, height = value.split(",")
            return int(width.strip()), int(height.strip())
        except Exception:
            return default

    if isinstance(value, (list, tuple)) and len(value) == 2:
        try:
            return int(value[0]), int(value[1])
        except Exception:
            return default

    return default


def _resolve_path(base_dir: Path, value: str | Path) -> Path:
    path = Path(value)
    if path.is_absolute():
        return path
    return base_dir / path


def model_config_is_ready(config: ModelConfig) -> bool:
    """Check whether a model entry has the files required for loading.

    Keras/TensorFlow checkpoints are commonly referenced by prefix, for example:
        results_efficientnetb0/efficientnetb0_best_tf

    In that case the actual files are:
        efficientnetb0_best_tf.index
        efficientnetb0_best_tf.data-00000-of-00001
    """
    architecture = (config.architecture or "full_keras_model").lower()
    path = config.path

    if architecture in {"efficientnetb0_weights", "efficientnetb0_checkpoint", "efficientnetb0"}:
        return Path(str(path) + ".index").exists()

    if architecture in {"mobilenetv2_weights", "mobilenetv2"}:
        return path.exists()

    # Full .keras/.h5 SavedModel-style file.
    return path.exists()


def required_files_message(config: ModelConfig) -> str:
    architecture = (config.architecture or "full_keras_model").lower()

    if architecture in {"efficientnetb0_weights", "efficientnetb0_checkpoint", "efficientnetb0"}:
        return (
            f"{config.path}.index and the matching {config.path}.data-* checkpoint file. "
            "This matches the notebook path: results_efficientnetb0/efficientnetb0_best_tf"
        )

    if architecture in {"mobilenetv2_weights", "mobilenetv2"}:
        return (
            f"{config.path}. "
            "This matches the notebook path: checkpoints/mobilenetv2_best.weights.h5"
        )

    return f"{config.path}"


def load_model_registry(
    registry_path: str | Path,
    base_dir: str | Path,
    default_model_path: str | Path,
    default_labels_path: str | Path,
    default_image_size: Tuple[int, int],
    default_preprocess_mode: str,
    default_gradcam_layer: Optional[str] = None,
) -> List[ModelConfig]:
    """Load available model entries.

    If model_registry.json is missing or invalid, return a single default model config.
    """
    base_dir = Path(base_dir)
    registry_path = Path(registry_path)

    fallback = [
        ModelConfig(
            id="default",
            display_name="Apple Freshness Model",
            path=_resolve_path(base_dir, default_model_path),
            labels_path=_resolve_path(base_dir, default_labels_path),
            image_size=default_image_size,
            preprocess_mode=default_preprocess_mode,
            gradcam_layer=default_gradcam_layer,
            architecture="full_keras_model",
        )
    ]

    if not registry_path.exists():
        return fallback

    try:
        with registry_path.open("r", encoding="utf-8") as file:
            raw_entries = json.load(file)
    except Exception:
        return fallback

    if not isinstance(raw_entries, list) or not raw_entries:
        return fallback

    configs: List[ModelConfig] = []
    seen_ids = set()

    for index, entry in enumerate(raw_entries):
        if not isinstance(entry, dict):
            continue

        model_id = str(entry.get("id") or f"model_{index + 1}").strip()
        if not model_id or model_id in seen_ids:
            continue
        seen_ids.add(model_id)

        configs.append(
            ModelConfig(
                id=model_id,
                display_name=str(entry.get("display_name") or model_id).strip(),
                path=_resolve_path(base_dir, entry.get("path") or default_model_path),
                labels_path=_resolve_path(base_dir, entry.get("labels_path") or default_labels_path),
                image_size=_parse_image_size(entry.get("image_size"), default_image_size),
                preprocess_mode=str(entry.get("preprocess_mode") or default_preprocess_mode).strip().lower(),
                gradcam_layer=str(entry.get("gradcam_layer") or "").strip() or default_gradcam_layer,
                architecture=str(entry.get("architecture") or "full_keras_model").strip().lower(),
            )
        )

    return configs or fallback


def registry_as_template_options(configs: List[ModelConfig]) -> List[Dict[str, Any]]:
    return [
        {
            "id": config.id,
            "display_name": config.display_name,
            "path": str(config.path),
            "model_ready": model_config_is_ready(config),
            "image_size": config.image_size,
            "preprocess_mode": config.preprocess_mode,
            "gradcam_layer": config.gradcam_layer or "auto",
            "architecture": config.architecture,
        }
        for config in configs
    ]


def choose_model_config(configs: List[ModelConfig], selected_id: Optional[str]) -> ModelConfig:
    if selected_id:
        for config in configs:
            if config.id == selected_id:
                return config
    return configs[0]
