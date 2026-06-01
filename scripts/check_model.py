from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Allow running this script from the project root without installing as a package.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from config import BASE_DIR, Config
from utils.model_loader import load_model_from_config
from utils.model_registry import choose_model_config, load_model_registry, model_config_is_ready, required_files_message


def main() -> None:
    parser = argparse.ArgumentParser(description="Check that a configured apple model can be loaded.")
    parser.add_argument(
        "--model-id",
        default=None,
        help="Model id from model/model_registry.json, for example efficientnetb0 or mobilenetv2.",
    )
    args = parser.parse_args()

    configs = load_model_registry(
        registry_path=Config.MODEL_REGISTRY_PATH,
        base_dir=BASE_DIR,
        default_model_path=Config.MODEL_PATH,
        default_labels_path=Config.LABELS_PATH,
        default_image_size=Config.IMAGE_SIZE,
        default_preprocess_mode=Config.PREPROCESS_MODE,
        default_gradcam_layer=Config.GRADCAM_LAYER,
    )

    config = choose_model_config(configs, args.model_id)

    print(f"Selected model: {config.display_name}")
    print(f"ID: {config.id}")
    print(f"Architecture: {config.architecture}")
    print(f"Path: {config.path}")
    print(f"Input size: {config.image_size}")
    print(f"Preprocess mode: {config.preprocess_mode}")

    if not model_config_is_ready(config):
        raise SystemExit(f"Missing required files: {required_files_message(config)}")

    model = load_model_from_config(config)

    print("\nModel loaded successfully.")
    print(f"Input shape: {model.input_shape}")
    print(f"Output shape: {model.output_shape}")
    model.summary()


if __name__ == "__main__":
    main()
