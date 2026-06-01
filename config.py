import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent


def _bool_env(name: str, default: bool = False) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "y", "on"}


def _image_size() -> tuple[int, int]:
    raw_value = os.getenv("IMAGE_SIZE", "224,224")
    try:
        width, height = raw_value.split(",")
        return int(width.strip()), int(height.strip())
    except Exception:
        return 224, 224


class Config:
    SECRET_KEY = os.getenv("SECRET_KEY", "dev-secret-key-change-me")

    MODEL_PATH = BASE_DIR / os.getenv("MODEL_PATH", "model/apple_model.keras")
    LABELS_PATH = BASE_DIR / os.getenv("LABELS_PATH", "model/labels.json")
    MODEL_REGISTRY_PATH = BASE_DIR / os.getenv("MODEL_REGISTRY_PATH", "model/model_registry.json")

    IMAGE_SIZE = _image_size()
    PREPROCESS_MODE = os.getenv("PREPROCESS_MODE", "none").strip().lower()

    ENABLE_GRADCAM = _bool_env("ENABLE_GRADCAM", True)
    GRADCAM_LAYER = os.getenv("GRADCAM_LAYER", "").strip() or None

    UPLOAD_FOLDER = BASE_DIR / "static" / "uploads"
    RESULT_FOLDER = BASE_DIR / "static" / "results"

    MAX_CONTENT_LENGTH = int(os.getenv("MAX_CONTENT_LENGTH_MB", "8")) * 1024 * 1024
    ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "webp"}
