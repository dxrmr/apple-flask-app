from __future__ import annotations

import uuid
from pathlib import Path

from flask import Flask, flash, render_template, request, url_for
from PIL import Image, UnidentifiedImageError
from werkzeug.utils import secure_filename

from config import BASE_DIR, Config
from utils.gradcam import generate_gradcam_overlay
from utils.model_loader import load_model_from_config, load_labels
from utils.model_registry import choose_model_config, load_model_registry, registry_as_template_options, model_config_is_ready, required_files_message
from utils.prediction import predict_image_path, predict_pil_image
from utils.preprocessing import crop_region_around_point, load_rgb_image

app = Flask(__name__)
app.config.from_object(Config)

Path(app.config["UPLOAD_FOLDER"]).mkdir(parents=True, exist_ok=True)
Path(app.config["RESULT_FOLDER"]).mkdir(parents=True, exist_ok=True)


def get_model_configs():
    return load_model_registry(
        registry_path=app.config["MODEL_REGISTRY_PATH"],
        base_dir=BASE_DIR,
        default_model_path=app.config["MODEL_PATH"],
        default_labels_path=app.config["LABELS_PATH"],
        default_image_size=app.config["IMAGE_SIZE"],
        default_preprocess_mode=app.config["PREPROCESS_MODE"],
        default_gradcam_layer=app.config["GRADCAM_LAYER"],
    )


def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in app.config["ALLOWED_EXTENSIONS"]


def relative_static_path(path: str | Path) -> str:
    """Convert an absolute project path under static/ to a browser path."""
    path = Path(path)
    static_root = Path(app.root_path) / "static"
    return str(path.relative_to(static_root)).replace("\\", "/")


def save_uploaded_image(file_storage) -> Path:
    original_name = secure_filename(file_storage.filename or "apple.jpg")
    suffix = Path(original_name).suffix.lower() or ".jpg"
    safe_name = f"{uuid.uuid4().hex}{suffix}"
    save_path = Path(app.config["UPLOAD_FOLDER"]) / safe_name
    file_storage.save(save_path)
    return save_path


def parse_focus_point() -> tuple[float, float] | None:
    x_value = request.form.get("focus_x", "").strip()
    y_value = request.form.get("focus_y", "").strip()

    if not x_value or not y_value:
        return None

    try:
        x = float(x_value)
        y = float(y_value)
    except ValueError:
        return None

    if 0 <= x <= 1 and 0 <= y <= 1:
        return x, y

    return None


def base_context(selected_model_id: str | None = None):
    model_configs = get_model_configs()
    selected_config = choose_model_config(model_configs, selected_model_id)
    model_options = registry_as_template_options(model_configs)

    return {
        "prediction": None,
        "confidence_percent": None,
        "probabilities": [],
        "image_url": None,
        "gradcam_url": None,
        "local_prediction": None,
        "local_confidence_percent": None,
        "local_probabilities": [],
        "local_crop_url": None,
        "model_options": model_options,
        "selected_model_id": selected_config.id,
        "selected_model_name": selected_config.display_name,
        "model_ready": model_config_is_ready(selected_config),
        "model_path": selected_config.path,
        "required_files": required_files_message(selected_config),
        "architecture": selected_config.architecture,
        "labels_path": selected_config.labels_path,
        "preprocess_mode": selected_config.preprocess_mode,
        "image_size": selected_config.image_size,
        "gradcam_layer": selected_config.gradcam_layer or "auto",
        "enable_gradcam": app.config["ENABLE_GRADCAM"],
    }, selected_config


@app.route("/", methods=["GET", "POST"])
def index():
    selected_model_id = request.form.get("model_id") or request.args.get("model_id")
    context, selected_config = base_context(selected_model_id)

    if request.method == "POST":
        uploaded_file = request.files.get("image")

        if uploaded_file is None or uploaded_file.filename == "":
            flash("Please choose an apple image before clicking Predict.", "error")
            return render_template("index.html", **context)

        if not allowed_file(uploaded_file.filename):
            flash("Unsupported file type. Please upload a PNG, JPG, JPEG, or WEBP image.", "error")
            return render_template("index.html", **context)

        image_path = None
        try:
            image_path = save_uploaded_image(uploaded_file)

            # Validate that the uploaded file is a real image.
            with Image.open(image_path) as image:
                image.verify()

            labels = load_labels(selected_config.labels_path)
            model = load_model_from_config(selected_config)

            prediction_result = predict_image_path(
                model=model,
                image_path=image_path,
                class_names=labels,
                image_size=selected_config.image_size,
                preprocess_mode=selected_config.preprocess_mode,
            )

            context.update(
                {
                    "prediction": prediction_result.label,
                    "confidence_percent": round(prediction_result.confidence * 100, 2),
                    "probabilities": prediction_result.probabilities,
                    "image_url": url_for("static", filename=relative_static_path(image_path)),
                    "model_ready": True,
                }
            )

            if app.config["ENABLE_GRADCAM"]:
                try:
                    gradcam_path = Path(app.config["RESULT_FOLDER"]) / f"gradcam_{image_path.stem}.jpg"
                    generate_gradcam_overlay(
                        model=model,
                        image_path=image_path,
                        output_path=gradcam_path,
                        image_size=selected_config.image_size,
                        preprocess_mode=selected_config.preprocess_mode,
                        class_index=prediction_result.class_index,
                        layer_name=selected_config.gradcam_layer,
                    )
                    context["gradcam_url"] = url_for("static", filename=relative_static_path(gradcam_path))
                except Exception as gradcam_error:
                    flash(f"Prediction worked, but Grad-CAM could not be generated: {gradcam_error}", "warning")

            focus_point = parse_focus_point()
            if focus_point:
                try:
                    source_image = load_rgb_image(image_path)
                    crop = crop_region_around_point(source_image, focus_point[0], focus_point[1])

                    crop_path = Path(app.config["RESULT_FOLDER"]) / f"local_{image_path.stem}.jpg"
                    crop.save(crop_path)

                    local_result = predict_pil_image(
                        model=model,
                        image=crop,
                        class_names=labels,
                        image_size=selected_config.image_size,
                        preprocess_mode=selected_config.preprocess_mode,
                    )

                    context.update(
                        {
                            "local_prediction": local_result.label,
                            "local_confidence_percent": round(local_result.confidence * 100, 2),
                            "local_probabilities": local_result.probabilities,
                            "local_crop_url": url_for("static", filename=relative_static_path(crop_path)),
                        }
                    )
                except Exception as local_error:
                    flash(f"Local region analysis could not be completed: {local_error}", "warning")

        except FileNotFoundError as file_error:
            flash(str(file_error), "error")
            if image_path and Path(image_path).exists():
                context["image_url"] = url_for("static", filename=relative_static_path(image_path))
        except UnidentifiedImageError:
            flash("The uploaded file could not be read as an image.", "error")
        except Exception as error:
            flash(f"Something went wrong during inference: {error}", "error")

    return render_template("index.html", **context)


@app.errorhandler(413)
def too_large(_error):
    context, _selected_config = base_context(request.form.get("model_id") or request.args.get("model_id"))
    flash("The uploaded file is too large. Please use a smaller image.", "error")
    return render_template("index.html", **context), 413


if __name__ == "__main__":
    app.run(debug=True)
