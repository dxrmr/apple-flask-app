from __future__ import annotations

from typing import Tuple

from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.applications import EfficientNetB0, MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input as mobilenet_preprocess


def build_efficientnet_model(img_size: Tuple[int, int] = (224, 224)):
    """Rebuild the same EfficientNetB0 architecture used in tester_final.ipynb.

    The notebook loads weights with:
        EFFICIENTNET_WEIGHTS = Path("results_efficientnetb0/efficientnetb0_best_tf")
        efficientnet_model.load_weights(str(EFFICIENTNET_WEIGHTS))

    We use weights=None here so deployment does not need to download ImageNet
    weights. Your checkpoint/weights file will fill the model variables.
    """
    data_augmentation = keras.Sequential(
        [
            layers.RandomFlip("horizontal"),
            layers.RandomRotation(0.08),
            layers.RandomZoom(0.10),
            layers.RandomTranslation(height_factor=0.05, width_factor=0.05),
            layers.RandomContrast(0.10),
        ],
        name="data_augmentation",
    )

    base_model = EfficientNetB0(
        include_top=False,
        weights=None,
        input_shape=img_size + (3,),
    )
    base_model.trainable = False

    inputs = keras.Input(shape=img_size + (3,), name="input_image")
    x = data_augmentation(inputs)
    x = base_model(x, training=False)
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dropout(0.20, name="dropout")(x)
    outputs = layers.Dense(1, activation="sigmoid", name="prediction")(x)

    model = keras.Model(inputs, outputs, name="apple_efficientnetb0")
    return model


def build_mobilenet_model(img_size: Tuple[int, int] = (224, 224)):
    """Rebuild the same MobileNetV2 architecture used in tester_final.ipynb.

    The notebook loads weights with:
        MOBILENET_WEIGHTS = Path("checkpoints/mobilenetv2_best.weights.h5")
        mobilenet_model.load_weights(str(MOBILENET_WEIGHTS))
    """
    data_augmentation = keras.Sequential(
        [
            layers.RandomFlip("horizontal"),
            layers.RandomRotation(0.08),
            layers.RandomZoom(0.10),
            layers.RandomTranslation(height_factor=0.05, width_factor=0.05),
            layers.RandomContrast(0.10),
        ],
        name="data_augmentation",
    )

    base_model = MobileNetV2(
        include_top=False,
        weights=None,
        input_shape=img_size + (3,),
    )
    base_model.trainable = False

    inputs = keras.Input(shape=img_size + (3,), name="input_image")
    x = data_augmentation(inputs)
    x = mobilenet_preprocess(x)
    x = base_model(x, training=False)
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dropout(0.20, name="dropout")(x)
    outputs = layers.Dense(1, activation="sigmoid", name="prediction")(x)

    model = keras.Model(inputs, outputs, name="apple_mobilenetv2")
    return model


def build_model_from_architecture(architecture: str, img_size: Tuple[int, int] = (224, 224)):
    architecture = (architecture or "full_keras_model").strip().lower()

    if architecture in {"efficientnetb0_weights", "efficientnetb0_checkpoint", "efficientnetb0"}:
        return build_efficientnet_model(img_size)

    if architecture in {"mobilenetv2_weights", "mobilenetv2"}:
        return build_mobilenet_model(img_size)

    raise ValueError(
        f"Unsupported architecture '{architecture}'. "
        "Use full_keras_model, efficientnetb0_weights, or mobilenetv2_weights."
    )
