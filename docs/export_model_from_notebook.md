# Using the exact weights from `tester_final.ipynb`

Your notebook does **not** load a full saved `.keras` model. It rebuilds the model architecture, then loads weights from these paths:

```python
EFFICIENTNET_WEIGHTS = Path("results_efficientnetb0/efficientnetb0_best_tf")
MOBILENET_WEIGHTS = Path("checkpoints/mobilenetv2_best.weights.h5")
```

The Flask app has been configured to use those same paths.

## 1. EfficientNetB0 checkpoint

Your notebook checks this file:

```python
Path(str(EFFICIENTNET_WEIGHTS) + ".index").exists()
```

So the Flask project expects:

```text
apple-flask-app/
└── results_efficientnetb0/
    ├── efficientnetb0_best_tf.index
    └── efficientnetb0_best_tf.data-00000-of-00001
```

The app loads it by checkpoint prefix:

```text
results_efficientnetb0/efficientnetb0_best_tf
```

Do **not** add `.index` to the registry path.

## 2. MobileNetV2 weights

Your notebook checks:

```python
MOBILENET_WEIGHTS = Path("checkpoints/mobilenetv2_best.weights.h5")
```

So the Flask project expects:

```text
apple-flask-app/
└── checkpoints/
    └── mobilenetv2_best.weights.h5
```

## 3. Model registry

The app is already configured in `model/model_registry.json`:

```json
[
  {
    "id": "efficientnetb0",
    "display_name": "EfficientNetB0 Apple Model",
    "architecture": "efficientnetb0_weights",
    "path": "results_efficientnetb0/efficientnetb0_best_tf",
    "labels_path": "model/labels.json",
    "image_size": [224, 224],
    "preprocess_mode": "none",
    "gradcam_layer": ""
  },
  {
    "id": "mobilenetv2",
    "display_name": "MobileNetV2 Apple Model",
    "architecture": "mobilenetv2_weights",
    "path": "checkpoints/mobilenetv2_best.weights.h5",
    "labels_path": "model/labels.json",
    "image_size": [224, 224],
    "preprocess_mode": "none",
    "gradcam_layer": ""
  }
]
```

## 4. Why preprocessing is `none`

Your notebook loads images like this:

```python
img = keras.utils.load_img(image_path, target_size=img_size)
img_array = keras.utils.img_to_array(img).astype("float32")
batched = np.expand_dims(img_array, axis=0)
```

That means the model receives raw `0–255` float values. The Flask app follows the same behavior with:

```json
"preprocess_mode": "none"
```

Do not change it to `rescale` unless you retrain or export a different model that expects `/255.0`.

## 5. Optional: save a full Keras model

The current Flask project already supports your existing weights, so this is optional.

In your notebook, after loading each model successfully:

```python
efficientnet_model.save("efficientnet_apple.keras")
mobilenet_model.save("mobilenet_apple.keras")
```

Then you could change the registry to use `"architecture": "full_keras_model"` and point to those `.keras` files. However, for your current notebook, using the weight paths above is the closest match.
