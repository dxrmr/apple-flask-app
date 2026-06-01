# Apple Freshness Flask Inference App

A Flask web app for your apple deep learning project. It classifies uploaded apple images as **fresh** or **rotten**, shows confidence/probabilities, supports standard Grad-CAM, and supports local-region checking by clicking a spot on the uploaded image.

This version is matched to your `tester_final.ipynb` inference code.

## Notebook model paths detected

Your notebook uses:

```python
IMG_SIZE = (224, 224)
CLASS_NAMES = ["fresh", "rotten"]

EFFICIENTNET_WEIGHTS = Path("results_efficientnetb0/efficientnetb0_best_tf")
MOBILENET_WEIGHTS = Path("checkpoints/mobilenetv2_best.weights.h5")
```

It rebuilds the architectures, then calls:

```python
efficientnet_model.load_weights(str(EFFICIENTNET_WEIGHTS))
mobilenet_model.load_weights(str(MOBILENET_WEIGHTS))
```

So this Flask app does the same.

## Project structure

```text
apple-flask-app/
├── app.py
├── config.py
├── requirements.txt
├── Procfile
├── render.yaml
├── runtime.txt
├── checkpoints/
│   └── PUT_MOBILENET_WEIGHTS_HERE.txt
├── results_efficientnetb0/
│   └── PUT_EFFICIENTNET_CHECKPOINT_FILES_HERE.txt
├── model/
│   ├── labels.json
│   └── model_registry.json
├── templates/
│   ├── base.html
│   └── index.html
├── static/
│   ├── css/styles.css
│   ├── js/app.js
│   ├── uploads/.gitkeep
│   └── results/.gitkeep
├── utils/
│   ├── gradcam.py
│   ├── model_builder.py
│   ├── model_loader.py
│   ├── model_registry.py
│   ├── prediction.py
│   └── preprocessing.py
├── scripts/
│   └── check_model.py
└── docs/
    └── export_model_from_notebook.md
```

## Add your weight files

Copy these files from the same folder where your notebook runs.

For EfficientNetB0:

```text
apple-flask-app/results_efficientnetb0/efficientnetb0_best_tf.index
apple-flask-app/results_efficientnetb0/efficientnetb0_best_tf.data-00000-of-00001
```

For MobileNetV2:

```text
apple-flask-app/checkpoints/mobilenetv2_best.weights.h5
```

The EfficientNet registry path uses the checkpoint **prefix** only:

```text
results_efficientnetb0/efficientnetb0_best_tf
```

Do not add `.index` to that path.

## Model registry

`model/model_registry.json` is already configured:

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

## Why preprocessing is `none`

Your notebook uses raw `0–255` float images:

```python
img_array = keras.utils.img_to_array(img).astype("float32")
batched = np.expand_dims(img_array, axis=0)
```

So the Flask app uses:

```json
"preprocess_mode": "none"
```

Do not change this to `rescale` unless your model was trained with `/255.0`.

## Run locally

Create and activate a virtual environment.

Windows:

```bash
python -m venv venv
venv\Scripts\activate
```

macOS/Linux:

```bash
python -m venv venv
source venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the app:

```bash
python app.py
```

Open:

```text
http://127.0.0.1:5000
```

## Check whether weights load

After copying your weight files:

```bash
python scripts/check_model.py --model-id efficientnetb0
python scripts/check_model.py --model-id mobilenetv2
```

## Push to GitHub

```bash
git init
git add .
git commit -m "Initial Flask apple inference app"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/apple-flask-app.git
git push -u origin main
```

If your `.h5` or TensorFlow checkpoint `.data-*` file is larger than GitHub's normal file limit, use Git LFS:

```bash
git lfs install
git lfs track "*.h5"
git lfs track "*.keras"
git lfs track "*.data-*"
git add .gitattributes
git add .
git commit -m "Track model weights with Git LFS"
git push
```

## Deploy to Render

Use these Render settings:

```text
Build Command: pip install -r requirements.txt
Start Command: gunicorn app:app
```

The included `render.yaml` and `Procfile` are already compatible with this.

## Windows TensorFlow 2.10.1 note

This project is pinned to `tensorflow==2.10.1` to match the training notebook. Use Python 3.10, not Python 3.13. See `docs/windows_tensorflow_210_setup.md` for the exact commands.
