# Windows setup for TensorFlow 2.10.1

This project was configured to match the notebook training environment:

- Python 3.10.x
- TensorFlow 2.10.1
- NumPy 1.23.5

TensorFlow 2.10 was the last TensorFlow release with native Windows GPU support. Python 3.13 will not install TensorFlow 2.10.1 wheels, so create the virtual environment with Python 3.10 instead.

## 1. Check installed Python versions

```bat
py -0p
```

Look for a Python 3.10 installation.

## 2. Recreate the virtual environment with Python 3.10

From the project folder:

```bat
deactivate
rmdir /s /q venv
py -3.10 -m venv venv
venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python app.py
```

Open:

```text
http://127.0.0.1:5000
```

## 3. Verify TensorFlow version

```bat
python -c "import tensorflow as tf; print(tf.__version__)"
```

Expected output:

```text
2.10.1
```

## 4. Optional GPU check

```bat
python -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"
```

For deployment, GPU is not required because inference can run on CPU.
