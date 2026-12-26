import base64
import io
import json
from pathlib import Path

import numpy as np
from flask import Flask, render_template, request
from PIL import Image, UnidentifiedImageError

BASE = Path(__file__).parent
CLASSES = ["buildings", "forest", "glacier", "mountain", "sea", "street"]
LABELS = ["Bangunan", "Hutan", "Gletser", "Gunung", "Laut", "Jalan"]
MODEL_FILES = {"CNN": "cnn.keras", "ResNet50": "resnet50.keras"}

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024
_cache = {}


def load(name):
    if name not in _cache:
        import tensorflow as tf
        _cache[name] = tf.keras.models.load_model(BASE / "models" / MODEL_FILES[name])
    return _cache[name]


def predict(name, image):
    x = np.array(image.resize((150, 150), Image.BILINEAR), dtype="float32")[None]
    if name == "ResNet50":
        from tensorflow.keras.applications.resnet50 import preprocess_input
        x = preprocess_input(x)
    probs = load(name).predict(x, verbose=0)[0]
    return sorted(zip(LABELS, (float(p) * 100 for p in probs)), key=lambda r: -r[1])


@app.route("/", methods=["GET", "POST"])
def index():
    results, preview, error = {}, None, None
    if request.method == "POST":
        file = request.files.get("image")
        try:
            image = Image.open(file.stream).convert("RGB")
        except (AttributeError, UnidentifiedImageError, OSError):
            error = "File tidak bisa dibaca. Pilih gambar JPG atau PNG."
        else:
            available = [n for n, f in MODEL_FILES.items() if (BASE / "models" / f).exists()]
            if not available:
                error = "Model belum ada. Latih lewat notebook, lalu salin file .keras ke folder models."
            else:
                results = {n: predict(n, image) for n in available}
                thumb = image.copy()
                thumb.thumbnail((800, 800))
                buf = io.BytesIO()
                thumb.save(buf, "JPEG")
                preview = base64.b64encode(buf.getvalue()).decode()
    path = BASE / "models" / "metrics.json"
    metrics = json.loads(path.read_text()) if path.exists() else {}
    return render_template("index.html", results=results, preview=preview,
                           error=error, metrics=metrics)


@app.errorhandler(413)
def too_large(_):
    return render_template("index.html", results={}, preview=None, metrics={},
                           error="Gambar lebih dari 5 MB. Pilih yang lebih kecil."), 413


if __name__ == "__main__":
    app.run(debug=True)
