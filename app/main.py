from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import tensorflow as tf
from flask import Flask, render_template, request
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.preprocessing import image
from werkzeug.utils import secure_filename


BASE_DIR = Path(__file__).resolve().parents[1]
MODEL_PATH = Path(os.environ.get("MODEL_PATH", BASE_DIR / "models/best_mobilenetv2.keras"))
CLASS_NAMES_PATH = BASE_DIR / "models/class_names.json"
UPLOAD_FOLDER = BASE_DIR / "static/uploads"
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg"}
IMG_SIZE = 224

app = Flask(__name__, template_folder=str(BASE_DIR / "templates"), static_folder=str(BASE_DIR / "static"))
app.config["UPLOAD_FOLDER"] = str(UPLOAD_FOLDER)

UPLOAD_FOLDER.mkdir(parents=True, exist_ok=True)


def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def load_class_names() -> list[str]:
    if CLASS_NAMES_PATH.exists():
        with CLASS_NAMES_PATH.open("r", encoding="utf-8") as f:
            return json.load(f)
    return []


def load_model() -> tf.keras.Model | None:
    if MODEL_PATH.exists():
        return tf.keras.models.load_model(MODEL_PATH)
    return None


CLASS_NAMES = load_class_names()
MODEL = load_model()


def predict_image(file_path: Path) -> dict:
    if MODEL is None:
        raise RuntimeError(f"Model not found at {MODEL_PATH}. Train the model before running the app.")

    img = image.load_img(file_path, target_size=(IMG_SIZE, IMG_SIZE))
    x = image.img_to_array(img)
    x = np.expand_dims(x, axis=0)
    x = preprocess_input(x)

    probs = MODEL.predict(x, verbose=0)[0]
    pred_idx = int(np.argmax(probs))
    confidence = float(probs[pred_idx])
    label = CLASS_NAMES[pred_idx] if CLASS_NAMES and pred_idx < len(CLASS_NAMES) else f"class_{pred_idx}"
    return {"label": label, "confidence": confidence}


@app.route("/", methods=["GET", "POST"])
def index():
    error = None
    result = None
    uploaded_image = None

    if request.method == "POST":
        if "image" not in request.files:
            error = "No file part in the request."
        else:
            file = request.files["image"]
            if file.filename == "":
                error = "No file selected."
            elif not allowed_file(file.filename):
                error = "Invalid file type. Upload PNG, JPG, or JPEG."
            else:
                filename = secure_filename(file.filename)
                file_path = UPLOAD_FOLDER / filename
                file.save(file_path)
                uploaded_image = f"uploads/{filename}"
                try:
                    result = predict_image(file_path)
                except Exception as exc:
                    error = str(exc)

    return render_template("index.html", result=result, error=error, uploaded_image=uploaded_image)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
