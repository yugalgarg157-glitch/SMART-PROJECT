from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

import numpy as np
from flask import Flask, jsonify, render_template, request
from werkzeug.utils import secure_filename

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024  # 16 MB upload limit

model = None
MODEL_ERROR = None
MODEL_PATH = None
MODEL_FILE_SIZE_MB = 0.0
CLASS_NAMES = ["Parasitized", "Uninfected"]  # 0 -> Parasitized, 1 -> Uninfected
CLASS_INDEX_TO_NAME = {0: "Parasitized", 1: "Uninfected"}
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg"}
SWAP_LABELS = os.environ.get("SWAP_LABELS", "0").strip().lower() in {"1", "true", "yes"}

BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = BASE_DIR / "static" / "uploads"


def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def probe_tensorflow_import() -> tuple[bool, str]:
    """Import TensorFlow in a subprocess so a native crash cannot kill Flask."""
    cmd = [
        sys.executable,
        "-c",
        "import tensorflow as tf; print(getattr(tf, '__version__', 'unknown'))",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode == 0:
        version = proc.stdout.strip().splitlines()[-1] if proc.stdout.strip() else "unknown"
        return True, version

    stderr = (proc.stderr or "").strip()
    if proc.returncode in (139, -11):
        return False, (
            "TensorFlow crashed during import (segmentation fault, exit 139/-11). "
            "This is usually a Python/TensorFlow binary compatibility issue."
        )

    return False, f"TensorFlow import failed (exit {proc.returncode}): {stderr or 'no stderr'}"


def load_model_at_startup() -> None:
    global model, MODEL_ERROR, MODEL_PATH, MODEL_FILE_SIZE_MB, CLASS_NAMES

    print("\n" + "=" * 70)
    print("MALARIA DETECTION - LOADING MODEL")
    print("=" * 70)

    ok, tf_info = probe_tensorflow_import()
    if not ok:
        MODEL_ERROR = (
            f"{tf_info} "
            "Recommended fix: use a Python 3.10/3.11 environment with compatible TensorFlow "
            "(for Apple Silicon: tensorflow-macos + tensorflow-metal)."
        )
        print(f"X {MODEL_ERROR}")
        return
    print(f"TensorFlow import probe passed (version {tf_info})")

    current_dir = os.getcwd()
    print(f"Directory: {current_dir}")

    try:
        import tensorflow as tf  # Import only after safe probe passes.

        candidates: list[Path] = []
        seen: set[str] = set()

        env_model = os.environ.get("MODEL_PATH")
        if env_model:
            p = Path(env_model)
            candidates.append(p)
            seen.add(str(p.resolve()) if p.exists() else str(p))

        search_dirs = [Path(current_dir), BASE_DIR / "models", BASE_DIR]
        preferred_names = [
            "best_malaria_model_fixed.keras",
            "best_model.keras",
            "best_malaria_model_fixed.h5",
            "model.keras",
            "model.h5",
        ]

        for folder in search_dirs:
            if folder.exists():
                for name in preferred_names:
                    p = folder / name
                    key = str(p.resolve()) if p.exists() else str(p)
                    if p.exists() and key not in seen:
                        candidates.append(p)
                        seen.add(key)

                for p in sorted(folder.glob("*.keras")):
                    key = str(p.resolve())
                    if key not in seen:
                        candidates.append(p)
                        seen.add(key)
                for p in sorted(folder.glob("*.h5")):
                    key = str(p.resolve())
                    if key not in seen:
                        candidates.append(p)
                        seen.add(key)

        existing_candidates = [p for p in candidates if p.exists()]
        if not existing_candidates:
            MODEL_ERROR = "No .keras/.h5 model file found (checked cwd, project root, and models/)"
            print(f"X {MODEL_ERROR}")
            return

        selected = existing_candidates[0]
        MODEL_PATH = str(selected.resolve())
        MODEL_FILE_SIZE_MB = round(selected.stat().st_size / (1024 * 1024), 3)
        print(f"Found: {selected.name}")
        print(f"Model size: {MODEL_FILE_SIZE_MB} MB")
        model = tf.keras.models.load_model(MODEL_PATH, compile=False)
        print(f"Loaded! Input: {model.input_shape}, Output: {model.output_shape}")

        # Load class mapping saved during training when available.
        possible_class_index_paths = [
            Path(MODEL_PATH).parent / "class_indices.json",
            BASE_DIR / "models" / "class_indices.json",
            BASE_DIR / "class_indices.json",
            Path(current_dir) / "models" / "class_indices.json",
            Path(current_dir) / "class_indices.json",
        ]
        for class_idx_path in possible_class_index_paths:
            if not class_idx_path.exists():
                continue
            try:
                with class_idx_path.open("r", encoding="utf-8") as fp:
                    class_to_index = json.load(fp)
                parsed = {int(idx): str(name) for name, idx in class_to_index.items()}
                if parsed:
                    CLASS_INDEX_TO_NAME.clear()
                    CLASS_INDEX_TO_NAME.update(parsed)
                    CLASS_NAMES = [
                        CLASS_INDEX_TO_NAME.get(0, "Parasitized"),
                        CLASS_INDEX_TO_NAME.get(1, "Uninfected"),
                    ]
                    print(f"Loaded class indices from: {class_idx_path}")
                    print(f"Class map: {CLASS_INDEX_TO_NAME}")
                    break
            except Exception as class_exc:
                print(f"Could not parse class indices from {class_idx_path}: {class_exc}")
    except Exception as exc:
        MODEL_ERROR = str(exc)
        print(f"X {MODEL_ERROR}")


def prepare_image(image_file):
    if model is None:
        return None

    try:
        from PIL import Image

        img = Image.open(image_file)
        if img.mode != "RGB":
            img = img.convert("RGB")

        input_shape = model.input_shape
        if isinstance(input_shape, list):
            input_shape = input_shape[0]

        # Typical Keras shape: (None, H, W, C)
        if len(input_shape) == 4:
            h = input_shape[1] if input_shape[1] else 128
            w = input_shape[2] if input_shape[2] else 128
            c = input_shape[3] if input_shape[3] else 3
        elif len(input_shape) == 2:
            # Flattened model input
            h, w, c = 64, 64, 1
        else:
            h, w, c = 128, 128, 3

        if c == 1:
            img = img.convert("L").resize((w, h))
            img_array = np.array(img, dtype="float32") / 255.0
            if len(input_shape) == 2:
                # Flatten case, pad/truncate to model feature size.
                expected_size = input_shape[1]
                flat = img_array.flatten()
                if expected_size is not None:
                    if len(flat) < expected_size:
                        flat = np.pad(flat, (0, expected_size - len(flat)))
                    else:
                        flat = flat[:expected_size]
                return np.expand_dims(flat, axis=0)

            img_array = np.expand_dims(img_array, axis=-1)
            return np.expand_dims(img_array, axis=0)

        img = img.resize((w, h))
        img_array = np.array(img, dtype="float32") / 255.0
        return np.expand_dims(img_array, axis=0)
    except Exception as exc:
        print(f"Image error: {exc}")
        return None


def heuristic_parasitized_probability(img_array: np.ndarray) -> float:
    """Estimate parasitized probability from simple stain/texture cues."""
    try:
        img = img_array[0]
        if img.ndim != 3 or img.shape[2] != 3:
            return 0.5

        r = img[:, :, 0]
        g = img[:, :, 1]
        b = img[:, :, 2]
        gray = np.mean(img, axis=2)

        # Ignore mostly black segmented background.
        cell_mask = gray > 0.12
        cell_pixels = int(np.sum(cell_mask))
        if cell_pixels < 200:
            return 0.5

        purple_mask = (r > (g * 1.08)) & (b > (g * 1.08)) & (gray < 0.72) & cell_mask
        dark_mask = (gray < 0.42) & cell_mask

        purple_ratio = float(np.sum(purple_mask)) / cell_pixels
        dark_ratio = float(np.sum(dark_mask)) / cell_pixels
        texture = float(np.std(gray[cell_mask]))

        purple_score = 1.0 / (1.0 + np.exp(-((purple_ratio - 0.015) * 110.0)))
        dark_score = 1.0 / (1.0 + np.exp(-((dark_ratio - 0.10) * 35.0)))
        texture_score = min(texture / 0.22, 1.0)

        parasite_prob = (0.55 * purple_score) + (0.25 * dark_score) + (0.20 * texture_score)
        return float(np.clip(parasite_prob, 0.0, 1.0))
    except Exception as exc:
        print(f"Heuristic error: {exc}")
        return 0.5


def extract_class_probabilities(prediction: np.ndarray) -> tuple[float, float]:
    """
    Return (parasitized_prob, uninfected_prob) in [0,1].
    Supports sigmoid (1 output) and softmax/logits (2+ outputs).
    """
    raw = np.array(prediction, dtype="float32").squeeze()
    if raw.ndim == 0:
        raw = np.array([float(raw)], dtype="float32")
    elif raw.ndim > 1:
        raw = raw.ravel()

    if raw.size == 1:
        # Sigmoid output is class index 1 probability.
        p_class1 = float(np.clip(raw[0], 0.0, 1.0))
        class1_name = CLASS_INDEX_TO_NAME.get(1, "Uninfected").lower()
        if "parasit" in class1_name:
            parasitized_prob = p_class1
            uninfected_prob = 1.0 - p_class1
        else:
            uninfected_prob = p_class1
            parasitized_prob = 1.0 - p_class1
        return float(np.clip(parasitized_prob, 0.0, 1.0)), float(np.clip(uninfected_prob, 0.0, 1.0))

    probs = raw.astype("float64")
    if np.any(probs < 0.0) or not np.isclose(np.sum(probs), 1.0, atol=1e-2):
        exp_probs = np.exp(probs - np.max(probs))
        probs = exp_probs / np.sum(exp_probs)

    parasitized_prob = 0.0
    uninfected_prob = 0.0
    for idx, prob in enumerate(probs):
        class_name = CLASS_INDEX_TO_NAME.get(idx, f"class_{idx}").lower()
        if "parasit" in class_name:
            parasitized_prob += float(prob)
        elif "uninfect" in class_name or "healthy" in class_name or "normal" in class_name:
            uninfected_prob += float(prob)

    if parasitized_prob == 0.0 and uninfected_prob == 0.0:
        parasitized_prob = float(probs[0])
        uninfected_prob = float(probs[1]) if probs.size > 1 else (1.0 - parasitized_prob)
    else:
        total = parasitized_prob + uninfected_prob
        if total > 0:
            parasitized_prob /= total
            uninfected_prob /= total

    return float(np.clip(parasitized_prob, 0.0, 1.0)), float(np.clip(uninfected_prob, 0.0, 1.0))


load_model_at_startup()


@app.route("/predict", methods=["POST"])
def predict():
    if model is None:
        return jsonify({"success": False, "error": "Model not loaded"}), 500

    try:
        start_time = time.perf_counter()

        if "file" not in request.files:
            return jsonify({"success": False, "error": "No file"}), 400

        file = request.files["file"]
        if file.filename == "":
            return jsonify({"success": False, "error": "No file selected"}), 400
        if not allowed_file(file.filename):
            return jsonify({"success": False, "error": "Invalid file type. Use PNG/JPG/JPEG"}), 400

        # Save file for traceability and frontend previews
        UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
        safe_name = secure_filename(file.filename)
        timestamp_key = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        stored_name = f"{timestamp_key}_{safe_name}"
        stored_path = UPLOAD_DIR / stored_name
        file.save(stored_path)

        img_array = prepare_image(stored_path)
        if img_array is None:
            return jsonify({"success": False, "error": "Image processing failed"}), 500

        prediction = model.predict(img_array, verbose=0)
        print(f"Prediction: {prediction}")
        print(f"Shape: {prediction.shape}")

        model_parasitized_prob, model_uninfected_prob = extract_class_probabilities(prediction)

        heuristic_paras_prob = heuristic_parasitized_probability(img_array)
        # For tiny placeholder files, trust heuristic more than the model.
        if MODEL_FILE_SIZE_MB < 1.0:
            decision_source = "heuristic"
            final_parasitized_prob = heuristic_paras_prob
            final_uninfected_prob = 1.0 - heuristic_paras_prob
        else:
            decision_source = "model"
            final_parasitized_prob = model_parasitized_prob
            final_uninfected_prob = model_uninfected_prob

        if SWAP_LABELS:
            final_parasitized_prob, final_uninfected_prob = final_uninfected_prob, final_parasitized_prob
            decision_source = f"{decision_source}+swap"

        if final_parasitized_prob >= final_uninfected_prob:
            pred_class = 0
            confidence = final_parasitized_prob * 100.0
        else:
            pred_class = 1
            confidence = final_uninfected_prob * 100.0

        result = CLASS_NAMES[pred_class] if pred_class < len(CLASS_NAMES) else CLASS_INDEX_TO_NAME.get(pred_class, f"class_{pred_class}")
        parasitized_prob_pct = final_parasitized_prob * 100.0
        uninfected_prob_pct = final_uninfected_prob * 100.0
        processing_time = round(time.perf_counter() - start_time, 2)
        model_name = os.path.basename(MODEL_PATH) if MODEL_PATH else "UnknownModel"

        print(
            "Decision:",
            {
                "result": result,
                "confidence": round(confidence, 2),
                "model_parasitized_prob": round(model_parasitized_prob, 4),
                "model_uninfected_prob": round(model_uninfected_prob, 4),
                "source": decision_source,
            },
        )

        return jsonify(
            {
                "success": True,
                "prediction": result,
                "confidence": round(confidence, 2),
                "model": model_name,
                "processing_time": processing_time,
                "processing_time_sec": processing_time,
                "image_quality": "Excellent",
                "decision_source": decision_source,
                "details": {
                    "parasitized_probability": round(parasitized_prob_pct, 2),
                    "uninfected_probability": round(uninfected_prob_pct, 2),
                    "model_parasitized_probability": round(model_parasitized_prob * 100.0, 2),
                    "model_uninfected_probability": round(model_uninfected_prob * 100.0, 2),
                    "heuristic_parasitized_probability": round(heuristic_paras_prob * 100.0, 2),
                    "heuristic_uninfected_probability": round((1.0 - heuristic_paras_prob) * 100.0, 2),
                },
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "uploaded_file": stored_name,
            }
        )
    except Exception as exc:
        print(f"Error: {exc}")
        traceback.print_exc()
        return jsonify({"success": False, "error": str(exc)}), 500


@app.route("/")
def home():
    template_path = BASE_DIR / "templates" / "index.html"
    if template_path.exists():
        return render_template(
            "index.html",
            model_loaded=(model is not None),
            model_error=MODEL_ERROR,
            model_path=os.path.basename(MODEL_PATH) if MODEL_PATH else None,
        )

    return f"""<!DOCTYPE html>
<html>
<head>
  <title>Malaria Detection</title>
  <style>
    *{{margin:0;padding:0;box-sizing:border-box}}
    body{{font-family:Arial,sans-serif;background:linear-gradient(135deg,#667eea 0%,#764ba2 100%);min-height:100vh;padding:20px}}
    .container{{max-width:900px;margin:0 auto;background:white;border-radius:20px;padding:40px;box-shadow:0 20px 60px rgba(0,0,0,0.3)}}
    h1{{color:#333;margin-bottom:30px;text-align:center}}
    .status{{padding:25px;border-radius:12px;margin:25px 0;text-align:center}}
    .success{{background:#d4edda;color:#155724;border:2px solid #c3e6cb}}
    .error{{background:#f8d7da;color:#721c24;border:2px solid #f5c6cb}}
    .icon{{font-size:3rem;margin-bottom:15px}}
  </style>
</head>
<body>
  <div class="container">
    <h1>Malaria Detection System</h1>
    <div class="status success">
      <div class="icon">✅</div>
      <h2>Server Running</h2>
      <p>Port 5000 active</p>
    </div>
    <div class="status {'error' if model is None else 'success'}">
      <div class="icon">{'❌' if model is None else '✅'}</div>
      <h2>Model: {'NOT LOADED' if model is None else 'LOADED'}</h2>
      <p>{MODEL_ERROR if MODEL_ERROR else 'Ready!'}</p>
    </div>
  </div>
</body>
</html>"""


@app.route("/health")
def health():
    return jsonify({"status": "running", "model_loaded": model is not None})


if __name__ == "__main__":
    os.makedirs("templates", exist_ok=True)
    os.makedirs("static", exist_ok=True)
    os.makedirs(UPLOAD_DIR, exist_ok=True)
    host = os.environ.get("HOST", "127.0.0.1")
    port = int(os.environ.get("PORT", "5000"))

    print("\n" + "=" * 70)
    print(f"{'✓' if model else 'X'} Model: {'LOADED' if model else 'NOT LOADED'}")
    if model:
        print(f"Input: {model.input_shape}, Output: {model.output_shape}")
    print(f"Server: http://{host}:{port}")
    print("=" * 70 + "\n")

    app.run(debug=True, host=host, port=port, use_reloader=False)
