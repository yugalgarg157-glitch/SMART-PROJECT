from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.preprocessing.image import ImageDataGenerator


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate trained model on validation data.")
    parser.add_argument("--model-path", type=Path, default=Path("models/best_mobilenetv2.keras"))
    parser.add_argument("--valid-dir", type=Path, default=Path("data/processed/valid"))
    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--output-dir", type=Path, default=Path("reports"))
    return parser.parse_args()


def save_confusion_matrix(cm: np.ndarray, labels: list[str], out_path: Path) -> None:
    plt.figure(figsize=(12, 10))
    sns.heatmap(cm, cmap="Blues", annot=False, xticklabels=labels, yticklabels=labels)
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.xticks(rotation=90)
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(out_path, dpi=220)
    plt.close()


def main() -> None:
    args = parse_args()
    if not args.model_path.exists():
        raise FileNotFoundError(f"Model file not found: {args.model_path}")
    if not args.valid_dir.exists():
        raise FileNotFoundError(f"Validation directory not found: {args.valid_dir}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    model = tf.keras.models.load_model(args.model_path)

    valid_gen = ImageDataGenerator(preprocessing_function=preprocess_input)
    valid_data = valid_gen.flow_from_directory(
        args.valid_dir,
        target_size=(args.img_size, args.img_size),
        batch_size=args.batch_size,
        class_mode="categorical",
        shuffle=False,
    )

    loss, accuracy = model.evaluate(valid_data, verbose=1)
    probs = model.predict(valid_data, verbose=1)
    y_pred = np.argmax(probs, axis=1)
    y_true = valid_data.classes

    class_labels = [None] * len(valid_data.class_indices)
    for label, idx in valid_data.class_indices.items():
        class_labels[idx] = label

    report_text = classification_report(y_true, y_pred, target_names=class_labels, digits=4)
    cm = confusion_matrix(y_true, y_pred)

    metrics = {"validation_loss": float(loss), "validation_accuracy": float(accuracy)}
    with (args.output_dir / "evaluation_metrics.json").open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    with (args.output_dir / "classification_report.txt").open("w", encoding="utf-8") as f:
        f.write(report_text)
    save_confusion_matrix(cm, class_labels, args.output_dir / "confusion_matrix.png")

    print(f"Validation loss: {loss:.4f}")
    print(f"Validation accuracy: {accuracy:.4f}")
    print(f"Saved metrics to {args.output_dir / 'evaluation_metrics.json'}")
    print(f"Saved report to {args.output_dir / 'classification_report.txt'}")
    print(f"Saved confusion matrix to {args.output_dir / 'confusion_matrix.png'}")


if __name__ == "__main__":
    main()
