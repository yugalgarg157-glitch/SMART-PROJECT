from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from tensorflow.keras import Model
from tensorflow.keras.applications.mobilenet_v2 import MobileNetV2, preprocess_input
from tensorflow.keras.callbacks import CSVLogger, EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras.layers import Dense, Dropout, GlobalAveragePooling2D, Input
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.preprocessing.image import ImageDataGenerator


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train MobileNetV2 for plant disease classification.")
    parser.add_argument("--train-dir", type=Path, default=Path("data/processed/train"))
    parser.add_argument("--valid-dir", type=Path, default=Path("data/processed/valid"))
    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--fine-tune-layers", type=int, default=40)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model-out", type=Path, default=Path("models/best_mobilenetv2.keras"))
    parser.add_argument("--history-out", type=Path, default=Path("reports/train_history.json"))
    return parser.parse_args()


def build_model(img_size: int, num_classes: int) -> tuple[Model, Model]:
    inputs = Input(shape=(img_size, img_size, 3))
    base_model = MobileNetV2(weights="imagenet", include_top=False, input_tensor=inputs)
    base_model.trainable = False

    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dropout(0.3)(x)
    outputs = Dense(num_classes, activation="softmax")(x)
    model = Model(inputs, outputs)
    return model, base_model


def plot_history(history: dict, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    epochs = range(1, len(history["accuracy"]) + 1)
    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    plt.plot(epochs, history["accuracy"], label="Train Accuracy")
    plt.plot(epochs, history["val_accuracy"], label="Val Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Training vs Validation Accuracy")
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(epochs, history["loss"], label="Train Loss")
    plt.plot(epochs, history["val_loss"], label="Val Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training vs Validation Loss")
    plt.legend()

    plt.tight_layout()
    plt.savefig(output_dir / "training_metrics.png", dpi=220)
    plt.close()


def merge_histories(*histories: tf.keras.callbacks.History) -> dict[str, list[float]]:
    merged: dict[str, list[float]] = {}
    for history in histories:
        if not history:
            continue
        for key, values in history.history.items():
            merged.setdefault(key, []).extend(values)
    return merged


def main() -> None:
    args = parse_args()
    tf.keras.utils.set_random_seed(args.seed)
    np.random.seed(args.seed)

    if not args.train_dir.exists() or not args.valid_dir.exists():
        raise FileNotFoundError("Train/validation directories are missing. Run src/prepare_dataset.py first.")

    args.model_out.parent.mkdir(parents=True, exist_ok=True)
    args.history_out.parent.mkdir(parents=True, exist_ok=True)

    train_gen = ImageDataGenerator(preprocessing_function=preprocess_input)
    valid_gen = ImageDataGenerator(preprocessing_function=preprocess_input)

    train_data = train_gen.flow_from_directory(
        args.train_dir,
        target_size=(args.img_size, args.img_size),
        batch_size=args.batch_size,
        class_mode="categorical",
        shuffle=True,
    )
    valid_data = valid_gen.flow_from_directory(
        args.valid_dir,
        target_size=(args.img_size, args.img_size),
        batch_size=args.batch_size,
        class_mode="categorical",
        shuffle=False,
    )

    class_indices = train_data.class_indices
    idx_to_class = {idx: cls for cls, idx in class_indices.items()}
    class_names = [idx_to_class[i] for i in range(len(idx_to_class))]
    with Path("models/class_indices.json").open("w", encoding="utf-8") as f:
        json.dump(class_indices, f, indent=2)
    with Path("models/class_names.json").open("w", encoding="utf-8") as f:
        json.dump(class_names, f, indent=2)

    model, base_model = build_model(args.img_size, train_data.num_classes)
    model.compile(
        optimizer=Adam(learning_rate=args.learning_rate),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    callbacks = [
        ModelCheckpoint(
            filepath=args.model_out,
            monitor="val_accuracy",
            save_best_only=True,
            verbose=1,
        ),
        EarlyStopping(monitor="val_loss", patience=6, restore_best_weights=True, verbose=1),
        ReduceLROnPlateau(monitor="val_loss", factor=0.2, patience=3, min_lr=1e-6, verbose=1),
        CSVLogger("reports/training_log.csv", append=False),
    ]

    warmup_epochs = max(1, min(3, args.epochs // 2))
    print(f"Phase 1: Training classifier head for {warmup_epochs} epoch(s)")
    history_warmup = model.fit(
        train_data,
        validation_data=valid_data,
        epochs=warmup_epochs,
        callbacks=callbacks,
        verbose=1,
    )

    if args.epochs > warmup_epochs:
        print("Phase 2: Fine-tuning top layers of MobileNetV2")
        base_model.trainable = True
        for layer in base_model.layers[:-args.fine_tune_layers]:
            layer.trainable = False
        for layer in base_model.layers:
            if isinstance(layer, tf.keras.layers.BatchNormalization):
                layer.trainable = False

        model.compile(
            optimizer=Adam(learning_rate=args.learning_rate * 0.1),
            loss="categorical_crossentropy",
            metrics=["accuracy"],
        )
        history_finetune = model.fit(
            train_data,
            validation_data=valid_data,
            epochs=args.epochs,
            initial_epoch=warmup_epochs,
            callbacks=callbacks,
            verbose=1,
        )
    else:
        history_finetune = None

    history = merge_histories(history_warmup, history_finetune)
    with args.history_out.open("w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    plot_history(history, Path("reports"))

    val_loss, val_acc = model.evaluate(valid_data, verbose=1)
    print(f"Validation loss: {val_loss:.4f}")
    print(f"Validation accuracy: {val_acc:.4f}")
    print(f"Best model saved to {args.model_out}")


if __name__ == "__main__":
    main()
