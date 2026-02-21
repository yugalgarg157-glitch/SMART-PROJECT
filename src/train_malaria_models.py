from __future__ import annotations

import argparse
import json
import shutil
import zipfile
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import tensorflow as tf
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from tensorflow.keras import Model
from tensorflow.keras.applications import EfficientNetB0, MobileNetV2
from tensorflow.keras.applications.efficientnet import preprocess_input as efficientnet_preprocess
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input as mobilenet_preprocess
from tensorflow.keras.callbacks import CSVLogger, EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras.layers import Conv2D, Dense, Dropout, Flatten, GlobalAveragePooling2D, Input, MaxPooling2D
from tensorflow.keras.models import Sequential
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.preprocessing.image import ImageDataGenerator

IMAGE_EXTS = {".png", ".jpg", ".jpeg"}


@dataclass
class Config:
    data_dir: Path
    parasitized_zip: Path
    uninfected_zip: Path
    img_size: int
    batch_size: int
    epochs: int
    validation_split: float
    learning_rate: float
    seed: int
    checkpoint_dir: Path
    report_dir: Path
    model_save_path: Path


def parse_args() -> Config:
    parser = argparse.ArgumentParser(description="Train and compare CustomCNN, MobileNetV2, and EfficientNetB0 on malaria data.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/malaria"))
    parser.add_argument("--parasitized-zip", type=Path, default=Path("data/parasitized.zip"))
    parser.add_argument("--uninfected-zip", type=Path, default=Path("data/uninfected.zip"))
    parser.add_argument("--img-size", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--validation-split", type=float, default=0.2)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("models/malaria"))
    parser.add_argument("--report-dir", type=Path, default=Path("reports/malaria"))
    parser.add_argument("--model-save-path", type=Path, default=Path("models/best_malaria_model_fixed.keras"))
    args = parser.parse_args()
    return Config(
        data_dir=args.data_dir,
        parasitized_zip=args.parasitized_zip,
        uninfected_zip=args.uninfected_zip,
        img_size=args.img_size,
        batch_size=args.batch_size,
        epochs=args.epochs,
        validation_split=args.validation_split,
        learning_rate=args.learning_rate,
        seed=args.seed,
        checkpoint_dir=args.checkpoint_dir,
        report_dir=args.report_dir,
        model_save_path=args.model_save_path,
    )


def has_images(folder: Path) -> bool:
    if not folder.exists():
        return False
    return any(p.is_file() and p.suffix.lower() in IMAGE_EXTS for p in folder.rglob("*"))


def extract_zip_if_needed(zip_path: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    if has_images(out_dir):
        print(f"{out_dir} already contains images. Skipping extraction.")
        return
    if not zip_path.exists():
        print(f"Warning: Zip file not found: {zip_path}")
        return

    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(out_dir)
    print(f"Extracted {zip_path} -> {out_dir}")


def prepare_data_layout(config: Config) -> None:
    parasitized_dir = config.data_dir / "Parasitized"
    uninfected_dir = config.data_dir / "Uninfected"
    config.data_dir.mkdir(parents=True, exist_ok=True)

    extract_zip_if_needed(config.parasitized_zip, parasitized_dir)
    extract_zip_if_needed(config.uninfected_zip, uninfected_dir)

    if not has_images(parasitized_dir) or not has_images(uninfected_dir):
        raise FileNotFoundError(
            "Expected images in both class folders.\n"
            f"Checked: {parasitized_dir} and {uninfected_dir}\n"
            "Provide valid zip paths or place images directly under these folders."
        )


def list_class_images(class_dir: Path) -> list[Path]:
    return sorted([p for p in class_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS])


def analyze_dataset(config: Config) -> None:
    parasitized_files = list_class_images(config.data_dir / "Parasitized")
    uninfected_files = list_class_images(config.data_dir / "Uninfected")
    total = len(parasitized_files) + len(uninfected_files)

    print("\n" + "=" * 50)
    print("DATASET ANALYSIS")
    print("=" * 50)
    print(f"Total Parasitized Images: {len(parasitized_files)}")
    print(f"Total Uninfected Images: {len(uninfected_files)}")
    print(f"Total Images: {total}")
    if total > 0:
        print(f"Class Balance: {len(parasitized_files) / total * 100:.2f}% Parasitized")

    dims = []
    for image_path in parasitized_files + uninfected_files:
        with Image.open(image_path) as img:
            dims.append(img.size)

    dims_array = np.array(dims)
    stats = {
        "parasitized_count": len(parasitized_files),
        "uninfected_count": len(uninfected_files),
        "total_count": total,
        "parasitized_ratio": float(len(parasitized_files) / total) if total else 0.0,
        "avg_dimensions_wh": dims_array.mean(axis=0).tolist(),
        "min_dimensions_wh": dims_array.min(axis=0).tolist(),
        "max_dimensions_wh": dims_array.max(axis=0).tolist(),
    }

    print(f"Average dimensions: {np.round(dims_array.mean(axis=0), 2)}")
    print(f"Min dimensions: {dims_array.min(axis=0)}")
    print(f"Max dimensions: {dims_array.max(axis=0)}")

    config.report_dir.mkdir(parents=True, exist_ok=True)
    with (config.report_dir / "dataset_stats.json").open("w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)

    plt.figure(figsize=(5, 4))
    sns.barplot(x=["Parasitized", "Uninfected"], y=[len(parasitized_files), len(uninfected_files)], hue=["Parasitized", "Uninfected"], legend=False)
    plt.title("Class Distribution")
    plt.ylabel("Image Count")
    plt.tight_layout()
    plt.savefig(config.report_dir / "class_distribution.png", dpi=220)
    plt.close()

    fig, axes = plt.subplots(2, 5, figsize=(12, 5))
    fig.suptitle("Sample Images", fontsize=14)
    sample_groups = [
        ("Parasitized", parasitized_files[:5]),
        ("Uninfected", uninfected_files[:5]),
    ]
    for i, (class_name, files) in enumerate(sample_groups):
        for j in range(5):
            ax = axes[i, j]
            ax.axis("off")
            if j < len(files):
                with Image.open(files[j]) as img:
                    ax.imshow(img.convert("RGB"))
            if j == 0:
                ax.set_title(class_name, loc="left")
    plt.tight_layout()
    plt.savefig(config.report_dir / "sample_images.png", dpi=220)
    plt.close()


def get_preprocessor(model_name: str):
    if model_name == "CustomCNN":
        return lambda x: x / 255.0
    if model_name == "MobileNetV2":
        return mobilenet_preprocess
    if model_name == "EfficientNetB0":
        return efficientnet_preprocess
    raise ValueError(f"Unsupported model name: {model_name}")


def create_data_generators(config: Config, model_name: str):
    preprocessor = get_preprocessor(model_name)
    train_datagen = ImageDataGenerator(
        preprocessing_function=preprocessor,
        validation_split=config.validation_split,
        rotation_range=20,
        width_shift_range=0.2,
        height_shift_range=0.2,
        shear_range=0.2,
        zoom_range=0.2,
        horizontal_flip=True,
        fill_mode="nearest",
    )
    val_datagen = ImageDataGenerator(preprocessing_function=preprocessor, validation_split=config.validation_split)

    train_gen = train_datagen.flow_from_directory(
        directory=config.data_dir,
        classes=["Parasitized", "Uninfected"],
        target_size=(config.img_size, config.img_size),
        batch_size=config.batch_size,
        class_mode="binary",
        subset="training",
        shuffle=True,
        seed=config.seed,
    )
    val_gen = val_datagen.flow_from_directory(
        directory=config.data_dir,
        classes=["Parasitized", "Uninfected"],
        target_size=(config.img_size, config.img_size),
        batch_size=config.batch_size,
        class_mode="binary",
        subset="validation",
        shuffle=False,
        seed=config.seed,
    )

    print(f"\nTraining samples: {train_gen.samples}")
    print(f"Validation samples: {val_gen.samples}")
    print(f"Class indices: {train_gen.class_indices}")
    return train_gen, val_gen


def compile_model(model: Model, learning_rate: float) -> None:
    model.compile(
        optimizer=Adam(learning_rate=learning_rate),
        loss="binary_crossentropy",
        metrics=[
            "accuracy",
            tf.keras.metrics.Precision(name="precision"),
            tf.keras.metrics.Recall(name="recall"),
            tf.keras.metrics.AUC(name="auc"),
        ],
    )


def create_custom_cnn(img_size: int, learning_rate: float) -> Model:
    model = Sequential(
        [
            Input(shape=(img_size, img_size, 3)),
            Conv2D(32, (3, 3), activation="relu", padding="same"),
            MaxPooling2D((2, 2)),
            Conv2D(64, (3, 3), activation="relu", padding="same"),
            MaxPooling2D((2, 2)),
            Conv2D(128, (3, 3), activation="relu", padding="same"),
            MaxPooling2D((2, 2)),
            Flatten(),
            Dense(256, activation="relu"),
            Dropout(0.4),
            Dense(1, activation="sigmoid"),
        ]
    )
    compile_model(model, learning_rate)
    return model


def create_transfer_model(model_name: str, img_size: int, learning_rate: float) -> tuple[Model, Model]:
    inputs = Input(shape=(img_size, img_size, 3))
    if model_name == "MobileNetV2":
        base_model = MobileNetV2(weights="imagenet", include_top=False, input_tensor=inputs)
    elif model_name == "EfficientNetB0":
        base_model = EfficientNetB0(weights="imagenet", include_top=False, input_tensor=inputs)
    else:
        raise ValueError(f"Unsupported transfer model: {model_name}")

    base_model.trainable = False
    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dense(256, activation="relu")(x)
    x = Dropout(0.3)(x)
    outputs = Dense(1, activation="sigmoid")(x)
    model = Model(inputs, outputs)
    compile_model(model, learning_rate)
    return model, base_model


def merge_histories(*histories: tf.keras.callbacks.History | None) -> dict[str, list[float]]:
    merged: dict[str, list[float]] = {}
    for history in histories:
        if history is None:
            continue
        for key, values in history.history.items():
            merged.setdefault(key, []).extend(values)
    return merged


def make_callbacks(config: Config, model_name: str):
    checkpoint_path = config.checkpoint_dir / f"{model_name}_best.keras"
    callbacks = [
        ModelCheckpoint(filepath=checkpoint_path, monitor="val_accuracy", mode="max", save_best_only=True, verbose=1),
        EarlyStopping(monitor="val_accuracy", mode="max", patience=8, restore_best_weights=True, verbose=1),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-6, verbose=1),
        CSVLogger(config.report_dir / f"{model_name}_training_log.csv", append=False),
    ]
    return callbacks, checkpoint_path


def train_model(
    config: Config,
    model_name: str,
    model: Model,
    train_gen,
    val_gen,
    base_model: Model | None = None,
) -> tuple[dict[str, list[float]], Path]:
    callbacks, checkpoint_path = make_callbacks(config, model_name)

    if base_model is None:
        history = model.fit(train_gen, validation_data=val_gen, epochs=config.epochs, callbacks=callbacks, verbose=1)
        return history.history, checkpoint_path

    warmup_epochs = min(config.epochs, max(3, min(8, config.epochs // 3)))
    history_warmup = model.fit(train_gen, validation_data=val_gen, epochs=warmup_epochs, callbacks=callbacks, verbose=1)

    if config.epochs > warmup_epochs:
        base_model.trainable = True
        for layer in base_model.layers[:-30]:
            layer.trainable = False
        for layer in base_model.layers:
            if isinstance(layer, tf.keras.layers.BatchNormalization):
                layer.trainable = False

        compile_model(model, config.learning_rate * 0.1)
        history_finetune = model.fit(
            train_gen,
            validation_data=val_gen,
            initial_epoch=warmup_epochs,
            epochs=config.epochs,
            callbacks=callbacks,
            verbose=1,
        )
    else:
        history_finetune = None

    return merge_histories(history_warmup, history_finetune), checkpoint_path


def save_history_plot(history: dict[str, list[float]], model_name: str, report_dir: Path) -> None:
    epochs = range(1, len(history["accuracy"]) + 1)
    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    plt.plot(epochs, history["accuracy"], label="Train Accuracy")
    plt.plot(epochs, history["val_accuracy"], label="Val Accuracy")
    plt.title(f"{model_name} - Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(epochs, history["loss"], label="Train Loss")
    plt.plot(epochs, history["val_loss"], label="Val Loss")
    plt.title(f"{model_name} - Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()

    plt.tight_layout()
    plt.savefig(report_dir / f"{model_name}_history.png", dpi=220)
    plt.close()


def evaluate_model(model: Model, model_name: str, val_gen, report_dir: Path) -> dict[str, float]:
    val_gen.reset()
    scores = model.evaluate(val_gen, verbose=1)
    val_loss, val_accuracy, val_precision, val_recall, val_auc = [float(x) for x in scores]

    val_gen.reset()
    y_prob = model.predict(val_gen, verbose=1).ravel()
    y_pred = (y_prob >= 0.5).astype(int)
    y_true = val_gen.classes

    report = classification_report(y_true, y_pred, target_names=["Parasitized", "Uninfected"], digits=4)
    cm = confusion_matrix(y_true, y_pred)

    try:
        roc_auc = float(roc_auc_score(y_true, y_prob))
    except ValueError:
        roc_auc = float("nan")

    with (report_dir / f"{model_name}_classification_report.txt").open("w", encoding="utf-8") as f:
        f.write(report)

    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=["Parasitized", "Uninfected"], yticklabels=["Parasitized", "Uninfected"])
    plt.title(f"{model_name} - Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.tight_layout()
    plt.savefig(report_dir / f"{model_name}_confusion_matrix.png", dpi=220)
    plt.close()

    print("\n" + "=" * 50)
    print("MODEL EVALUATION")
    print("=" * 50)
    print(report)

    return {
        "val_loss": val_loss,
        "val_accuracy": val_accuracy,
        "val_precision": val_precision,
        "val_recall": val_recall,
        "val_auc_metric": val_auc,
        "roc_auc": roc_auc,
    }


def main() -> None:
    config = parse_args()
    tf.keras.utils.set_random_seed(config.seed)
    np.random.seed(config.seed)

    config.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    config.report_dir.mkdir(parents=True, exist_ok=True)
    config.model_save_path.parent.mkdir(parents=True, exist_ok=True)

    prepare_data_layout(config)
    analyze_dataset(config)

    models_to_train = ["CustomCNN", "MobileNetV2", "EfficientNetB0"]
    results: dict[str, dict[str, float | str]] = {}

    for model_name in models_to_train:
        print("\n" + "=" * 50)
        print(f"Training {model_name}")
        print("=" * 50)
        train_gen, val_gen = create_data_generators(config, model_name)

        if model_name == "CustomCNN":
            model = create_custom_cnn(config.img_size, config.learning_rate)
            base_model = None
        else:
            model, base_model = create_transfer_model(model_name, config.img_size, config.learning_rate)

        print(f"\n{model_name} Summary:")
        model.summary()

        history, checkpoint_path = train_model(config, model_name, model, train_gen, val_gen, base_model=base_model)
        save_history_plot(history, model_name, config.report_dir)
        metrics = evaluate_model(model, model_name, val_gen, config.report_dir)

        results[model_name] = {
            "val_accuracy": metrics["val_accuracy"],
            "roc_auc": metrics["roc_auc"],
            "checkpoint_path": str(checkpoint_path),
        }

    print("\n" + "=" * 50)
    print("MODEL COMPARISON")
    print("=" * 50)
    comparison_df = pd.DataFrame(
        {
            "Model": list(results.keys()),
            "Validation Accuracy": [results[m]["val_accuracy"] for m in results.keys()],
            "ROC AUC": [results[m]["roc_auc"] for m in results.keys()],
        }
    )
    print(comparison_df)
    comparison_df.to_csv(config.report_dir / "model_comparison.csv", index=False)

    if comparison_df.empty:
        print("\nNo models were successfully trained and evaluated.")
        return

    best_model_name = comparison_df.loc[comparison_df["Validation Accuracy"].idxmax(), "Model"]
    best_score = float(results[best_model_name]["val_accuracy"])
    best_roc_auc = float(results[best_model_name]["roc_auc"])
    best_checkpoint_path = Path(str(results[best_model_name]["checkpoint_path"]))

    print(f"\nBest Model: {best_model_name}")
    print(f"Validation Accuracy: {best_score:.4f}")
    print(f"ROC AUC: {best_roc_auc:.4f}")

    if best_checkpoint_path.exists():
        shutil.copy2(best_checkpoint_path, config.model_save_path)
        print(f"\nBest model saved as: {config.model_save_path}")
    else:
        print(f"\nWarning: Best model checkpoint '{best_checkpoint_path}' not found. Skipping save.")

    with (config.report_dir / "best_model_summary.json").open("w", encoding="utf-8") as f:
        json.dump(
            {
                "best_model_name": best_model_name,
                "validation_accuracy": best_score,
                "roc_auc": best_roc_auc,
                "best_checkpoint_path": str(best_checkpoint_path),
                "saved_model_path": str(config.model_save_path),
            },
            f,
            indent=2,
        )


if __name__ == "__main__":
    main()
