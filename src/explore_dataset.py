from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from PIL import Image


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Explore and visualize plant disease dataset.")
    parser.add_argument(
        "--train-dir",
        type=Path,
        default=Path("data/processed/train"),
        help="Training folder with class sub-directories.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("reports"),
        help="Folder where charts will be saved.",
    )
    parser.add_argument("--samples-per-class", type=int, default=2, help="Number of sample images per class.")
    return parser.parse_args()


def class_distribution(train_dir: Path) -> Counter:
    counts: Counter = Counter()
    for class_dir in sorted(d for d in train_dir.iterdir() if d.is_dir()):
        counts[class_dir.name] = sum(1 for p in class_dir.iterdir() if p.is_file())
    return counts


def save_distribution_plot(counts: Counter, output_dir: Path) -> None:
    labels = list(counts.keys())
    values = list(counts.values())
    plt.figure(figsize=(16, 7))
    sns.barplot(x=labels, y=values, hue=labels, palette="viridis", legend=False)
    plt.xticks(rotation=90)
    plt.title("Training Set Class Distribution")
    plt.xlabel("Class")
    plt.ylabel("Image Count")
    plt.tight_layout()
    plt.savefig(output_dir / "class_distribution.png", dpi=220)
    plt.close()


def save_sample_grid(train_dir: Path, output_dir: Path, samples_per_class: int) -> None:
    class_dirs = sorted(d for d in train_dir.iterdir() if d.is_dir())
    if not class_dirs:
        raise ValueError(f"No class directories found in {train_dir}")

    rows = len(class_dirs)
    cols = samples_per_class
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 2.2 * rows))
    axes = np.array(axes, dtype=object)
    if rows == 1:
        axes = np.expand_dims(axes, axis=0)
    if cols == 1:
        axes = np.expand_dims(axes, axis=1)

    for row_idx, class_dir in enumerate(class_dirs):
        images = [p for p in class_dir.iterdir() if p.is_file()][:samples_per_class]
        for col_idx in range(cols):
            ax = axes[row_idx, col_idx]
            ax.axis("off")
            if col_idx < len(images):
                img = Image.open(images[col_idx]).convert("RGB")
                ax.imshow(img)
            if col_idx == 0:
                ax.set_title(class_dir.name, fontsize=9, loc="left")
    plt.suptitle("Sample Images Per Class", y=1.002)
    plt.tight_layout()
    plt.savefig(output_dir / "sample_images.png", dpi=220, bbox_inches="tight")
    plt.close()


def main() -> None:
    args = parse_args()
    if not args.train_dir.exists():
        raise FileNotFoundError(f"Training directory not found: {args.train_dir}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    counts = class_distribution(args.train_dir)
    if not counts:
        raise ValueError(f"No classes found in {args.train_dir}")

    save_distribution_plot(counts, args.output_dir)
    save_sample_grid(args.train_dir, args.output_dir, args.samples_per_class)
    print(f"Saved class distribution plot to {args.output_dir / 'class_distribution.png'}")
    print(f"Saved sample image grid to {args.output_dir / 'sample_images.png'}")


if __name__ == "__main__":
    main()
