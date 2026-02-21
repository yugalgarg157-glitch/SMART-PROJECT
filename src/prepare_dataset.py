from __future__ import annotations

import argparse
import json
import random
import shutil
from collections import defaultdict
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare plant disease dataset and ensure train/validation folders exist."
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=Path("data/New Plant Diseases Dataset(Augmented)"),
        help="Root folder of the downloaded dataset.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/processed"),
        help="Destination folder for train/valid split.",
    )
    parser.add_argument(
        "--val-split",
        type=float,
        default=0.2,
        help="Validation split used only if a split is not already available.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed for splitting.")
    parser.add_argument(
        "--force-resplit",
        action="store_true",
        help="Re-create output split even if output directories already exist.",
    )
    return parser.parse_args()


def count_images(class_dir: Path) -> int:
    return sum(1 for p in class_dir.iterdir() if p.is_file())


def summarize_split(train_dir: Path, valid_dir: Path) -> dict:
    summary: dict[str, dict[str, int]] = defaultdict(dict)
    classes = sorted(d.name for d in train_dir.iterdir() if d.is_dir())
    for class_name in classes:
        train_count = count_images(train_dir / class_name)
        valid_count = count_images(valid_dir / class_name) if (valid_dir / class_name).exists() else 0
        summary[class_name]["train"] = train_count
        summary[class_name]["valid"] = valid_count
    return summary


def find_existing_split(dataset_root: Path) -> tuple[Path | None, Path | None]:
    train_candidates = ["train", "training"]
    valid_candidates = ["valid", "val", "validation", "test"]

    direct_train = next((dataset_root / name for name in train_candidates if (dataset_root / name).is_dir()), None)
    direct_valid = next((dataset_root / name for name in valid_candidates if (dataset_root / name).is_dir()), None)
    if direct_train and direct_valid:
        return direct_train, direct_valid

    for child in dataset_root.iterdir():
        if not child.is_dir():
            continue
        nested_train = next((child / name for name in train_candidates if (child / name).is_dir()), None)
        nested_valid = next((child / name for name in valid_candidates if (child / name).is_dir()), None)
        if nested_train and nested_valid:
            return nested_train, nested_valid

    return None, None


def split_from_single_directory(source_dir: Path, train_dir: Path, valid_dir: Path, val_split: float, seed: int) -> None:
    random.seed(seed)
    class_dirs = sorted(d for d in source_dir.iterdir() if d.is_dir())
    if not class_dirs:
        raise ValueError(f"No class folders found in {source_dir}")

    for class_dir in class_dirs:
        files = [p for p in class_dir.iterdir() if p.is_file()]
        if not files:
            continue
        random.shuffle(files)
        val_count = max(1, int(len(files) * val_split))
        val_files = files[:val_count]
        train_files = files[val_count:]

        (train_dir / class_dir.name).mkdir(parents=True, exist_ok=True)
        (valid_dir / class_dir.name).mkdir(parents=True, exist_ok=True)

        for src in train_files:
            shutil.copy2(src, train_dir / class_dir.name / src.name)
        for src in val_files:
            shutil.copy2(src, valid_dir / class_dir.name / src.name)


def main() -> None:
    args = parse_args()
    dataset_root = args.dataset_root
    output_dir = args.output_dir
    train_out = output_dir / "train"
    valid_out = output_dir / "valid"

    if not dataset_root.exists():
        raise FileNotFoundError(
            f"Dataset folder not found: {dataset_root}\n"
            "Download the New Plant Diseases Dataset and place it under this path "
            "or pass --dataset-root."
        )

    if args.force_resplit and output_dir.exists():
        shutil.rmtree(output_dir)

    if train_out.exists() and valid_out.exists() and not args.force_resplit:
        print(f"Using existing processed split in {output_dir}")
        train_dir, valid_dir = train_out, valid_out
    else:
        train_dir_src, valid_dir_src = find_existing_split(dataset_root)
        output_dir.mkdir(parents=True, exist_ok=True)

        if train_dir_src and valid_dir_src:
            print(f"Found existing split: train={train_dir_src} valid={valid_dir_src}")
            if train_out.exists():
                shutil.rmtree(train_out)
            if valid_out.exists():
                shutil.rmtree(valid_out)
            shutil.copytree(train_dir_src, train_out)
            shutil.copytree(valid_dir_src, valid_out)
        else:
            print("No pre-existing train/valid split found. Creating a split from dataset root.")
            if train_out.exists():
                shutil.rmtree(train_out)
            if valid_out.exists():
                shutil.rmtree(valid_out)
            split_from_single_directory(dataset_root, train_out, valid_out, args.val_split, args.seed)

        train_dir, valid_dir = train_out, valid_out

    summary = summarize_split(train_dir, valid_dir)
    reports_dir = Path("reports")
    models_dir = Path("models")
    reports_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    class_names = sorted(summary.keys())
    total_train = sum(v["train"] for v in summary.values())
    total_valid = sum(v["valid"] for v in summary.values())

    dataset_summary = {
        "num_classes": len(class_names),
        "total_train_images": total_train,
        "total_valid_images": total_valid,
        "train_dir": str(train_dir),
        "valid_dir": str(valid_dir),
        "classes": summary,
    }

    with (reports_dir / "dataset_summary.json").open("w", encoding="utf-8") as f:
        json.dump(dataset_summary, f, indent=2)
    with (models_dir / "class_names.json").open("w", encoding="utf-8") as f:
        json.dump(class_names, f, indent=2)

    print("Dataset preparation complete.")
    print(f"Classes: {len(class_names)} | Train images: {total_train} | Valid images: {total_valid}")
    print(f"Summary written to {reports_dir / 'dataset_summary.json'}")


if __name__ == "__main__":
    main()
