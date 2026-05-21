"""Utilities for preparing and validating the image dataset."""

from pathlib import Path

from config import (
    CLASS_NAMES,
    FEATURES_DIR,
    PROCESSED_DATASET_DIR,
    RAW_DATASET_DIR,
)


SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def create_project_directories():
    """Create dataset, processed, features, and class directories."""
    RAW_DATASET_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DATASET_DIR.mkdir(parents=True, exist_ok=True)
    FEATURES_DIR.mkdir(parents=True, exist_ok=True)

    for class_name in CLASS_NAMES:
        (RAW_DATASET_DIR / class_name).mkdir(parents=True, exist_ok=True)
        (PROCESSED_DATASET_DIR / class_name).mkdir(parents=True, exist_ok=True)

    print("Project directories are ready.")


def _count_images(class_dir: Path):
    """Count supported image files in a class directory."""
    return sum(
        1
        for path in class_dir.iterdir()
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
    )


def check_dataset_structure():
    """Validate raw dataset folders and print image counts by class."""
    missing_dirs = [
        RAW_DATASET_DIR / class_name
        for class_name in CLASS_NAMES
        if not (RAW_DATASET_DIR / class_name).is_dir()
    ]

    if missing_dirs:
        missing_text = "\n".join(f"- {path}" for path in missing_dirs)
        raise FileNotFoundError(
            "Missing expected class folders under dataset/raw:\n"
            f"{missing_text}\n"
            "Please place the dataset folders under dataset/raw."
        )

    print("Dataset structure check:")
    for class_name in CLASS_NAMES:
        class_dir = RAW_DATASET_DIR / class_name
        image_count = _count_images(class_dir)
        print(f"- {class_name}: {image_count} image(s)")


def is_raw_dataset_ready(min_images_per_class=1):
    """Check whether every raw class folder has enough image files."""
    is_ready = True

    print("Raw dataset image counts:")
    for class_name in CLASS_NAMES:
        class_dir = RAW_DATASET_DIR / class_name

        if not class_dir.is_dir():
            print(f"- {class_name}: folder missing")
            is_ready = False
            continue

        image_count = _count_images(class_dir)
        print(f"- {class_name}: {image_count} image(s)")

        if image_count < min_images_per_class:
            is_ready = False

    return is_ready


def get_image_paths():
    """Return all supported image paths with their class labels."""
    image_paths = []

    for class_name in CLASS_NAMES:
        class_dir = RAW_DATASET_DIR / class_name
        if not class_dir.is_dir():
            raise FileNotFoundError(
                f"Expected class folder not found: {class_dir}"
            )

        for image_path in sorted(class_dir.iterdir()):
            if (
                image_path.is_file()
                and image_path.suffix.lower() in SUPPORTED_EXTENSIONS
            ):
                image_paths.append((image_path, class_name))

    return image_paths
