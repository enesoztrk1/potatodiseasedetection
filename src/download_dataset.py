"""Download the KaggleHub dataset and prepare the raw image folders."""

from pathlib import Path
import shutil

import kagglehub

from config import CLASS_NAMES, KAGGLE_DATASET_HANDLE, RAW_DATASET_DIR
from dataset_preparation import SUPPORTED_EXTENSIONS, create_project_directories


def download_dataset_with_kagglehub():
    """Download the configured KaggleHub dataset and return its local path."""
    downloaded_path = Path(kagglehub.dataset_download(KAGGLE_DATASET_HANDLE))
    print(f"Path to dataset files: {downloaded_path}")

    if not downloaded_path.exists():
        raise FileNotFoundError(
            f"KaggleHub returned a path that does not exist: {downloaded_path}"
        )

    return downloaded_path


def normalize_class_name(folder_name):
    """Convert a dataset folder name to a standard project class name."""
    normalized = folder_name.lower()
    normalized = normalized.replace("_", " ")
    normalized = normalized.replace("-", " ")
    normalized = " ".join(normalized.split())

    if "early" in normalized and "blight" in normalized:
        return "Potato___Early_blight"

    if "late" in normalized and "blight" in normalized:
        return "Potato___Late_blight"

    if "healthy" in normalized:
        return "Potato___healthy"

    return None


def find_image_class_folders(downloaded_path):
    """Find folders that directly contain supported images."""
    downloaded_path = Path(downloaded_path)
    folder_map = {}

    for path in downloaded_path.rglob("*"):
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS:
            folder_map[path.parent] = folder_map.get(path.parent, 0) + 1

    class_folders = []
    print("Detected image folders:")

    for folder_path in sorted(folder_map):
        normalized_class_name = normalize_class_name(folder_path.name)
        image_count = folder_map[folder_path]
        status = normalized_class_name or "unrecognized"

        print(f"- {folder_path} | {status} | {image_count} image(s)")
        class_folders.append(
            {
                "folder_path": folder_path,
                "normalized_class_name": normalized_class_name,
                "image_count": image_count,
            }
        )

    if not class_folders:
        print(f"No supported image folders found under: {downloaded_path}")

    return class_folders


def _make_unique_destination_path(destination_dir, source_path):
    """Return a destination path without overwriting existing files."""
    destination_path = destination_dir / source_path.name

    if not destination_path.exists():
        return destination_path

    index = 1
    while True:
        candidate_path = (
            destination_dir
            / f"{source_path.stem}_{index}{source_path.suffix}"
        )

        if not candidate_path.exists():
            return candidate_path

        index += 1


def _was_source_already_copied(destination_dir, source_path):
    """Check likely duplicate copies using filename pattern and file size."""
    source_size = source_path.stat().st_size

    for destination_path in destination_dir.glob(
        f"{source_path.stem}*{source_path.suffix}"
    ):
        if (
            destination_path.is_file()
            and destination_path.stat().st_size == source_size
        ):
            return True

    return False


def prepare_raw_dataset_from_download(downloaded_path):
    """Copy recognized downloaded images into dataset/raw class folders."""
    create_project_directories()
    copied_counts = {class_name: 0 for class_name in CLASS_NAMES}
    class_folders = find_image_class_folders(downloaded_path)

    print("Preparing raw dataset folders...")
    for folder_info in class_folders:
        standard_class_name = folder_info["normalized_class_name"]

        if standard_class_name not in CLASS_NAMES:
            print(f"Skipping unrecognized folder: {folder_info['folder_path']}")
            continue

        destination_dir = RAW_DATASET_DIR / standard_class_name
        destination_dir.mkdir(parents=True, exist_ok=True)

        for source_path in sorted(folder_info["folder_path"].iterdir()):
            if (
                not source_path.is_file()
                or source_path.suffix.lower() not in SUPPORTED_EXTENSIONS
            ):
                continue

            if _was_source_already_copied(destination_dir, source_path):
                continue

            destination_path = _make_unique_destination_path(
                destination_dir, source_path
            )
            shutil.copy2(source_path, destination_path)
            copied_counts[standard_class_name] += 1

    print("Copied image counts:")
    for class_name, copied_count in copied_counts.items():
        print(f"- {class_name}: {copied_count} new image(s)")

    return copied_counts


def download_and_prepare_dataset():
    """Download the dataset and copy recognized images to dataset/raw."""
    downloaded_path = download_dataset_with_kagglehub()
    copied_counts = prepare_raw_dataset_from_download(downloaded_path)

    print("Dataset preparation summary:")
    for class_name, copied_count in copied_counts.items():
        print(f"- {class_name}: {copied_count} new image(s)")

    return copied_counts
