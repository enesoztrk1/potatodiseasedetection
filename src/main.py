"""Run dataset download, preprocessing, and feature extraction commands."""

import argparse

from dataset_preparation import (
    check_dataset_structure,
    create_project_directories,
    is_raw_dataset_ready,
)
from download_dataset import download_and_prepare_dataset
from feature_extraction import build_feature_dataset
from prepare_training_data import prepare_training_data


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Prepare potato leaf data and extract HOG features."
    )
    parser.add_argument(
        "--download-only",
        action="store_true",
        help="Only download and prepare the raw dataset.",
    )
    parser.add_argument(
        "--features-only",
        action="store_true",
        help="Only run feature extraction from the existing raw dataset.",
    )
    parser.add_argument(
        "--prepare-training-data",
        action="store_true",
        help="Only prepare balanced feature CSV files and data splits.",
    )

    return parser.parse_args()


def main():
    """Execute the selected pipeline mode."""
    args = parse_args()

    selected_modes = [
        args.download_only,
        args.features_only,
        args.prepare_training_data,
    ]
    if sum(selected_modes) > 1:
        raise ValueError(
            "Only one mode can be used at a time: --download-only, "
            "--features-only, or --prepare-training-data."
        )

    print("Proje klasorleri hazirlaniyor...")
    create_project_directories()

    if args.download_only:
        print("Dataset hazirlaniyor...")
        download_and_prepare_dataset()
        check_dataset_structure()
        return

    if args.features_only:
        print("Raw dataset kontrol ediliyor...")
        if not is_raw_dataset_ready(min_images_per_class=1):
            raise FileNotFoundError(
                "Raw dataset eksik veya bos. Once dataset/raw altina "
                "goruntuleri ekleyin ya da --download-only calistirin."
            )

        check_dataset_structure()
        print("Feature extraction basliyor...")
        build_feature_dataset()
        print("CSV olusturuldu.")
        return

    if args.prepare_training_data:
        print("Training data hazirlaniyor...")
        prepare_training_data()
        print("Training data CSV dosyalari olusturuldu.")
        return

    print("Raw dataset kontrol ediliyor...")
    if not is_raw_dataset_ready(min_images_per_class=1):
        print("Dataset hazir degil, KaggleHub ile indiriliyor...")
        print("Dataset hazirlaniyor...")
        download_and_prepare_dataset()

    check_dataset_structure()
    print("Feature extraction basliyor...")
    build_feature_dataset()
    print("CSV olusturuldu.")


if __name__ == "__main__":
    main()
