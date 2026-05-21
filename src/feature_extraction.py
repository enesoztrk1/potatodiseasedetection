"""Feature extraction pipeline using grayscale statistics and HOG."""

import numpy as np
import pandas as pd
from skimage.feature import hog
from tqdm import tqdm

from config import (
    CLASS_NAMES,
    FEATURES_CSV_PATH,
    IMAGE_SIZE,
    PROCESSED_DATASET_DIR,
)
from dataset_preparation import get_image_paths
from preprocessing import preprocess_image, save_processed_image


def extract_hog_features(gray_image):
    """Extract Histogram of Oriented Gradients features."""
    return hog(
        gray_image,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        visualize=False,
        feature_vector=True,
    ).astype(np.float32)


def extract_basic_grayscale_features(gray_image):
    """Extract basic statistical features from a normalized grayscale image."""
    return {
        "gray_mean": float(np.mean(gray_image)),
        "gray_std": float(np.std(gray_image)),
        "gray_min": float(np.min(gray_image)),
        "gray_max": float(np.max(gray_image)),
        "gray_median": float(np.median(gray_image)),
    }


def extract_features_from_image(image_path):
    """Preprocess one image and return a combined feature vector."""
    gray_image, _ = preprocess_image(image_path)
    grayscale_features = extract_basic_grayscale_features(gray_image)
    hog_features = extract_hog_features(gray_image)

    basic_feature_vector = np.array(
        [
            grayscale_features["gray_mean"],
            grayscale_features["gray_std"],
            grayscale_features["gray_min"],
            grayscale_features["gray_max"],
            grayscale_features["gray_median"],
        ],
        dtype=np.float32,
    )

    return np.concatenate([basic_feature_vector, hog_features])


def _expected_hog_feature_count():
    """Calculate the HOG vector length for the configured image size."""
    sample_image = np.zeros(IMAGE_SIZE, dtype=np.float32)
    return len(extract_hog_features(sample_image))


def build_feature_dataset():
    """Build a CSV dataset from raw images using preprocessing and HOG."""
    image_paths = get_image_paths()
    rows = []
    processed_count = 0
    skipped_count = 0

    for image_path, label in tqdm(image_paths, desc="Extracting features"):
        try:
            gray_image, _ = preprocess_image(image_path)
            grayscale_features = extract_basic_grayscale_features(gray_image)
            hog_features = extract_hog_features(gray_image)

            processed_output_path = (
                PROCESSED_DATASET_DIR / label / image_path.name
            )
            save_processed_image(gray_image, processed_output_path)

            row = {
                "image_path": str(image_path),
                "label": label,
                "label_id": CLASS_NAMES.index(label),
                **grayscale_features,
            }

            for index, value in enumerate(hog_features):
                row[f"hog_{index}"] = float(value)

            rows.append(row)
            processed_count += 1
        except (ValueError, IOError, OSError) as error:
            skipped_count += 1
            print(f"Skipping image due to error: {image_path} | {error}")

    if rows:
        dataframe = pd.DataFrame(rows)
    else:
        hog_columns = [
            f"hog_{index}" for index in range(_expected_hog_feature_count())
        ]
        dataframe = pd.DataFrame(
            columns=[
                "image_path",
                "label",
                "label_id",
                "gray_mean",
                "gray_std",
                "gray_min",
                "gray_max",
                "gray_median",
                *hog_columns,
            ]
        )

    FEATURES_CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    dataframe.to_csv(FEATURES_CSV_PATH, index=False)

    print(f"Feature CSV saved to: {FEATURES_CSV_PATH}")
    print(f"Processed images: {processed_count}")
    print(f"Skipped images: {skipped_count}")

    return dataframe
