"""Project-wide configuration values."""

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]

RAW_DATASET_DIR = PROJECT_ROOT / "dataset" / "raw"
PROCESSED_DATASET_DIR = PROJECT_ROOT / "dataset" / "processed"
FEATURES_DIR = PROJECT_ROOT / "features"
FEATURES_CSV_PATH = FEATURES_DIR / "hog_grayscale_features.csv"

IMAGE_SIZE = (128, 128)

CLASS_NAMES = [
    "Potato___Early_blight",
    "Potato___Late_blight",
    "Potato___healthy",
]

KAGGLE_DATASET_HANDLE = "faysalmiah1721758/potato-dataset"
