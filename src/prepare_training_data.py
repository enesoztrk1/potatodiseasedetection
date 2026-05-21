"""Prepare balanced feature CSV files and train/validation/test splits."""

import pandas as pd
from sklearn.model_selection import train_test_split

from config import FEATURES_CSV_PATH, FEATURES_DIR


BALANCED_CSV_PATH = FEATURES_DIR / "hog_grayscale_features_balanced.csv"
TRAIN_CSV_PATH = FEATURES_DIR / "train_features.csv"
VAL_CSV_PATH = FEATURES_DIR / "val_features.csv"
TEST_CSV_PATH = FEATURES_DIR / "test_features.csv"


def load_feature_dataset():
    """Load the generated HOG and grayscale feature dataset."""
    if not FEATURES_CSV_PATH.exists():
        raise FileNotFoundError(
            f"Feature CSV not found: {FEATURES_CSV_PATH}. "
            "Run feature extraction before preparing training data."
        )

    return pd.read_csv(FEATURES_CSV_PATH)


def print_class_distribution(dataframe, title):
    """Print class counts based on the label column."""
    print(title)
    print(dataframe["label"].value_counts().sort_index())


def create_balanced_dataset(dataframe, random_state=42):
    """Undersample all classes to the smallest class count."""
    print_class_distribution(dataframe, "Original class distribution:")

    min_class_count = dataframe["label"].value_counts().min()
    balanced_df = (
        dataframe.groupby("label", group_keys=False)
        .sample(n=min_class_count, random_state=random_state)
        .sample(frac=1, random_state=random_state)
        .reset_index(drop=True)
    )

    print(f"Minimum class count selected: {min_class_count}")
    print_class_distribution(balanced_df, "Balanced class distribution:")

    return balanced_df


def split_features_and_labels(dataframe):
    """Split metadata columns from numeric feature columns."""
    metadata_columns = ["image_path", "label", "label_id"]
    feature_df = dataframe.drop(columns=metadata_columns)
    x_features = feature_df.select_dtypes(include="number")
    y_labels = dataframe["label_id"]

    return x_features, y_labels


def create_train_val_test_split(dataframe, random_state=42):
    """Create stratified 70/15/15 train, validation, and test splits."""
    train_df, temp_df = train_test_split(
        dataframe,
        test_size=0.30,
        random_state=random_state,
        stratify=dataframe["label_id"],
    )
    val_df, test_df = train_test_split(
        temp_df,
        test_size=0.50,
        random_state=random_state,
        stratify=temp_df["label_id"],
    )

    return (
        train_df.reset_index(drop=True),
        val_df.reset_index(drop=True),
        test_df.reset_index(drop=True),
    )


def save_split_datasets(balanced_df, train_df, val_df, test_df):
    """Save balanced and split feature datasets as CSV files."""
    FEATURES_DIR.mkdir(parents=True, exist_ok=True)

    balanced_df.to_csv(BALANCED_CSV_PATH, index=False)
    train_df.to_csv(TRAIN_CSV_PATH, index=False)
    val_df.to_csv(VAL_CSV_PATH, index=False)
    test_df.to_csv(TEST_CSV_PATH, index=False)

    return {
        "balanced": BALANCED_CSV_PATH,
        "train": TRAIN_CSV_PATH,
        "validation": VAL_CSV_PATH,
        "test": TEST_CSV_PATH,
    }


def _print_dataset_summary(name, path, dataframe):
    """Print path, shape, and class distribution for one dataset."""
    print(f"{name} CSV path: {path}")
    print(f"{name} shape: {dataframe.shape}")
    print_class_distribution(dataframe, f"{name} class distribution:")


def prepare_training_data():
    """Create balanced feature data and train/validation/test CSV files."""
    dataframe = load_feature_dataset()
    print(f"Loaded feature dataset: {FEATURES_CSV_PATH}")
    print(f"Original shape: {dataframe.shape}")
    print_class_distribution(dataframe, "Original class distribution:")

    balanced_df = create_balanced_dataset(dataframe)
    train_df, val_df, test_df = create_train_val_test_split(balanced_df)
    output_paths = save_split_datasets(
        balanced_df, train_df, val_df, test_df
    )

    print("Training data preparation completed.")
    _print_dataset_summary(
        "Balanced", output_paths["balanced"], balanced_df
    )
    _print_dataset_summary("Train", output_paths["train"], train_df)
    _print_dataset_summary(
        "Validation", output_paths["validation"], val_df
    )
    _print_dataset_summary("Test", output_paths["test"], test_df)

    return balanced_df, train_df, val_df, test_df
