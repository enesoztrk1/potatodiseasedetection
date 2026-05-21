"""Image preprocessing functions for grayscale feature extraction."""

import cv2
import numpy as np

from config import IMAGE_SIZE


def read_image(image_path):
    """Read an image from disk with OpenCV."""
    image = cv2.imread(str(image_path))

    if image is None:
        raise ValueError(f"Image could not be read: {image_path}")

    return image


def resize_image(image, size=IMAGE_SIZE):
    """Resize an image to the configured size."""
    return cv2.resize(image, size, interpolation=cv2.INTER_AREA)


def convert_to_grayscale(image):
    """Convert a BGR image to grayscale."""
    if len(image.shape) == 2:
        return image

    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def normalize_image(image):
    """Normalize image pixels from 0-255 to 0-1 as float32."""
    return (image.astype(np.float32) / 255.0).astype(np.float32)


def preprocess_image(image_path):
    """Apply reading, resizing, grayscale conversion, and normalization."""
    image = read_image(image_path)
    resized_image = resize_image(image, IMAGE_SIZE)
    gray_image = convert_to_grayscale(resized_image)
    normalized_gray_image = normalize_image(gray_image)

    return normalized_gray_image, resized_image


def save_processed_image(processed_image, output_path):
    """Save a normalized image after converting it back to 0-255."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    image_to_save = np.clip(processed_image * 255.0, 0, 255).astype(np.uint8)
    success = cv2.imwrite(str(output_path), image_to_save)

    if not success:
        raise IOError(f"Processed image could not be saved: {output_path}")
