from typing import Callable, Dict

import cv2
import numpy as np


def original(image: np.ndarray) -> np.ndarray:
    return image


def grayscale(image: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def upscale(image: np.ndarray, scale: float = 2.0) -> np.ndarray:
    height, width = image.shape[:2]
    return cv2.resize(
        image,
        (max(1, int(width * scale)), max(1, int(height * scale))),
        interpolation=cv2.INTER_CUBIC,
    )


def clahe(image: np.ndarray) -> np.ndarray:
    gray = grayscale(image) if image.ndim == 3 else image
    return cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)


def gaussian_blur(image: np.ndarray) -> np.ndarray:
    return cv2.GaussianBlur(image, (5, 5), 0)


def median_filter(image: np.ndarray) -> np.ndarray:
    return cv2.medianBlur(image, 5)


def sharpen(image: np.ndarray) -> np.ndarray:
    kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], dtype=np.float32)
    return cv2.filter2D(image, -1, kernel)


def otsu_threshold(image: np.ndarray) -> np.ndarray:
    gray = grayscale(image) if image.ndim == 3 else image
    _, result = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return result


def adaptive_threshold(image: np.ndarray) -> np.ndarray:
    gray = grayscale(image) if image.ndim == 3 else image
    return cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 5
    )


def rotate_90(image: np.ndarray) -> np.ndarray:
    return cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)


def rotate_180(image: np.ndarray) -> np.ndarray:
    return cv2.rotate(image, cv2.ROTATE_180)


def rotate_270(image: np.ndarray) -> np.ndarray:
    return cv2.rotate(image, cv2.ROTATE_90_COUNTERCLOCKWISE)


def preprocess_variants(
    image: np.ndarray, enabled: Dict[str, bool]
) -> list[tuple[str, np.ndarray]]:
    functions: Dict[str, Callable[[np.ndarray], np.ndarray]] = {
        "original": original,
        "grayscale": grayscale,
        "upscale": upscale,
        "clahe": clahe,
        "gaussian_blur": gaussian_blur,
        "median_filter": median_filter,
        "sharpen": sharpen,
        "otsu": otsu_threshold,
        "adaptive_threshold": adaptive_threshold,
        "rotate_90": rotate_90,
        "rotate_180": rotate_180,
        "rotate_270": rotate_270,
    }
    variants = []
    for name, function in functions.items():
        if enabled.get(name, False):
            try:
                variants.append((name, function(image)))
            except cv2.error as exc:
                print(f"Warning: preprocessing '{name}' failed: {exc}")
    return variants
