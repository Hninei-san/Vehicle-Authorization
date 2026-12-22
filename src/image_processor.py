import time
from pathlib import Path
from typing import Dict

import cv2
import numpy as np

from image_preprocessing import preprocess_variants
from qr_detector import QRDetector


DEFAULT_PREPROCESSING = {
    "original": True,
    "grayscale": True,
    "upscale": True,
    "clahe": True,
    "gaussian_blur": False,
    "median_filter": False,
    "sharpen": False,
    "otsu": True,
    "adaptive_threshold": False,
    "rotate_90": False,
    "rotate_180": False,
    "rotate_270": False,
}


def has_success(observations) -> bool:
    return any(item.decoded_content for item in observations)


def process_image(
    image: np.ndarray,
    enabled: Dict[str, bool],
    experimental: bool = False,
    save_processed: Path = None,
):
    detector = QRDetector()
    start = time.perf_counter()
    observations = []
    successful_method = "none"

    if save_processed is not None:
        save_processed.mkdir(parents=True, exist_ok=True)

    for method, variant in preprocess_variants(image, enabled):
        method_observations = detector.scan(variant)
        if save_processed is not None and (experimental or method != "original"):
            cv2.imwrite(str(save_processed / f"{method}.png"), variant)
        if method_observations:
            if not observations:
                observations = method_observations
            if has_success(method_observations):
                observations = method_observations
                successful_method = method
                if not experimental:
                    break
        if not experimental and method == "original" and has_success(method_observations):
            successful_method = "original"
            observations = method_observations
            break

    elapsed_ms = (time.perf_counter() - start) * 1000.0
    return observations, successful_method, elapsed_ms


def annotate_image(
    image: np.ndarray,
    observations,
    title: str = "",
    processing_time_ms: float = None,
) -> np.ndarray:
    result = image.copy()
    for item in observations:
        points = item.points.astype(np.int32).reshape(-1, 1, 2)
        decoded = bool(item.decoded_content)
        color = (0, 255, 0) if decoded else (0, 0, 255)
        cv2.polylines(result, [points], True, color, 3)
        for point in points[:, 0, :]:
            cv2.circle(result, tuple(int(v) for v in point), 5, (255, 0, 0), -1)
        if item.decoded_content:
            text = item.decoded_content
        else:
            text = "detected; decode failed"
        origin = (max(0, int(points[0, 0, 0])), max(20, int(points[0, 0, 1]) - 10))
        cv2.putText(result, text[:80], origin, cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    if title:
        cv2.putText(result, title, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
    if processing_time_ms is not None:
        cv2.putText(
            result,
            f"processing time: {processing_time_ms:.1f} ms",
            (10, 55),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 0),
            2,
        )
    return result
