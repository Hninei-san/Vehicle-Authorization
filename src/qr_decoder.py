from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

from qr_detector import QRDetector


@dataclass
class DecodeResult:
    observations: list
    method: str


def scan_with_method(image: np.ndarray, detector: QRDetector) -> tuple[list, str]:
    observations = detector.scan(image)
    if observations:
        return observations, "detected"
    return [], "not_detected"


def apply_decoded_matches(
    observations: list,
    decoded_observations: list,
) -> list:
    if not decoded_observations:
        return observations
    result = list(observations)
    for decoded in decoded_observations:
        if decoded.decoded_content:
            for index, current in enumerate(result):
                if not current.decoded_content:
                    result[index] = decoded
                    break
    return result

