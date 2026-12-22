from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np


@dataclass
class QRObservation:
    points: np.ndarray
    decoded_content: str
    decoding_status: str


class QRDetector:
    def __init__(self) -> None:
        self.detector = cv2.QRCodeDetector()

    def detect(self, image: np.ndarray):
        try:
            return self.detector.detect(image)
        except cv2.error:
            return False, None

    def detect_and_decode(self, image: np.ndarray):
        try:
            return self.detector.detectAndDecode(image)
        except (cv2.error, ValueError):
            return "", None, None

    def detect_and_decode_multi(self, image: np.ndarray):
        try:
            return self.detector.detectAndDecodeMulti(image)
        except (cv2.error, ValueError):
            return False, (), None, None

    @staticmethod
    def _normalize_points(points: Optional[np.ndarray]) -> list[np.ndarray]:
        if points is None:
            return []
        array = np.asarray(points)
        if array.size == 0:
            return []
        if array.ndim == 2 and array.shape[-1] == 2:
            array = array.reshape(1, *array.shape)
        if array.ndim != 3:
            return []
        return [np.asarray(code, dtype=np.float32).reshape(-1, 2) for code in array]

    def scan(self, image: np.ndarray) -> list[QRObservation]:
        detected, decoded, points, _ = self.detect_and_decode_multi(image)
        observations: list[QRObservation] = []
        if detected:
            decoded_list = list(decoded) if decoded is not None else []
            point_list = self._normalize_points(points)
            for index, point in enumerate(point_list):
                content = ""
                if index < len(decoded_list) and decoded_list[index] is not None:
                    content = str(decoded_list[index])
                status = "decoded" if content else "detected_not_decoded"
                observations.append(QRObservation(point, content, status))
            if observations:
                return observations

        content, points, _ = self.detect_and_decode(image)
        point_list = self._normalize_points(points)
        if point_list:
            for point in point_list:
                text = str(content or "")
                observations.append(
                    QRObservation(
                        point,
                        text,
                        "decoded" if text else "detected_not_decoded",
                    )
                )
            return observations

        detected, points = self.detect(image)
        point_list = self._normalize_points(points)
        if detected:
            for point in point_list:
                observations.append(QRObservation(point, "", "detected_not_decoded"))
        return observations

