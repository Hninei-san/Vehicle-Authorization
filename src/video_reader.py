from dataclasses import dataclass
from typing import Iterator

import cv2


@dataclass
class VideoFrame:
    number: int
    timestamp: float
    image: "cv2.typing.MatLike"


class VideoReader:
    def __init__(self, capture: cv2.VideoCapture, fps: float, sample_interval: int = 1):
        if sample_interval < 1:
            raise ValueError("sample_interval must be >= 1")
        self.capture = capture
        self.fps = fps
        self.sample_interval = sample_interval

    def frames(self) -> Iterator[VideoFrame]:
        number = 0
        while True:
            ok, frame = self.capture.read()
            if not ok:
                break
            if number % self.sample_interval == 0:
                yield VideoFrame(number, number / self.fps, frame)
            number += 1
