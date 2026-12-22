from pathlib import Path
from typing import Optional

import cv2
import numpy as np


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv"}


def identify_input(path: str) -> str:
    suffix = Path(path).suffix.lower()
    if suffix in IMAGE_EXTENSIONS:
        return "image"
    if suffix in VIDEO_EXTENSIONS:
        return "video"
    raise ValueError(f"Unsupported file format: {suffix or '<none>'}")


def load_image(path: str) -> Optional[np.ndarray]:
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Input file not found: {file_path}")
    if identify_input(str(file_path)) != "image":
        raise ValueError(f"Not an image file: {file_path}")
    image = cv2.imread(str(file_path))
    if image is None:
        raise RuntimeError(f"OpenCV could not load image: {file_path}")
    return image


def open_video(path: str) -> cv2.VideoCapture:
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Input file not found: {file_path}")
    if identify_input(str(file_path)) != "video":
        raise ValueError(f"Not a video file: {file_path}")
    capture = cv2.VideoCapture(str(file_path))
    if not capture.isOpened():
        capture.release()
        raise RuntimeError(f"OpenCV could not open video: {file_path}")
    return capture


def video_metadata(capture: cv2.VideoCapture) -> dict:
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    if fps <= 0:
        fps = 25.0
    return {
        "fps": fps,
        "width": width,
        "height": height,
        "frame_count": frame_count,
        "resolution": (width, height),
    }
