import time
from pathlib import Path

import cv2
import numpy as np

from image_processor import annotate_image, process_image


def process_video(
    video_path: str,
    output_dir: str,
    sample_interval: int = 1,
    enabled_preprocessing=None,
    experimental: bool = False,
):
    from input_handler import open_video, video_metadata
    from video_reader import VideoReader

    output_dir = Path(output_dir)
    original_dir = output_dir / "original_frames"
    annotated_dir = output_dir / "annotated_frames"
    processed_dir = output_dir / "processed_frames"
    video_dir = output_dir / "videos"
    for directory in (original_dir, annotated_dir, processed_dir, video_dir):
        directory.mkdir(parents=True, exist_ok=True)

    capture = open_video(video_path)
    metadata = video_metadata(capture)
    reader = VideoReader(capture, metadata["fps"], sample_interval)
    stem = Path(video_path).stem
    output_video = video_dir / f"{stem}_annotated.mp4"
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(
        str(output_video),
        fourcc,
        metadata["fps"],
        metadata["resolution"],
    )
    if not writer.isOpened():
        capture.release()
        raise RuntimeError("Could not create output video")

    capture.release()
    capture = open_video(video_path)
    reader = VideoReader(capture, metadata["fps"], sample_interval)
    records = []
    timings = []
    for frame in reader.frames():
        cv2.imwrite(str(original_dir / f"frame_{frame.number:08d}.png"), frame.image)
        observations, method, elapsed_ms = process_image(
            frame.image,
            enabled_preprocessing,
            experimental,
            processed_dir / f"frame_{frame.number:08d}",
        )
        timings.append(elapsed_ms)
        title = f"frame={frame.number} t={frame.timestamp:.3f}s method={method}"
        annotated = annotate_image(frame.image, observations, title, elapsed_ms)
        cv2.imwrite(str(annotated_dir / f"frame_{frame.number:08d}.png"), annotated)
        records.append(
            {
                "frame_number": frame.number,
                "timestamp": frame.timestamp,
                "observations": observations,
                "preprocessing_method": method,
                "processing_time_ms": elapsed_ms,
                "annotated": annotated,
            }
        )

    # Replay the source to preserve FPS and playback duration; unsampled frames
    # remain original while sampled frames are replaced by their annotations.
    selected = {record["frame_number"]: record["annotated"] for record in records}
    capture.release()
    capture = open_video(video_path)
    number = 0
    while True:
        ok, source = capture.read()
        if not ok:
            break
        writer.write(selected.get(number, source))
        number += 1
    capture.release()
    writer.release()

    return metadata, records, timings, str(output_video)
