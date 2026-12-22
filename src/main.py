import argparse
import csv
import sys
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

from input_handler import identify_input, load_image
from image_processor import DEFAULT_PREPROCESSING, annotate_image, process_image
from video_processor import process_video
from evaluation import evaluate_results


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def points_csv(points: np.ndarray) -> str:
    if points is None:
        return ""
    return ";".join(",".join(f"{float(value):.1f}" for value in point) for point in points)


def base_record(input_name: str, input_type: str, frame_number, timestamp):
    return {
        "input_name": input_name,
        "input_type": input_type,
        "frame_number": "" if frame_number is None else frame_number,
        "timestamp": "" if timestamp is None else timestamp,
    }


def append_observations(records, common, observations, method, elapsed_ms):
    if not observations:
        records.append({
            **common,
            "qr_detected": False,
            "qr_coordinates": "",
            "decoded_content": "",
            "decoding_status": "not_detected",
            "preprocessing_method": method,
            "processing_time_ms": round(elapsed_ms, 3),
        })
        return
    for observation in observations:
        records.append({
            **common,
            "qr_detected": True,
            "qr_coordinates": points_csv(observation.points),
            "decoded_content": observation.decoded_content,
            "decoding_status": observation.decoding_status,
            "preprocessing_method": method if observation.decoded_content else "none",
            "processing_time_ms": round(elapsed_ms, 3),
        })


def show_images(original: np.ndarray, annotated: np.ndarray, title: str) -> None:
    original_rgb = cv2.cvtColor(original, cv2.COLOR_BGR2RGB)
    annotated_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
    figure, axes = plt.subplots(1, 2, figsize=(12, 6))
    axes[0].imshow(original_rgb)
    axes[0].set_title("Original")
    axes[0].axis("off")
    axes[1].imshow(annotated_rgb)
    axes[1].set_title("Annotated")
    axes[1].axis("off")
    figure.suptitle(title)
    plt.tight_layout()
    plt.show()


def parse_enabled_preprocessing(args) -> dict:
    enabled = dict(DEFAULT_PREPROCESSING)
    if args.preprocessing:
        requested = {name.strip() for name in args.preprocessing.split(",") if name.strip()}
        enabled = {name: name in requested for name in enabled}
    for name in args.disable_preprocessing:
        enabled[name] = False
    for name in args.enable_preprocessing:
        enabled[name] = True
    return enabled


def run_image(input_path: str, output_dir: Path, enabled: dict, experimental: bool, display: bool):
    image = load_image(input_path)
    original_dir = output_dir / "original_frames"
    original_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(original_dir / f"{Path(input_path).stem}_original.png"), image)
    observations, method, elapsed_ms = process_image(
        image,
        enabled,
        experimental,
        output_dir / "processed_frames" / Path(input_path).stem,
    )
    annotated = annotate_image(
        image,
        observations,
        title=f"{Path(input_path).name} ({method})",
        processing_time_ms=elapsed_ms,
    )
    annotated_dir = output_dir / "annotated_images"
    annotated_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(annotated_dir / f"{Path(input_path).stem}_annotated.png"), annotated)
    records = []
    common = base_record(Path(input_path).name, "image", None, None)
    append_observations(records, common, observations, method, elapsed_ms)

    if display:
        show_images(image, annotated, f"{Path(input_path).name} ({method})")
    return records


def run_video(input_path: str, output_dir: Path, enabled: dict, experimental: bool, sample_interval: int):
    metadata, frame_records, timings, output_video = process_video(
        input_path,
        str(output_dir),
        sample_interval,
        enabled,
        experimental,
    )
    records = []
    for frame_record in frame_records:
        common = base_record(
            Path(input_path).name,
            "video",
            frame_record["frame_number"],
            frame_record["timestamp"],
        )
        append_observations(
            records,
            common,
            frame_record["observations"],
            frame_record["preprocessing_method"],
            frame_record["processing_time_ms"],
        )
    print(f"Video metadata: FPS={metadata['fps']:.3f}, resolution={metadata['resolution']}, "
          f"frames={metadata['frame_count']}")
    print(f"Annotated output: {output_video}")
    return records


def write_csv(records: list, output_path: Path) -> None:
    columns = [
        "input_name",
        "input_type",
        "frame_number",
        "timestamp",
        "qr_detected",
        "qr_coordinates",
        "decoded_content",
        "decoding_status",
        "preprocessing_method",
        "processing_time_ms",
    ]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for record in records:
            writer.writerow(record)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Direct OpenCV QR code baseline")
    parser.add_argument("input", help="Path to an image or MP4/video")
    parser.add_argument("--output", default=str(PROJECT_ROOT / "output"), help="Output directory")
    parser.add_argument("--sample-interval", type=int, default=1, help="Process every Nth video frame")
    parser.add_argument("--experimental", action="store_true", help="Compare all enabled preprocessing variants")
    parser.add_argument("--display", action="store_true", help="Display the image and annotation")
    parser.add_argument("--preprocessing", help="Comma-separated enabled method names")
    parser.add_argument("--enable-preprocessing", action="append", default=[], help="Enable a method")
    parser.add_argument("--disable-preprocessing", action="append", default=[], help="Disable a method")
    parser.add_argument("--ground-truth", help="Ground-truth CSV for evaluation")
    args = parser.parse_args(argv)

    if args.sample_interval < 1:
        parser.error("--sample-interval must be >= 1")

    input_path = str(Path(args.input).expanduser())
    if not Path(input_path).is_file():
        parser.error(f"Input file not found: {input_path}")
    try:
        input_type = identify_input(input_path)
    except ValueError as exc:
        parser.error(str(exc))

    output_dir = Path(args.output).expanduser()
    enabled = parse_enabled_preprocessing(args)
    if input_type == "image":
        records = run_image(input_path, output_dir, enabled, args.experimental, args.display)
    else:
        records = run_video(input_path, output_dir, enabled, args.experimental, args.sample_interval)

    results_csv = output_dir / "results" / f"{Path(input_path).stem}_results.csv"
    write_csv(records, results_csv)
    print(f"Results: {results_csv}")

    if args.ground_truth:
        metrics = evaluate_results(
            str(results_csv),
            args.ground_truth,
            str(output_dir / "results" / f"{Path(input_path).stem}_metrics.json"),
        )
        print("Metrics:", metrics)


if __name__ == "__main__":
    main()
