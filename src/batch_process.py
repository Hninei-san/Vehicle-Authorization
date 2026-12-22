import argparse
from pathlib import Path
from types import SimpleNamespace

from input_handler import identify_input
from main import parse_enabled_preprocessing, run_image, write_csv
from evaluation import evaluate_results


PROJECT_ROOT = Path(__file__).resolve().parent.parent
SUPPORTED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def find_images(input_folder: Path) -> list[Path]:
    if not input_folder.is_dir():
        raise FileNotFoundError(f"Image folder not found: {input_folder}")
    return sorted(
        (
            path
            for path in input_folder.iterdir()
            if path.is_file()
            and path.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
        ),
        key=lambda path: path.name.lower(),
    )


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(
        description="Process every supported image in a folder"
    )
    parser.add_argument(
        "--input-folder",
        default=str(PROJECT_ROOT / "input" / "images"),
        help="Folder containing input images",
    )
    parser.add_argument(
        "--output",
        default=str(PROJECT_ROOT / "output"),
        help="Output directory",
    )
    parser.add_argument(
        "--experimental",
        action="store_true",
        help="Compare all enabled preprocessing variants",
    )
    parser.add_argument(
        "--display",
        action="store_true",
        help="Display each original and annotated image with Matplotlib",
    )
    parser.add_argument(
        "--preprocessing",
        help="Comma-separated enabled method names",
    )
    parser.add_argument(
        "--enable-preprocessing",
        action="append",
        default=[],
        help="Enable a method",
    )
    parser.add_argument(
        "--disable-preprocessing",
        action="append",
        default=[],
        help="Disable a method",
    )
    parser.add_argument("--ground-truth", help="Ground-truth CSV for evaluation")
    args = parser.parse_args(argv)

    input_folder = Path(args.input_folder).expanduser()
    output_dir = Path(args.output).expanduser()
    images = find_images(input_folder)
    if not images:
        print(f"No supported images found in {input_folder}")
        return

    enabled = parse_enabled_preprocessing(
        SimpleNamespace(
            preprocessing=args.preprocessing,
            enable_preprocessing=args.enable_preprocessing,
            disable_preprocessing=args.disable_preprocessing,
        )
    )
    all_records = []
    processed = 0
    for image_path in images:
        try:
            identify_input(str(image_path))
            records = run_image(
                str(image_path),
                output_dir,
                enabled,
                args.experimental,
                args.display,
            )
        except (FileNotFoundError, RuntimeError, ValueError) as exc:
            print(f"Skipping {image_path.name}: {exc}")
            continue
        individual_csv = output_dir / "results" / f"{image_path.stem}_results.csv"
        write_csv(records, individual_csv)
        all_records.extend(records)
        processed += 1
        print(f"Processed {image_path.name}: {individual_csv}")

    aggregate_csv = output_dir / "results" / "all_images_results.csv"
    write_csv(all_records, aggregate_csv)
    print(f"Processed {processed}/{len(images)} images")
    print(f"Aggregate results: {aggregate_csv}")

    if args.ground_truth:
        metrics = evaluate_results(
            str(aggregate_csv),
            args.ground_truth,
            str(output_dir / "results" / "all_images_metrics.json"),
        )
        print("Metrics:", metrics)


if __name__ == "__main__":
    main()
