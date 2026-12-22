# Direct OpenCV QR Code Baseline

This project establishes a traditional-computer-vision QR baseline using
`cv2.QRCodeDetector()` only. It accepts one image or MP4-style video and can
optionally compare preprocessing variants.

## Layout

```text
qr_direct_decoder/
├── input/images/
├── input/videos/
├── output/
├── src/
├── requirements.txt
└── README.md
```

## Setup

Use Python 3.10+ and activate a virtual environment:

```bash
cd qr_direct_decoder
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
```

## Run

Image:

```bash
python3 src/main.py input/images/example.jpg --display
```

Video:

```bash
python3 src/main.py input/videos/example.mp4 --sample-interval 5
```

To process every supported image in `input/images/`:

```bash
python3 src/batch_process.py
```

This writes one CSV per image plus `output/results/all_images_results.csv`.
Use `--input-folder` or `--output` to configure different locations:

```bash
python3 src/batch_process.py --input-folder /path/to/images --output /path/to/output
```

To view each processed image and its annotation in Matplotlib:

```bash
python3 src/batch_process.py --display
```

Close each Matplotlib window to continue to the next image.

The input type is inferred from the file extension. Results are written under
`output/results`, annotated images under `output/annotated_images`, and video
artifacts under `output`.

## Preprocessing

The fallback is original, grayscale, upscale, CLAHE, and Otsu by default.
Individual methods can be enabled or disabled:

```bash
python3 src/main.py input/images/example.jpg \
  --enable-preprocessing grayscale --enable-preprocessing rotate_90 \
  --disable-preprocessing upscale
```

Or replace the default enabled set:

```bash
python3 src/main.py input/images/example.jpg \
  --preprocessing original,grayscale,clahe,otsu
```

Available names: `original`, `grayscale`, `upscale`, `clahe`,
`gaussian_blur`, `median_filter`, `sharpen`, `otsu`,
`adaptive_threshold`, `rotate_90`, `rotate_180`, `rotate_270`.

Normal fallback mode stops after the first successful decode. `--experimental`
runs enabled variants for comparison and saves variants under
`output/processed_frames`.

## APIs and output

The detector module exercises `detect()`, `detectAndDecode()`, and
`detectAndDecodeMulti()`. `detectAndDecodeMulti()` is the primary multi-code
path. A positive detection with empty decoded content is recorded separately
as `detected_not_decoded`.

## Module purposes

- `input_handler.py`: validates and identifies image/video inputs and extracts
  video metadata.
- `video_reader.py`: yields sampled frames with frame numbers and timestamps.
- `qr_detector.py`: isolates OpenCV detector API calls and detection/decode
  status handling.
- `image_preprocessing.py`: provides independently configurable transforms.
- `qr_decoder.py`: contains decode-result helpers.
- `image_processor.py`: runs direct/fallback image processing and annotation.
- `video_processor.py`: processes frames and writes timing-preserving output.
- `evaluation.py`: computes and exports ground-truth metrics.
- `main.py`: exposes the CLI, CSV export, and image display.

The CSV columns are:

`input_name,input_type,frame_number,timestamp,qr_detected,qr_coordinates,decoded_content,decoding_status,preprocessing_method,processing_time_ms`

For video, each sampled frame is saved and an MP4 is created at source FPS.
Unsampled frames are written as original frames while sampled frames are
replaced with annotations, preserving source playback duration. With
`--sample-interval 5`, the 0th, 5th, 10th ... frames are sampled.

## Ground truth and evaluation

Create a CSV:

```csv
input_name,input_type,frame_number,qr_content
example.mp4,video,,VEHICLE-123
example.jpg,image,,VEHICLE-456
```

Run:

```bash
python3 src/main.py input/images/example.jpg --ground-truth ground_truth.csv
```

Video repeated appearances are deduplicated by `(input_name, decoded_content)`
for instance-level metrics. This assumes one physical QR code is represented
by each unique successfully decoded content; use tracking or a track-ID field
for ambiguous scenes. False-decoding rate is defined by
`evaluation.py` as incorrect unique `(input_name, decoded_content)` pairs
divided by unique decoded pairs. "Detection count" in the current CSV counts
result rows marked detected; when one frame has multiple codes, rows are
counted individually.

## Testing

Run syntax compilation and an import smoke test:

```bash
python3 -m compileall src
python3 - <<'PY'
import sys
sys.path.insert(0, "src")
import cv2
from qr_detector import QRDetector
print("OpenCV", cv2.__version__)
print("QRCodeDetector", QRDetector is not None)
PY
```

Then test the included workspace image:

```bash
python3 src/main.py ../img/1.jpeg --display
```
