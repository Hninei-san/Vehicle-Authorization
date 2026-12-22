# Direct OpenCV QR Code Baseline

This project establishes a traditional-computer-vision QR baseline using
`cv2.QRCodeDetector()` only. 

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
