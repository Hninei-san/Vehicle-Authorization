import json
from pathlib import Path

import pandas as pd


def evaluate_results(results_csv: str, ground_truth_csv: str, output_json: str = None) -> dict:
    results = pd.read_csv(results_csv)
    truth = pd.read_csv(ground_truth_csv)
    truth = truth.fillna("")

    if "decoded_content" not in results.columns:
        raise ValueError("Results CSV lacks decoded_content")

    # One result per unique (input, content) in an image or video. This avoids
    # counting consecutive frame appearances as unique physical instances.
    if "input_type" in results.columns:
        results["dedupe_key"] = list(
            zip(results["input_name"], results["decoded_content"])
        )
    else:
        results["dedupe_key"] = list(zip(results["input_name"], results["decoded_content"]))

    truth_key = set(zip(truth["input_name"].astype(str), truth["qr_content"].astype(str)))
    decoded = results[(results["decoding_status"] == "decoded") & (results["decoded_content"].astype(str) != "")]
    unique_decoded = decoded.drop_duplicates("dedupe_key")

    true_positives = sum(key in truth_key for key in unique_decoded["dedupe_key"])
    false_decodings = sum(key not in truth_key for key in unique_decoded["dedupe_key"])
    actual_instances = len(truth_key)
    decoding_success_rate = true_positives / actual_instances if actual_instances else 0.0

    metrics = {
        "detection_count": int(results["qr_detected"].fillna(False).astype(bool).sum()),
        "successful_decoding": int(true_positives),
        "failed_decoding": int(
            ((results["qr_detected"].fillna(False).astype(bool)) &
             (results["decoding_status"] != "decoded")).sum()
        ),
        "decoding_success_rate": decoding_success_rate,
        "false_decoding_rate": (
            false_decodings / len(unique_decoded) if len(unique_decoded) else 0.0
        ),
        "false_decoding_definition": "incorrect unique (input_name, decoded_content) pairs / unique decoded pairs",
        "average_processing_time_ms": float(results["processing_time_ms"].mean()),
        "actual_instances": actual_instances,
    }
    if output_json:
        Path(output_json).parent.mkdir(parents=True, exist_ok=True)
        Path(output_json).write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics
