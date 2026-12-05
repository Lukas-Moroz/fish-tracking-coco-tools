#!/usr/bin/env python3
"""Score team motion predictions using the CDC 2026 Document 05 metric."""
import argparse
import json
import math
import sys
from pathlib import Path
from statistics import mean

from dataset_common import DatasetError, PREDICTION_SPLITS, box_values, is_number, load_json
from matching import box_iou, match_overlaps
from prediction_format import parse_predictions, window_key
from prediction_loader import PredictionDataset


def evaluate_predictions(data, dataset, lambda_pixels, *, missing_fde=None):
    """Evaluate all eligible fish in the selected windows using labeled data."""
    if not is_number(lambda_pixels) or lambda_pixels <= 0:
        raise DatasetError("Lambda must be a finite positive distance in pixels.")
    if missing_fde is not None and (not is_number(missing_fde) or missing_fde < 0):
        raise DatasetError("Missing FDE must be a finite nonnegative distance in pixels.")
    if not dataset.load_labels:
        raise DatasetError("Prediction evaluation requires labeled ground truth.")

    submission = parse_predictions(data, dataset, strict=False)
    windows = {window_key(record): record["tracks"] for record in submission["predictions"]}
    fish_count = spatial_matches = 0
    scores, final_errors = [], []
    for index, (chunk_index, start) in enumerate(dataset.index):
        chunk = dataset.chunks[chunk_index]
        entry = chunk["entry"]
        middle = start + 10
        observed_image = entry["frames"][middle - 1]["image"]
        identities = entry["track_ids"]
        fish_count += len(identities)
        tracks = windows.get(window_key(dataset.window_metadata(index)), [])
        if not tracks:
            continue
        anchors = [box_values(track["frame10_bbox"]) for track in tracks]
        gt_boxes = [box_values(chunk["boxes"][observed_image][identity]) for identity in identities]
        if any(box is None for box in gt_boxes):
            raise DatasetError(f"Invalid ground-truth bounding box: {observed_image}")
        overlaps = [[box_iou(truth, anchor) if anchor is not None else 0 for anchor in anchors]
                    for truth in gt_boxes]
        matches = match_overlaps(overlaps, 0.50)
        spatial_matches += len(matches)
        for fish_index, track_index in matches:
            centers = tracks[track_index]["predicted_centers"]
            if centers is None:
                continue
            targets = chunk["trajectories"][fish_index][middle:middle + 10]
            errors = [math.hypot(px - x, py - y) for (px, py), (x, y) in zip(centers, targets)]
            if not all(map(math.isfinite, errors)):
                continue
            scores.append(math.exp(-mean(errors) / lambda_pixels))
            final_errors.append(errors[-1])

    if not fish_count:
        raise DatasetError("The selected split and stride contain no eligible prediction fish.")
    valid = len(scores)
    missing_or_invalid = fish_count - valid
    mean_fde = None
    if not missing_or_invalid:
        mean_fde = mean(final_errors)
    elif missing_fde is not None:
        mean_fde = math.fsum(error / fish_count for error in final_errors)
        mean_fde += missing_fde * (missing_or_invalid / fish_count)
    return {
        "score": math.fsum(scores) / fish_count,
        "lambda_pixels": lambda_pixels,
        "stride": dataset.stride,
        "windows": len(dataset),
        "submitted_windows": len(windows),
        "ground_truth_fish": fish_count,
        "frame10_matches": spatial_matches,
        "valid_predictions": valid,
        "missing_or_invalid_predictions": missing_or_invalid,
        "mean_fde": mean_fde,
        "mean_valid_fde": mean(final_errors) if final_errors else None,
        "missing_fde": missing_fde,
    }


def compare_prediction_results(first, second):
    """Return 1 if first ranks higher, -1 if second ranks higher, or 0 for a tie."""
    if first["score"] != second["score"]:
        return 1 if first["score"] > second["score"] else -1
    first_fde, second_fde = first["mean_fde"], second["mean_fde"]
    if first_fde is None or second_fde is None:
        raise DatasetError("Resolving this tie requires the organizer's missing-FDE policy.")
    return (first_fde < second_fde) - (first_fde > second_fde)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--split", required=True, choices=PREDICTION_SPLITS)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--lambda-pixels", required=True, type=float)
    parser.add_argument("--missing-fde", type=float, help="Organizer-specified FDE in pixels for missing/invalid fish.")
    args = parser.parse_args()
    try:
        dataset = PredictionDataset(args.dataset, args.split, stride=args.stride)
        result = evaluate_predictions(load_json(args.input), dataset, args.lambda_pixels, missing_fde=args.missing_fde)
        print(json.dumps(result, indent=2, allow_nan=False))
    except (DatasetError, OSError, KeyError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
