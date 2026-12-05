#!/usr/bin/env python3
"""Standardize team prediction JSON for 10-observed/10-future windows."""
import argparse
import json
import sys
from pathlib import Path

from dataset_common import DatasetError, PREDICTION_SPLITS, box_values, is_number, load_json


def validate_centers(trajectory):
    """Validate and copy one trajectory of ten [x, y] pixel coordinates."""
    if not isinstance(trajectory, list) or len(trajectory) != 10:
        raise DatasetError("Each track must have exactly 10 predicted centerpoints.")
    points = []
    for point in trajectory:
        if (not isinstance(point, list) or len(point) != 2
                or not all(is_number(value) for value in point)):
            raise DatasetError("Each centerpoint must be [x, y] with finite numbers.")
        points.append([float(point[0]), float(point[1])])
    return points


def validate_tracks(tracks, *, strict=True):
    """Normalize team tracks. During scoring, mark invalid boxes or trajectories as missing."""
    if not isinstance(tracks, list):
        raise DatasetError("tracks must be a list.")
    result = {}
    required_fields = {"track_id", "frame10_bbox", "predicted_centers"}
    for track in tracks:
        if (not isinstance(track, dict) or set(track) - required_fields
                or "track_id" not in track or (strict and set(track) != required_fields)):
            raise DatasetError("Each track requires track_id, frame10_bbox, and predicted_centers.")
        track_id = track["track_id"]
        if type(track_id) is not int or track_id in result:
            raise DatasetError("Each track_id must be an integer and unique within its window.")
        box = track.get("frame10_bbox")
        if not isinstance(box, dict) or set(box) != {"x", "y", "width", "height"} or box_values(box) is None:
            if strict:
                raise DatasetError(f"Invalid frame10_bbox for track {track_id}.")
            box = None
        else:
            box = dict(box)
        try:
            centers = validate_centers(track.get("predicted_centers"))
        except DatasetError:
            if strict:
                raise
            centers = None
        result[track_id] = dict(track_id=track_id, frame10_bbox=box, predicted_centers=centers)
    return [result[track_id] for track_id in sorted(result)]


def _frame_numbers(values, label):
    if (not isinstance(values, list) or len(values) != 10
            or any(type(value) is not int or value < 0 for value in values)):
        raise DatasetError(f"{label} must contain exactly 10 nonnegative integers.")
    return values


def window_key(record):
    return record["chunk_id"], tuple(record["observed_frames"])


def standardize_predictions(data, dataset):
    """Return canonical submission JSON. Omitted windows and fish are allowed."""
    return parse_predictions(data, dataset, strict=True)


def parse_predictions(data, dataset, *, strict):
    if dataset.observed != 10 or dataset.future != 10:
        raise DatasetError("Submissions require observed=10 and future=10.")
    header = {"schema_version": 2, "task": "fish_center_prediction", "split": dataset.split,
              "stride": dataset.stride, "fps": 30, "coordinate_system": "pixels"}
    if dataset.manifest.get("schema_version") == 2:
        header["release_id"] = dataset.manifest["release_id"]
    if isinstance(data, dict):
        if type(data.get("schema_version")) is int and data["schema_version"] == 1:
            raise DatasetError("Prediction schema 1 lacks frame-10 boxes. Regenerate records with team tracks.")
        if set(data) != set(header) | {"predictions"}:
            raise DatasetError("Invalid submission envelope fields.")
        if any(type(data[k]) is not type(v) or data[k] != v for k, v in header.items()):
            raise DatasetError("Submission metadata does not match the task, dataset split, release, or stride.")
        records = data["predictions"]
    else:
        records = data
    if not isinstance(records, list):
        raise DatasetError("Predictions must be a list of records.")

    expected = {}
    for index in range(len(dataset)):
        sample = dataset.window_metadata(index)
        expected[window_key(sample)] = sample
    submitted = {}
    fields = {"chunk_id", "observed_frames", "future_frames", "tracks"}
    for record in records:
        if not isinstance(record, dict) or set(record) != fields:
            raise DatasetError("Each prediction requires exactly: " + ", ".join(sorted(fields)))
        if not isinstance(record["chunk_id"], str):
            raise DatasetError("chunk_id must be a string.")
        _frame_numbers(record["observed_frames"], "observed_frames")
        future = _frame_numbers(record["future_frames"], "future_frames")
        key = window_key(record)
        if key not in expected:
            raise DatasetError(f"Unknown prediction window: {key}")
        if key in submitted:
            raise DatasetError(f"Duplicate prediction window: {key}")
        sample = expected[key]
        if future != sample["future_frames"]:
            raise DatasetError(f"Future frames do not match the next 10 frames: {key}")
        submitted[key] = dict(sample, tracks=validate_tracks(record["tracks"], strict=strict))
    return dict(header, predictions=[submitted[key] for key in expected if key in submitted])


def standardize_prediction_file(input_path, output_path, dataset):
    """Validate a JSON file and write standardized JSON; refuse existing output."""
    result = standardize_predictions(load_json(input_path), dataset)
    serialized = json.dumps(result, indent=2, allow_nan=False) + "\n"
    with Path(output_path).open("x", encoding="utf-8") as stream:
        stream.write(serialized)
    return result


def main():
    from prediction_loader import PredictionDataset

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--split", required=True, choices=PREDICTION_SPLITS)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    try:
        dataset = PredictionDataset(args.dataset, args.split, stride=args.stride, load_labels=False)
        result = standardize_prediction_file(args.input, args.output, dataset)
        print(f"Validated {len(result['predictions'])} prediction windows: {args.output}")
    except (DatasetError, OSError, KeyError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
