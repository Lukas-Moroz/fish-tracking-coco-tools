#!/usr/bin/env python3
"""Score fish detection or tracking on a labeled dataset using Document 04."""
import argparse
from collections import Counter
import json
import sys
from pathlib import Path
from statistics import mean

from dataset_common import DatasetError, PREDICTION_SPLITS, box_values, child_path, load_json
from matching import box_iou, match_overlaps, maximum_weight_assignment
from prediction_loader import PredictionDataset

DETECTION_THRESHOLDS = tuple(value / 100 for value in range(50, 86, 5))


def _f1(true_positives, predictions, annotations):
    denominator = predictions + annotations
    return 2 * true_positives / denominator if denominator else 0.0


def _ground_truth_boxes(boxes):
    parsed = {track_id: box_values(box) for track_id, box in boxes.items()}
    if any(box is None for box in parsed.values()):
        raise DatasetError("Invalid ground-truth bounding box.")
    return parsed


def evaluate_detection(frames):
    """Score frames given as (truth boxes by ID, submitted boxes, image size)."""
    correct = [0] * len(DETECTION_THRESHOLDS)
    predicted_count = annotated_count = 0
    for truth, predicted, size in frames:
        truth = _ground_truth_boxes(truth)
        predicted_count += len(predicted)
        annotated_count += len(truth)
        valid = [box for box in (box_values(raw, size) for raw in predicted) if box is not None]
        overlaps = [[box_iou(box, candidate) for candidate in valid] for box in truth.values()]
        for index, threshold in enumerate(DETECTION_THRESHOLDS):
            correct[index] += len(match_overlaps(overlaps, threshold))

    rows = [{"threshold": threshold, "tp": tp, "fp": predicted_count - tp,
             "fn": annotated_count - tp, "f1": _f1(tp, predicted_count, annotated_count)}
            for threshold, tp in zip(DETECTION_THRESHOLDS, correct)]
    return {"score": mean(row["f1"] for row in rows), "thresholds": rows}


def evaluate_tracking(sequences):
    """Score sequences of (truth boxes by ID, submitted track records, image size)."""
    correct = predicted_count = annotated_count = 0
    for frames in sequences:
        counts = Counter()
        for truth, predicted, size in frames:
            truth = _ground_truth_boxes(truth)
            predicted_count += len(predicted)
            annotated_count += len(truth)
            eligible = set()
            for record in predicted:
                track_id = record.get("track_id")
                if type(track_id) is not int:
                    raise DatasetError("Each tracking record requires an integer track_id.")
                candidate = box_values(record.get("bbox"), size)
                if candidate is not None:
                    eligible.update((identity, track_id) for identity, box in truth.items()
                                    if box_iou(box, candidate) >= 0.50)
            # Duplicate IDs can contribute at most once per frame to a track pairing.
            counts.update(eligible)

        identities = sorted({identity for identity, _ in counts})
        team_ids = sorted({team_id for _, team_id in counts})
        weights = [[counts[identity, team_id] for team_id in team_ids] for identity in identities]
        correct += sum(weights[row][column] for row, column in maximum_weight_assignment(weights))

    return {"score": _f1(correct, predicted_count, annotated_count),
            "idtp": correct, "idfp": predicted_count - correct, "idfn": annotated_count - correct}


def _read_records(path, expected, read_files):
    if not path.is_file():
        return []
    read_files.add(path)
    records = load_json(path)
    if not isinstance(records, list):
        raise DatasetError(f"Expected a JSON list of {expected}: {path}")
    return records


def _frames(dataset, chunk, image_size, predictions):
    entry = chunk["entry"]
    folder = dataset.root / entry["path"] / "images"
    for frame in entry["frames"]:
        image = frame["image"]
        yield chunk["boxes"][image], predictions(image), image_size(child_path(folder, image))


def evaluate_directory(task, submissions, dataset, image_size):
    """Evaluate the local validation layout described in docs/DATA_FORMAT.md."""
    if not dataset.load_labels or not dataset.chunks:
        raise DatasetError("Detection and tracking evaluation require a labeled split with frames.")
    root = Path(submissions)
    if not root.is_dir():
        raise DatasetError(f"Expected a directory of team JSON files: {root}")
    read_files = set()

    def detection_frames():
        for chunk in dataset.chunks:
            folder = child_path(root, chunk["entry"]["chunk_id"])

            def predictions(image):
                path = child_path(folder, Path(image).stem + ".json")
                return _read_records(path, "bounding boxes", read_files)

            yield from _frames(dataset, chunk, image_size, predictions)

    def tracking_sequences():
        for chunk in dataset.chunks:
            path = child_path(root, chunk["entry"]["chunk_id"] + ".json")
            records = _read_records(path, "tracking records", read_files)
            by_image = {image: [] for image in chunk["boxes"]}
            for record in records:
                if (not isinstance(record, dict) or not isinstance(record.get("image"), str)
                        or record["image"] not in by_image):
                    raise DatasetError(f"Unknown or missing image in tracking record: {path}")
                by_image[record["image"]].append(record)
            yield _frames(dataset, chunk, image_size, by_image.__getitem__)

    if task == "detection":
        result = evaluate_detection(detection_frames())
    elif task == "tracking":
        result = evaluate_tracking(tracking_sequences())
    else:
        raise DatasetError(f"Unknown evaluation task: {task}")
    unexpected = set(root.resolve().rglob("*.json")) - read_files
    if unexpected:
        raise DatasetError(f"Unexpected submission JSON: {min(unexpected)}")
    return result


def _image_size(path):
    try:
        from PIL import Image
    except ImportError as error:
        raise DatasetError("Install Pillow with python3 -m pip install -r tools/requirements-audit.txt.") from error
    with Image.open(path) as image:
        return image.size


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("detection", "tracking"))
    parser.add_argument("submissions", type=Path, help="Directory of per-image or per-chunk team JSON files")
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--split", required=True, choices=PREDICTION_SPLITS)
    args = parser.parse_args()
    try:
        dataset = PredictionDataset(args.dataset, args.split)
        result = evaluate_directory(args.task, args.submissions, dataset, _image_size)
        print(json.dumps(result, indent=2, allow_nan=False))
    except (DatasetError, OSError, KeyError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
