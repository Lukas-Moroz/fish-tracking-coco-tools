import json
import math
import tempfile
import unittest
from pathlib import Path

from dataset_common import DatasetError, box_values
from detection_tracking_evaluate import evaluate_detection, evaluate_directory, evaluate_tracking
from matching import box_iou, match_overlaps
from prediction_evaluate import compare_prediction_results, evaluate_predictions
from prediction_loader import PredictionDataset
from tests.test_prediction_format import EXAMPLE


def box(x, y=0, width=12, height=10):
    return dict(x=x, y=y, width=width, height=height)


class MatchingTests(unittest.TestCase):
    def test_threshold_includes_exactly_half_iou(self):
        self.assertEqual(box_iou(box_values(box(0)), box_values(box(4))), 0.5)
        self.assertEqual(match_overlaps([[0.5, 0.49]], 0.5), [(0, 0)])

    def test_maximizes_match_count_then_total_iou(self):
        self.assertEqual(set(match_overlaps([[1, .61], [.61, 0], [.59, 0]], 0.5)), {(0, 1), (1, 0)})
        self.assertEqual(set(match_overlaps([[.75, .95], [.85, .65]], 0.5)), {(0, 1), (1, 0)})


class PredictionEvaluationTests(unittest.TestCase):
    def setUp(self):
        self.dataset = PredictionDataset(EXAMPLE, "train", stride=20)
        self.record = self.dataset.window_metadata(0)
        chunk = self.dataset.chunks[0]
        frame10 = chunk["entry"]["frames"][9]["image"]
        self.tracks = [{"track_id": index + 700, "frame10_bbox": chunk["boxes"][frame10][identity],
                        "predicted_centers": trajectory}
                       for index, (identity, trajectory) in enumerate(zip(chunk["entry"]["track_ids"],
                                                                         self.dataset[0]["future"]))]

    def test_omitted_windows_and_fish_are_in_denominator_and_error_is_exponential(self):
        first = self.tracks[0]
        shifted = [[x + 3, y + 4] for x, y in first["predicted_centers"]]
        submission = [dict(self.record, tracks=[dict(first, predicted_centers=shifted)])]
        result = evaluate_predictions(submission, self.dataset, 25)
        self.assertEqual(result["ground_truth_fish"], 4)
        self.assertEqual(result["windows"], 2)
        self.assertEqual(result["valid_predictions"], 1)
        self.assertEqual(result["score"], math.exp(-5 / 25) / 4)
        self.assertEqual(result["mean_valid_fde"], 5)
        self.assertIsNone(result["mean_fde"])
        self.assertEqual(evaluate_predictions(submission, self.dataset, 25, missing_fde=15)["mean_fde"], 12.5)
        self.assertEqual(evaluate_predictions([], self.dataset, 25)["score"], 0)
        with self.assertRaisesRegex(DatasetError, "positive"):
            evaluate_predictions([], self.dataset, 0)

    def test_invalid_matched_trajectory_scores_zero_without_reassigning(self):
        first, second = self.tracks
        shifted_box = dict(first["frame10_bbox"], x=first["frame10_bbox"]["x"] + 1)
        other = dict(first, track_id=999, frame10_bbox=shifted_box)
        invalid = dict(first, predicted_centers=first["predicted_centers"][:9])
        result = evaluate_predictions([dict(self.record, tracks=[invalid, other, second])], self.dataset, 25)
        self.assertEqual(result["frame10_matches"], 2)
        self.assertEqual(result["valid_predictions"], 1)
        self.assertEqual(result["score"], 0.25)

    def test_matching_is_fixed_by_frame10_even_when_future_centers_are_swapped(self):
        first, second = self.tracks
        swapped = [dict(first, predicted_centers=second["predicted_centers"]),
                   dict(second, predicted_centers=first["predicted_centers"])]
        result = evaluate_predictions([dict(self.record, tracks=swapped)], self.dataset, 25)
        self.assertEqual(result["frame10_matches"], 2)
        self.assertEqual(result["valid_predictions"], 2)
        self.assertLess(result["score"], 0.5)

    def test_lower_mean_final_error_breaks_ties_after_primary_score(self):
        def score_for(second_offset, final_offset):
            first, second = self.tracks
            centers = [[x + offset, y] for (x, y), offset in
                       zip(first["predicted_centers"], [second_offset] + [0] * 8 + [final_offset])]
            return evaluate_predictions([dict(self.record, tracks=[dict(first, predicted_centers=centers), second])],
                                        self.dataset, 25, missing_fde=10)

        better_fde, worse_fde = score_for(10, 0), score_for(0, 10)
        self.assertEqual(better_fde["score"], worse_fde["score"])
        self.assertEqual(compare_prediction_results(better_fde, worse_fde), 1)
        with self.assertRaisesRegex(DatasetError, "missing-FDE"):
            compare_prediction_results(dict(better_fde, mean_fde=None), worse_fde)


class DetectionTrackingEvaluationTests(unittest.TestCase):
    def test_detection_reproduces_document_04_worked_example(self):
        truth = {index: box(150 * index, width=100) for index in range(3)}
        for widths, expected in (([55, 65, 75], 0.50), ([75, 85, 95], 11 / 12)):
            predicted = [box(150 * index, width=width) for index, width in enumerate(widths)]
            result = evaluate_detection([(truth, predicted, (500, 100))])
            self.assertAlmostEqual(result["score"], expected)

    def test_detection_pools_counts_and_invalid_predictions_are_false_positives(self):
        result = evaluate_detection([
            ({1: box(0)}, [box(4), box(99), box(30, width=0), box(float("nan"))], (100, 100)),
            ({1: box(0)}, [], (100, 100)),
        ])
        self.assertEqual(result["thresholds"][0], {"threshold": .5, "tp": 1, "fp": 3, "fn": 1, "f1": 1 / 3})
        self.assertEqual(result["thresholds"][1]["tp"], 0)
        self.assertEqual(result["score"], 1 / 24)

    def test_tracking_handles_id_switches_duplicates_and_pools_sequences(self):
        truth = {1: box(0), 2: box(20)}
        stable = [{"track_id": 7, "bbox": box(0)}, {"track_id": 12, "bbox": box(20)}]
        switched = [{"track_id": 12, "bbox": box(0)}, {"track_id": 7, "bbox": box(20)}]
        duplicate = stable + [stable[0]]
        result = evaluate_tracking([
            [(truth, stable, (100, 100))] * 3 + [(truth, switched, (100, 100))] * 3,
            [(truth, duplicate, (100, 100))],
        ])
        self.assertEqual(result, {"score": 16 / 29, "idtp": 8, "idfp": 7, "idfn": 6})

    def test_local_layout_reads_per_image_detection_and_per_chunk_tracking(self):
        dataset = PredictionDataset(EXAMPLE, "validate")
        entry = dataset.chunks[0]["entry"]
        image = entry["frames"][0]["image"]
        truth = dataset.chunks[0]["boxes"][image]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            detection = root / "detection"
            folder = detection / entry["chunk_id"]
            folder.mkdir(parents=True)
            (folder / Path(image).with_suffix(".json").name).write_text(json.dumps(list(truth.values())))
            tracking = root / "tracking"
            tracking.mkdir()
            (tracking / (entry["chunk_id"] + ".json")).write_text(json.dumps(
                [dict(image=image, bbox=bbox, track_id=index) for index, bbox in enumerate(truth.values())]))
            self.assertEqual(evaluate_directory("detection", detection, dataset, lambda path: (256, 160))
                             ["thresholds"][-1]["tp"], len(truth))
            self.assertEqual(evaluate_directory("tracking", tracking, dataset, lambda path: (256, 160))
                             ["idtp"], len(truth))
