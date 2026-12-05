import copy
import json
import tempfile
import unittest
from pathlib import Path

from dataset_common import DatasetError
from prediction_format import standardize_prediction_file, standardize_predictions
from prediction_loader import PredictionDataset, predict_sample

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "dataset"


def make_track(track_id):
    return {"track_id": track_id, "frame10_bbox": {"x": 1, "y": 2, "width": 3, "height": 4},
            "predicted_centers": [[track_id + step / 10, 25 + step] for step in range(10)]}


class PredictionInterfaceTests(unittest.TestCase):
    def setUp(self):
        self.dataset = PredictionDataset(EXAMPLE, "train")
        self.records = [dict(self.dataset.window_metadata(index), tracks=[make_track(-7), make_track(999)])
                        for index in range(len(self.dataset))]

    def test_predictor_receives_only_ten_images_and_team_ids_are_preserved(self):
        expected = self.dataset.prediction_input(1)
        self.assertEqual(set(expected), {"chunk_id", "observed_frames", "future_frames", "input_images"})
        calls = []

        def predictor(images):
            calls.append(images)
            return self.records[1]["tracks"]

        result = predict_sample(self.dataset, 1, predictor)
        self.assertEqual(calls, [[Path(path).read_bytes() for path in expected["input_images"]]])
        self.assertEqual(len(calls[0]), 10)
        self.assertEqual(result, self.records[1])
        result["tracks"][0]["predicted_centers"][0][0] = -1
        self.assertNotEqual(self.records[1]["tracks"][0]["predicted_centers"][0][0], -1)

    def test_inference_and_formatting_do_not_require_annotation_files_or_manifest_ids(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = json.loads((EXAMPLE / "manifest.json").read_text())
            for entry in manifest["chunks"]:
                del entry["track_ids"]
            (root / "manifest.json").write_text(json.dumps(manifest))
            dataset = PredictionDataset(root, "train", load_labels=False)
            for path in dataset.prediction_input(0)["input_images"]:
                image = Path(path)
                image.parent.mkdir(parents=True, exist_ok=True)
                image.write_bytes(b"observed")
            result = predict_sample(dataset, 0, lambda images: [make_track(7)])
            self.assertEqual(len(standardize_predictions([result], dataset)["predictions"]), 1)
            with self.assertRaisesRegex(DatasetError, "load_labels"):
                dataset[0]

    def test_standardizes_order_and_roundtrips_with_missing_windows_and_fish(self):
        records = [dict(self.records[0], tracks=[]), dict(self.records[1], tracks=[make_track(77)]),
                   self.records[2]]
        shuffled = copy.deepcopy(records[::-1])
        shuffled[0]["tracks"].reverse()
        result = standardize_predictions(shuffled, self.dataset)
        self.assertEqual(result["predictions"], records)
        self.assertEqual(result["schema_version"], 2)
        self.assertEqual(standardize_predictions(result, self.dataset), result)
        self.assertEqual(standardize_predictions([], self.dataset)["predictions"], [])
        with tempfile.TemporaryDirectory() as directory:
            source, target = Path(directory) / "raw.json", Path(directory) / "submission.json"
            source.write_text(json.dumps(shuffled))
            standardize_prediction_file(source, target, self.dataset)
            self.assertEqual(json.loads(target.read_text()), result)
            with self.assertRaises(FileExistsError):
                standardize_prediction_file(source, target, self.dataset)

    def test_standardizer_rejects_misaligned_windows_and_malformed_tracks(self):
        record = self.records[0]
        track = record["tracks"][0]
        centers = track["predicted_centers"]
        cases = {
            "duplicate window": [record, record],
            "wrong chunk": [dict(record, chunk_id="unknown")],
            "wrong observation order": [dict(record, observed_frames=list(range(9, -1, -1)))],
            "wrong future": [dict(record, future_frames=list(range(11, 21)))],
            "boolean frame": [dict(record, observed_frames=[False] + list(range(1, 10)))],
            "duplicate fish": [dict(record, tracks=[track, track])],
            "boolean ID": [dict(record, tracks=[dict(track, track_id=False)])],
            "short horizon": [dict(record, tracks=[dict(track, predicted_centers=centers[:9])])],
            "extra horizon": [dict(record, tracks=[dict(track, predicted_centers=centers + [[1, 2]])])],
            "nan": [dict(record, tracks=[dict(track, predicted_centers=[[float("nan"), 2]] * 10)])],
            "zero width": [dict(record, tracks=[dict(track, frame10_bbox=dict(track["frame10_bbox"], width=0))])],
            "extra field": [dict(record, future=[])],
            "not records": "invalid",
        }
        for label, data in cases.items():
            with self.subTest(label=label), self.assertRaises(DatasetError):
                standardize_predictions(data, self.dataset)
        canonical = standardize_predictions(self.records, self.dataset)
        for key, value in (("split", "test"), ("fps", 29), ("schema_version", True),
                           ("schema_version", 1), ("stride", 20), ("coordinate_system", "normalized")):
            with self.subTest(key=key, value=value), self.assertRaises(DatasetError):
                standardize_predictions(dict(canonical, **{key: value}), self.dataset)

    def test_competition_interface_rejects_custom_horizons_and_bad_model_shape(self):
        dataset = PredictionDataset(self.dataset.root, "train", observed=9, future=11)
        with self.assertRaises(DatasetError):
            dataset.prediction_input(0)
        with self.assertRaises(DatasetError):
            standardize_predictions([], dataset)
        track = dict(make_track(7), predicted_centers=[[1, 2]] * 9)
        with self.assertRaisesRegex(DatasetError, "exactly 10"):
            predict_sample(self.dataset, 0, lambda images: [track])


if __name__ == "__main__":
    unittest.main()
