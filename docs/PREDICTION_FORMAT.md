# Team prediction contract (version 2)

For each window, predict the next ten fish centers using ten consecutive
observed images. Use your own detector and tracker on the observed images.
Return each team's track ID, its bounding box in the last observed image
(frame 10 of the window), and its ten future centerpoints.

Frames are sampled at 30 FPS. Coordinates are pixels of the released image,
with x rightward and y downward from the upper-left corner. Boxes use
top-left x/y and positive width/height. A center is `[x, y]`. Convert outputs
back to release coordinates after any resizing or cropping in your model.
Targets in the labeled dataset are bounding-box midpoints.

## Model interface

```python
from prediction_format import standardize_predictions
from prediction_loader import PredictionDataset, predict_sample

dataset = PredictionDataset("path/to/participants", "validate", load_labels=False)
# For a standalone supplemental package, use split="public".

def predictor(images):
    # Decode these ten encoded images, oldest first.
    # Run the team's detector, tracker, and trajectory model on them.
    # Return a list of track dictionaries as shown below.
    raise NotImplementedError("Connect your team's model here")

records = [predict_sample(dataset, i, predictor) for i in range(len(dataset))]
submission = standardize_predictions(records, dataset)
```

`prediction_input(index)` provides observed image paths, the chunk ID, and
the observed and future frame numbers. The model call receives the ten
observed image byte strings. `load_labels=False` can use a manifest without
track IDs or annotation files. Labeled training or validation samples
remain available with `load_labels=True` (the default). In
`dataset[index]`, the manifest's label IDs align the `observed` and
`future` ground-truth arrays for model development.

## Prediction JSON

```json
{
  "schema_version": 2,
  "release_id": "wave_001_reserved",
  "task": "fish_center_prediction",
  "split": "public",
  "stride": 1,
  "fps": 30,
  "coordinate_system": "pixels",
  "predictions": [
    {
      "chunk_id": "0104",
      "observed_frames": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
      "future_frames": [11, 12, 13, 14, 15, 16, 17, 18, 19, 20],
      "tracks": [
        {
          "track_id": 7,
          "frame10_bbox": {"x": 40, "y": 18, "width": 18, "height": 14},
          "predicted_centers": [
            [50, 25], [51, 25], [52, 25], [53, 25], [54, 25],
            [55, 25], [56, 25], [57, 25], [58, 25], [59, 25]
          ]
        }
      ]
    }
  ]
}
```

A track ID is any integer unique within its window. Submit as many tracks as
your model predicts, including an empty list. A window can be omitted. Use
the actual manifest frame numbers. Release manifests number frames locally
from 1 and include a `release_id`. Legacy dataset manifests use source frame
numbers and omit the `release_id`. Dataset manifest and submission schema
versions are independent. Regenerate version 1 prediction submissions with
frame-10 boxes from your own detections.

The window key is `(chunk_id, observed_frames)`. Windows advance one frame
at a time by default, as in Document 02 and the Student Guide. A chunk of
`N` frames yields `max(0, N - 19)` windows at stride 1. Specify the same
`--stride` when formatting and scoring if organizers publish a different
stride. Windows stay within their chunk. Chunks shorter than 20 frames
remain available for detection and tracking.

The optional formatter accepts the `predictions` array or the full envelope,
checks frame alignment, unique windows and IDs, box geometry, and ten finite
points per trajectory. It orders windows by the manifest and tracks by team
ID. Finite centers outside the image are accepted. It validates before
writing and refuses existing output files.

```bash
python3 prediction_format.py team_predictions.json --dataset path/to/participants --split validate --output submission.json
```

The Python APIs are `standardize_predictions(data, dataset)` and
`standardize_prediction_file(input_path, output_path, dataset)`.

## Score on labeled data

```bash
python3 prediction_evaluate.py submission.json --dataset path/to/participants --split validate --lambda-pixels 25
```

The command uses the illustrative λ of 25 pixels from Document 05. Pass the
organizer's published λ for official results.

The evaluator establishes one-to-one correspondence at frame 10 using
IoU ≥ 0.50. It maximizes the match count, then total IoU. For each valid matched
trajectory it computes mean Euclidean displacement over the ten future frames
(ADE) and awards `exp(-ADE / λ)`. It averages these scores over all eligible
ground-truth fish across the selected windows. Unmatched fish, omitted windows,
and invalid trajectories contribute zero. A matched track with an invalid
trajectory keeps its frame-10 assignment and receives zero. A track with an
invalid box cannot match. Unknown or duplicate windows and duplicate track IDs
are submission errors.

Document 05 ranks tied scores by lower mean final displacement error (FDE)
across all ground-truth fish. It leaves the FDE for missing or invalid
predictions unspecified. In those cases the scorer reports `mean_fde` as
`null`, unless the caller supplies an organizer-approved value in pixels using
`--missing-fde`. `mean_valid_fde` reports the mean for valid matched fish as a
diagnostic. In Python, `compare_prediction_results(first, second)` applies the
primary score and FDE tiebreak when the required values are available.

For official and separately reserved holdout evaluation, use a private labeled
release with split `test` or `extra_test` respectively. The shared packages
provide `train` and `validate` or the standalone supplemental `public` split.
