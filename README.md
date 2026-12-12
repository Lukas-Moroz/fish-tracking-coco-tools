# Fish tracking competition helpers

Prepare annotated video chunks, load **10 input images**, and standardize the
**next 10 predicted centerpoints per fish** for evaluation. Teams supply their
own models. The core helpers require Python 3.8+ and no third-party packages.

This repository contains helper code, documentation, tests, and a small synthetic
example. Real competition images, annotations, and private holdouts are separate
releases and excluded from Git.

## Dataset sections

The established training and validation data keep their assignments. Additional
valid frames can be released as a separate **supplemental package**, marked with
code `4`; every team receives the same supplemental labels and may decide how
to use them. Organizers keep both the official test set and any additional
supplemental holdout private.

Photo names use **`VVCCSFFF.ext`**:

| Field | Meaning |
|---|---|
| `VV` | Full video ID, `01`–`99` |
| `CC` | Chunk within that video, `01`–`99` |
| `S` | `1` train, `2` validation, `3` private test/holdout, `4` supplemental/shared public |
| `FFF` | Frame within the chunk, starting at `001`, up to `999` |

For example, `01044001.jpg` is video 01, chunk 04, supplemental data, frame 001.
Codes `3` and `4` describe the data section; they do not replace individual fish
identities. Fish IDs remain constant within a chunk and are never reused in
another chunk. Numeric `track_id` values identify fish; `class_id=0` is the shared
detection class.

Each chunk has one `annotations.json`. A manifest indexes its images, identities,
and section. A standalone supplemental export looks like this:

```text
supplement/
  manifest.json
  README.txt
  public/
    0104/
      images/01044001.jpg ...
      annotations.json
```

The export uses `distribution="public"` and `split="public"` for its selected
shared data. Exports preserve the prepared image bytes, resolution, boxes, and
centers. Coordinates refer to the released images, including organizer crops.
The existing train/validate package remains usable with its original split names.

## Try the synthetic example

```bash
python3 release_dataset.py build examples/dataset --release-id demo_001 --output data/demo_001/private
python3 release_dataset.py participants data/demo_001/private --output data/demo_001/participants
python3 prediction_loader.py data/demo_001/participants --split train
```

The example contains colored shapes, not real fish. Its training and validation
splits each provide 21 windows. Outputs must not already exist.

## Predict and score on validation data

Use `PredictionDataset(..., load_labels=False)` with `predict_sample` to pass
ten observed images to your model. Return each team's integer track ID,
frame-10 bounding box, and ten future `[x, y]` centers per detected fish.
Labeled training samples are available through `dataset[index]` when the
loader uses its default `load_labels=True`.

```bash
python3 prediction_format.py team_predictions.json --dataset data/demo_001/participants --split validate --output submission.json
python3 prediction_evaluate.py submission.json --dataset data/demo_001/participants --split validate --lambda-pixels 25
```

Version 2 predictions can omit fish or windows. The evaluator awards zero
for those fish and keeps them in the denominator. The examples use stride 1
and the illustrative λ of 25 pixels. See the [prediction contract](docs/PREDICTION_FORMAT.md)
for the schema, window configuration, and FDE tiebreak.

For detection mean F1 and tracking IDF1, see the local evaluation layouts in
the [data format guide](docs/DATA_FORMAT.md#local-detection-and-tracking-evaluation).

## Prepare and grow the dataset

Organizers prepare stable chunks with `split_dataset.py` and build private
releases with `release_dataset.py`. The `extra` command retains valid source
frames omitted by the minimum chunk length. `reserve-extra` can move selected
additional chunks into a separate private holdout without changing the original
three split counts. Export the remaining supplement with `public --section extra`.

See [organizer commands](docs/ORGANIZERS.md) and the
[annotation and manifest format](docs/DATA_FORMAT.md).

## Run checks

```bash
python3 -m unittest discover -s tests -v
```

Detection and tracking scoring need Pillow; install it with
`python3 -m pip install -r requirements.txt`. The other competition helpers use
only the standard library. Code and dataset licenses are separate; a code
license has not yet been selected for this repository.
