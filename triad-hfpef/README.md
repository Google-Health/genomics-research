## TRIAD-HFpEF

This repository contains code and pretrained model documentation for
**TRIAD-HFpEF**, a tri-modal framework for studying heart failure with preserved
ejection fraction (HFpEF), described in detail in this
[publication](https://doi.org/10.64898/2026.02.07.26345811).

TRIAD-HFpEF consists of three modality-specific models — **TRIAD-LAB**,
**TRIAD-CMR**, and **TRIAD-ECG** — utilizing laboratory measurements, cardiac
magnetic resonance (CMR) imaging, and electrocardiograms, respectively.

This directory provides **TRIAD-CMR** (`models.py` and `preprocess.py`), while
the companion models can be found at:

* [TRIAD-ECG](https://github.com/jackosullivanoxford/TRIAD_ECG_HFPEF/tree/main)
* [TRIAD-LAB](https://github.com/jackosullivanoxford/TRIAD_LAB_HFPEF/tree/main)

--------------------------------------------------------------------------------

## Contents

*   `models.py`: TensorFlow/Keras model definitions, including `resnet50v2_cine`
    (used for the updated TRIAD-CMR checkpoint) and the legacy `resnet50v2`
    architecture.
*   `preprocess.py`: Standalone CMR DICOM cine preprocessing and batched
    inference utilities matching the exact TRIAD-CMR training and UK Biobank
    inference pipeline.
*   `model_checkpoint/README.md`: Download location and configuration details
    for the pretrained TRIAD-CMR checkpoint on Google Cloud Storage.
*   `requirements.txt`: Public Python package dependencies (`numpy`, `pydicom`,
    `tensorflow`).

--------------------------------------------------------------------------------

## Installation

Install the Python dependencies in a Python 3.10+ environment:

```bash
pip install -r requirements.txt
```

> **Compressed DICOM pixel data:** If your DICOM files use lossless JPEG or
> JPEG-LS transfer syntaxes rather than uncompressed pixel arrays, also install
> optional `pydicom` pixel-decoding plugins such as `pylibjpeg`,
> `pylibjpeg-libjpeg`, or `python-gdcm`.

--------------------------------------------------------------------------------

## Model Architecture & Pretrained Checkpoint

The updated **TRIAD-CMR** model (`models.resnet50v2_cine`) predicts an HFpEF
probability in `(0, 1)` from **24 long-axis CMR frames per study** (`8` evenly
spaced frames across the cardiac cycle from each of `3` views: `LAX 4CH`,
`LAX 3CH`, and `LAX 2CH`):

*   **Input rescaling**: Expects `[0, 1]` `float32` image tensors of shape
    `(batch_size, 24, 224, 224, 3)` and rescales them internally to `[-1, 1]`
    via a built-in `Rescaling(scale=2.0, offset=-1.0)` layer.
*   **Shared ResNet50V2 backbone**: Applies ImageNet-pretrained
    `tf.keras.applications.ResNet50V2(include_top=False, pooling='avg')` across
    all 24 frames simultaneously via `TimeDistributed`, producing a
    `2,048`-dimensional pooled convolutional feature vector per frame.
*   **Frame projection & aggregation (`frame_aggregation='concat'`)**: Applies
    dropout (`0.5`), projects each frame's `2,048`-d vector to `256` dimensions
    with a shared ReLU dense layer, flattens all `24 × 256 = 6,144` features to
    preserve view and cardiac-phase ordering, applies dropout (`0.5`), and
    outputs the predicted HFpEF probability through a sigmoid `Dense(1)` head.

Pretrained SavedModel checkpoints are hosted on Google Cloud Storage under
[`gs://brain-genomics-public/research/triad-hfpef/model_checkpoint`](https://console.cloud.google.com/storage/browser/brain-genomics-public/research/triad-hfpef/model_checkpoint).
The `resnet50v2_cine` checkpoint described above is in `v2/` (see
[`model_checkpoint/README.md`](model_checkpoint/README.md)).

--------------------------------------------------------------------------------

## CMR Data Preprocessing Specification

To run the pretrained TRIAD-CMR checkpoint on your own cardiac MRI studies (or
prepare matching training data), preprocess each study using the exact steps
implemented in `preprocess.py`:

### 1. Required Views and Exact View Order

Each study requires **three long-axis steady-state free precession (SSFP) cine
views**, concatenated along the frame axis in **this exact order**:

1.  **LAX 4-chamber (`LAX 4CH`)** — frames `0..7`
2.  **LAX 3-chamber (`LAX 3CH`)** — frames `8..15`
3.  **LAX 2-chamber (`LAX 2CH`)** — frames `16..23`

Because `frame_aggregation='concat'` flattens the 24 per-frame feature vectors
before the final dense layer, changing the view order changes which weights are
applied to each view.

*   **Common DICOM `SeriesDescription` examples**:
    *   Clinical scanners: `4CH FIESTA BH`, `CINE 4CH TRUFISP` (`LAX 4CH`);
        `3CH FIESTA BH`, `LV3CH FIESTA-cine BH`, `CINE 3CH TRUFISP` (`LAX 3CH`);
        `2CH FIESTA BH`, `LV2CH FIESTA-cine BH`, `CINE 2CH TRUFISP` (`LAX 2CH`).
    *   UK Biobank CMR: `CINE_segmented_LAX_4Ch`, `CINE_segmented_LAX_3Ch`,
        `CINE_segmented_LAX_2Ch`.
*   **Multiple studies or repeated series**: If a participant has multiple exams
    or repeated acquisitions for the same view, exclude any series in which any
    DICOM frame fails pixel decoding, then select the latest `AcquisitionDate`
    (breaking ties by highest `AccessionNumber` and `SeriesNumber`). Each cine
    must represent a single-slice 2D temporal series with at least `8` frames of
    identical spatial dimensions `(H, W)`.

### 2. Temporal Sorting Within Each Cine

Sort all `N` DICOM files (`N >= 8`) belonging to a view's cine series in
ascending order of DICOM `InstanceNumber`, and stack their 2D `pixel_array`
slices into a 3D array `cine_array` of shape `(N, H, W)`.

### 3. Full-Cine Min-Max Intensity Statistics

Before subsampling frames, compute the global minimum and maximum pixel values
across **all `N` frames** of that view's cine:

```python
cine_min = np.min(cine_array)  # over all N frames in the cine
cine_max = np.max(cine_array)  # must satisfy cine_min < cine_max
```

### 4. Uniform 8-Frame Cardiac-Cycle Sampling

Sample `k = 8` frames evenly spaced across the full cine of length `N` using
integer floor division (`preprocess.get_cine_frame_indices(N, 8)`):

```python
indices = [(i * N) // 8 for i in range(8)]
```

For example:

*   `N = 20` frames -> `[0, 2, 5, 7, 10, 12, 15, 17]`
*   `N = 30` frames -> `[0, 3, 7, 11, 15, 18, 22, 26]`
*   `N = 50` frames -> `[0, 6, 12, 18, 25, 31, 37, 43]`

The final frame `N - 1` is intentionally not targeted because frame `0` and
frame `N - 1` capture nearly the same end-diastolic phase of the cardiac cycle,
while uniform spacing across `[0, N)` captures both systole and diastole.

### 5. `[0, 1]` Normalization, RGB Conversion, and Aspect-Preserving Resize

1.  **Normalize to `[0, 1]` (`float32`)** using the full-cine `cine_min` and
    `cine_max` from Step 3:

    ```python
    selected = ((cine_array[indices] - cine_min) / (cine_max - cine_min)).astype(
        np.float32
    )
    ```

    *(Important: keep pixel values in `[0, 1]`. Do **not** rescale to `[-1, 1]`
    yourself — `resnet50v2_cine` applies `Rescaling(scale=2.0, offset=-1.0)`
    inside the model.)*
2.  **Convert grayscale to 3-channel RGB** by repeating the channel dimension
    (`tf.image.grayscale_to_rgb`), yielding shape `(8, H, W, 3)`.
3.  **Resize to `224 × 224` with aspect-ratio-preserving zero-padding** via
    `tf.image.resize_with_pad(rgb, 224, 224)`, yielding shape `(8, 224, 224, 3)`
    (`tf.float32`).

### 6. Concatenate Views and Supply Dummy Target Input at Inference

Concatenate `[lax_4ch, lax_3ch, lax_2ch]` along axis `0` to obtain a single
patient tensor of shape `(24, 224, 224, 3)`, and batch across `B` patients to
shape `(B, 24, 224, 224, 3)`.

Because the Keras `Model` includes label input tensors
(`[image_input, label_input_0]`) so weighted binary cross-entropy can be
computed via `model.add_loss(...)` during training, pass a dummy zero tensor
`tf.zeros((B, 1), dtype=tf.float32)` as the second input when calling the loaded
SavedModel directly (handled automatically by `preprocess.predict_hfpef`).

--------------------------------------------------------------------------------

## Quickstart: Running Inference on Your Own CMR DICOMs

1.  **Download the pretrained SavedModel checkpoint**:

```bash
mkdir -p ./triad_cmr_ckpt
gcloud storage cp -r \
  gs://brain-genomics-public/research/triad-hfpef/model_checkpoint/v2/* \
  ./triad_cmr_ckpt/
```

2.  **Preprocess LAX 4CH, 3CH, and 2CH DICOM series and predict HFpEF
    probability**:

```python
import glob
import tensorflow as tf
import preprocess

model = tf.keras.models.load_model('./triad_cmr_ckpt', compile=False)

patient_tensor = preprocess.preprocess_patient_cines(
    lax_4ch_dicoms=glob.glob('/path/to/study/lax_4ch/*.dcm'),
    lax_3ch_dicoms=glob.glob('/path/to/study/lax_3ch/*.dcm'),
    lax_2ch_dicoms=glob.glob('/path/to/study/lax_2ch/*.dcm'),
)

probs = preprocess.predict_hfpef(model, [patient_tensor])
print(f'Predicted HFpEF probability: {probs[0]:.4f}')
```

If your cines are already loaded as temporally sorted 3D NumPy arrays of shape
`(num_frames, H, W)` for each view, call `preprocess.preprocess_cine_array`
directly:

```python
import tensorflow as tf
import preprocess

patient_tensor = tf.concat(
    [
        preprocess.preprocess_cine_array(lax_4ch_array),
        preprocess.preprocess_cine_array(lax_3ch_array),
        preprocess.preprocess_cine_array(lax_2ch_array),
    ],
    axis=0,
)
probs = preprocess.predict_hfpef(model, patient_tensor)
```

--------------------------------------------------------------------------------

## Training From Scratch

To instantiate and train `resnet50v2_cine` on your own dataset of preprocessed
`(24, 224, 224, 3)` tensors and binary or soft `[0, 1]` labels:

```python
import tensorflow as tf
import models

model = models.resnet50v2_cine(
    image_count=24,
    view_count=3,
    target_count=1,
    main_target_weight=1.0,
    pretrain_weights='imagenet',
    frame_aggregation='concat',
    frame_feature_size=256,
    dropout_rate=0.5,
)
schedule = tf.keras.optimizers.schedules.CosineDecay(
    initial_learning_rate=0.0,
    decay_steps=19500,
    warmup_target=1e-5,
    warmup_steps=500,
)
model.compile(optimizer=tf.keras.optimizers.AdamW(learning_rate=schedule))

# Each dataset element is a 1-tuple `((images_batch, labels_batch),)` where
# `images_batch` has shape `(batch_size, 24, 224, 224, 3)` in `[0, 1]` and
# `labels_batch` has shape `(batch_size, 1)` in `[0, 1]`.
model.fit(train_dataset, validation_data=val_dataset, epochs=20)
```

--------------------------------------------------------------------------------

## Notes

NOTE: the content of this research code repository
(i) is not intended to be a medical device; and
(ii) is not intended for clinical use of any kind,
including but not limited to diagnosis or prognosis.

This is not an officially supported Google product.
