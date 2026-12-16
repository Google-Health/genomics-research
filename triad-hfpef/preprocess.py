# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""CMR cine preprocessing and inference utilities for TRIAD-HFpEF."""

from collections.abc import Sequence
import os

import numpy as np
import pydicom
import tensorflow as tf

DEFAULT_FRAMES_PER_VIEW = 8
DEFAULT_IMAGE_SIZE = 224
VIEW_ORDER = ('lax_4ch', 'lax_3ch', 'lax_2ch')


def get_cine_frame_indices(
    original_image_count: int, image_count: int = DEFAULT_FRAMES_PER_VIEW
) -> list[int]:
  """Returns `image_count` frame indices evenly spaced across one full cine.

  For example, selecting 8 frames from a 20-frame cine returns
  `[0, 2, 5, 7, 10, 12, 15, 17]`, and selecting 4 frames from a 20-frame cine
  returns `[0, 5, 10, 15]`. The last frame (`original_image_count - 1`) is
  intentionally excluded because the first and last frames represent nearly the
  same end-diastolic state in a single cardiac cycle.

  Args:
    original_image_count: Total number of frames in the input cine.
    image_count: Number of frames to sample.

  Returns:
    Strictly increasing list of `image_count` 0-based frame indices.
  """
  if image_count <= 0:
    raise ValueError(f'image_count must be positive: {image_count}')
  if original_image_count < image_count:
    raise ValueError(
        f'{original_image_count} images found, need at least {image_count} '
        'images in cine.'
    )
  return [(i * original_image_count) // image_count for i in range(image_count)]


def load_sorted_cine_from_dicoms(
    dicom_paths: Sequence[str | os.PathLike[str]],
) -> np.ndarray:
  """Loads a single cine's DICOM files sorted by ascending `InstanceNumber`.

  Args:
    dicom_paths: File paths belonging to a single 2D cardiac MRI cine series.

  Returns:
    3D NumPy array of raw pixel intensities with shape `(num_frames, H, W)`.

  Raises:
    ValueError: If `dicom_paths` is empty, any frame is not 2D, or frame shapes
      differ within the series.
  """
  if not dicom_paths:
    raise ValueError('dicom_paths must not be empty.')

  indexed_frames: list[tuple[int, str, np.ndarray]] = []
  for path in dicom_paths:
    path_str = os.fspath(path)
    ds = pydicom.dcmread(path_str)
    instance_number = int(getattr(ds, 'InstanceNumber', 0))
    pixel_array = np.asarray(ds.pixel_array)
    if pixel_array.ndim != 2:
      raise ValueError(
          f'Expected a 2D cine frame in {path_str}, got shape'
          f' {pixel_array.shape}.'
      )
    indexed_frames.append((instance_number, path_str, pixel_array))

  indexed_frames.sort(key=lambda item: (item[0], item[1]))
  first_shape = indexed_frames[0][2].shape
  for _, path_str, frame in indexed_frames:
    if frame.shape != first_shape:
      raise ValueError(
          f'Inconsistent frame shape in cine: {frame.shape} vs {first_shape} '
          f'({path_str}).'
      )
  return np.stack([frame for _, _, frame in indexed_frames], axis=0)


def preprocess_cine_array(
    cine_array: np.ndarray,
    image_count: int = DEFAULT_FRAMES_PER_VIEW,
    image_size: int = DEFAULT_IMAGE_SIZE,
) -> tf.Tensor:
  """Preprocesses a single `(N, H, W)` cine into `(image_count, 224, 224, 3)`.

  Matches the exact training and UK Biobank inference pipeline of the `v3` and
  `v2` TRIAD-CMR checkpoints:
  1. Computes global `cine_min` and `cine_max` across **all `N` frames** of the
     full cine (before frame subsampling).
  2. Selects `image_count` evenly spaced frames via `get_cine_frame_indices`.
  3. Normalizes pixel intensities to `[0, 1]` `float32` using `cine_min` and
     `cine_max`. (Do not rescale to `[-1, 1]` here: `resnet50v2` takes `[0, 1]`
     inputs as is, and `resnet50v2_cine` rescales `[0, 1]` to `[-1, 1]`
     internally.)
  4. Converts single-channel grayscale frames to 3-channel RGB via
     `tf.image.grayscale_to_rgb`.
  5. Resizes to `(image_size, image_size)` while preserving aspect ratio using
     symmetric zero-padding (`tf.image.resize_with_pad`).

  Args:
    cine_array: 3D NumPy array of shape `(num_frames, H, W)` ordered temporally.
    image_count: Number of frames to sample from the cine.
    image_size: Target square spatial resolution in pixels.

  Returns:
    `tf.float32` tensor of shape `(image_count, image_size, image_size, 3)` with
    values in `[0, 1]`.
  """
  cine_np = np.asarray(cine_array)
  if cine_np.ndim != 3:
    raise ValueError(
        f'cine_array must be 3D (num_frames, H, W), got shape {cine_np.shape}.'
    )
  if image_size <= 0:
    raise ValueError(f'image_size must be positive: {image_size}')

  cine_min = np.min(cine_np)
  cine_max = np.max(cine_np)
  if not cine_min < cine_max:
    raise ValueError(
        f'Cine has constant intensity (min={cine_min}, max={cine_max}).'
    )

  indices = get_cine_frame_indices(cine_np.shape[0], image_count)
  selected = cine_np[indices]
  normalized = ((selected - cine_min) / (cine_max - cine_min)).astype(
      np.float32
  )

  rgb = tf.image.grayscale_to_rgb(
      tf.expand_dims(tf.convert_to_tensor(normalized, dtype=tf.float32), -1)
  )
  return tf.image.resize_with_pad(rgb, image_size, image_size)


def preprocess_patient_cines(
    lax_4ch_dicoms: Sequence[str | os.PathLike[str]],
    lax_3ch_dicoms: Sequence[str | os.PathLike[str]],
    lax_2ch_dicoms: Sequence[str | os.PathLike[str]],
    frames_per_view: int = DEFAULT_FRAMES_PER_VIEW,
    image_size: int = DEFAULT_IMAGE_SIZE,
) -> tf.Tensor:
  """Preprocesses a patient's 3 long-axis cines into `(24, 224, 224, 3)`.

  Views are concatenated along axis 0 in the exact `[LAX 4CH, LAX 3CH, LAX 2CH]`
  order expected by the pretrained TRIAD-CMR checkpoint.

  Args:
    lax_4ch_dicoms: DICOM file paths for the long-axis 4-chamber cine.
    lax_3ch_dicoms: DICOM file paths for the long-axis 3-chamber cine.
    lax_2ch_dicoms: DICOM file paths for the long-axis 2-chamber cine.
    frames_per_view: Number of evenly spaced frames sampled per view.
    image_size: Target square spatial resolution in pixels.

  Returns:
    `tf.float32` tensor of shape `(3 * frames_per_view, image_size, image_size,
    3)` with values in `[0, 1]`.
  """
  per_view_tensors = [
      preprocess_cine_array(
          load_sorted_cine_from_dicoms(dicom_paths),
          image_count=frames_per_view,
          image_size=image_size,
      )
      for dicom_paths in (lax_4ch_dicoms, lax_3ch_dicoms, lax_2ch_dicoms)
  ]
  return tf.concat(per_view_tensors, axis=0)


def predict_hfpef(
    model: tf.keras.Model,
    patient_inputs: Sequence[tf.Tensor | np.ndarray] | tf.Tensor | np.ndarray,
    batch_size: int = 32,
    num_targets: int = 1,
) -> np.ndarray:
  """Runs inference with a trained TRIAD-CMR Keras model.

  Because `resnet50v2_cine` and `resnet50v2` include target label inputs in
  their Keras `Model` signature (`[image_inputs, *label_inputs]`) to compute
  weighted binary cross-entropy during training, dummy zero label tensors are
  supplied automatically at inference time.

  Args:
    model: Loaded TRIAD-CMR Keras `Model` (e.g., via
      `tf.keras.models.load_model(..., compile=False)`).
    patient_inputs: Either a single preprocessed patient tensor of shape
      `(image_count, 224, 224, 3)`, a sequence of such per-patient tensors, or a
      batched tensor/array of shape `(N, image_count, 224, 224, 3)`.
    batch_size: Maximum number of patients per forward pass.
    num_targets: Number of label input tensors expected by `model` (`1` for the
      released TRIAD-CMR checkpoints).

  Returns:
    1D `np.float32` array of predicted HFpEF probabilities of shape `(N,)`.
  """
  if batch_size <= 0:
    raise ValueError(f'batch_size must be positive: {batch_size}')
  if isinstance(patient_inputs, (tf.Tensor, np.ndarray)):
    batch = tf.convert_to_tensor(patient_inputs, dtype=tf.float32)
    if batch.shape.rank == 4:
      batch = tf.expand_dims(batch, axis=0)
  else:
    if not patient_inputs:
      return np.empty((0,), dtype=np.float32)
    batch = tf.stack(
        [tf.convert_to_tensor(x, dtype=tf.float32) for x in patient_inputs],
        axis=0,
    )

  if batch.shape.rank != 5:
    raise ValueError(
        'Expected batched input of shape (N, image_count, 224, 224, 3), got '
        f'shape {batch.shape}.'
    )

  num_examples = int(batch.shape[0])
  predictions = []
  for start in range(0, num_examples, batch_size):
    end = min(start + batch_size, num_examples)
    sub_batch = batch[start:end]
    dummy_labels = [
        tf.zeros((end - start, 1), dtype=tf.float32) for _ in range(num_targets)
    ]
    outputs = model.predict_on_batch((sub_batch, *dummy_labels))
    main_pred = np.asarray(
        tf.nest.flatten(outputs)[0], dtype=np.float32
    ).reshape(-1)
    predictions.append(main_pred)
  return np.concatenate(predictions, axis=0)
