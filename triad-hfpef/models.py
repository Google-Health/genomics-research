# Copyright 2025 Google LLC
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
"""Model definitions for TRIAD-CMR HFpEF prediction."""

from collections.abc import Sequence

import tensorflow as tf


def _validate_main_target_weight(
    target_count: int, main_target_weight: float
) -> None:
  """Validates `main_target_weight` against `target_count`."""
  if main_target_weight < 0.0 or main_target_weight > 1.0:
    raise ValueError('Main target weight must be between 0 and 1.')
  elif target_count == 1 and main_target_weight != 1.0:
    raise ValueError(
        'Main target weight must be 1.0 when there is only one target.'
    )
  elif target_count > 1 and main_target_weight == 1.0:
    raise ValueError(
        'Main target weight must be <1 when there are multiple targets.'
    )


def _add_weighted_binary_crossentropy(
    model: tf.keras.Model,
    label_inputs: Sequence[tf.Tensor],
    outputs: Sequence[tf.Tensor],
    main_target_weight: float,
) -> None:
  """Adds weighted binary cross-entropy loss and per-target metrics to `model`.

  Args:
    model: The Keras model to attach the loss and metrics to.
    label_inputs: One label input tensor per prediction target.
    outputs: One predicted probability tensor per prediction target.
    main_target_weight: Weight of the primary (first) target; any remaining
      weight is divided evenly across auxiliary targets.
  """
  target_count = len(outputs)
  assert target_count == len(label_inputs)
  losses = [
      tf.keras.backend.binary_crossentropy(
          label_inputs[i],
          outputs[i],
          from_logits=False,
      )
      for i in range(target_count)
  ]
  if target_count == 1:
    weights = [1.0]
  else:
    weights = [main_target_weight] + [
        (1 - main_target_weight) / (target_count - 1)
    ] * (target_count - 1)
  assert len(losses) == len(weights)
  combined_loss = 0
  for i in range(target_count):
    model.add_metric(
        losses[i],
        name=f'binary_crossentropy_{i}',
    )
    combined_loss += weights[i] * losses[i]
  model.add_loss(combined_loss)


def resnet50v2(
    image_count: int,
    target_count: int = 1,
    main_target_weight: float = 1.0,
    pretrain_weights: str | None = 'imagenet',
    name: str = 'resnet50v2',
) -> tf.keras.Model:
  """ResNet50V2 multi-frame classification model.

  Each frame is represented by the 1,000-way ImageNet softmax probabilities of a
  shared `ResNet50V2(include_top=True)` backbone, and the per-frame outputs are
  concatenated in frame order before the prediction heads. Input pixel
  intensities in `[0, 1]` are passed to the backbone as is: unlike
  `resnet50v2_cine`, this model neither rescales its inputs nor applies dropout.

  Image inputs must have shape `(batch, image_count, 224, 224, 3)`. The `v3` and
  `v1` TRIAD-CMR checkpoints use this model with `image_count=24`
  (`[LAX 4CH, LAX 3CH, LAX 2CH]`, 8 frames per view); the `v2` checkpoint uses
  `resnet50v2_cine`.

  Args:
    image_count: Total number of frames per input example.
    target_count: Number of binary or soft `[0, 1]` targets to predict.
    main_target_weight: Weight of the first target when `target_count > 1` (must
      be `1.0` when `target_count == 1`).
    pretrain_weights: `'imagenet'` or `None`.
    name: Keras model name.

  Returns:
    A Keras `Model` taking `[image_inputs, *label_inputs]` and returning one
    predicted probability tensor per target.
  """
  if pretrain_weights and pretrain_weights != 'imagenet':
    raise ValueError(f'Unsupported pretrain_weights: {pretrain_weights}')
  _validate_main_target_weight(target_count, main_target_weight)
  image_shape = [224, 224, 3]
  image_inputs = tf.keras.Input(
      shape=[image_count] + image_shape, name=f'{name}_input'
  )
  label_inputs = [
      tf.keras.Input(shape=[1], name=f'{name}_label_{i}')
      for i in range(target_count)
  ]
  x = image_inputs
  shared_backbone = tf.keras.applications.ResNet50V2(
      include_top=True,
      weights=pretrain_weights,
  )
  output_lists = []
  for i in range(image_count):
    x_i = tf.gather(x, indices=i, axis=1, name=f'{name}_slice{i}')
    output_lists.append(shared_backbone(x_i))

  x = tf.keras.layers.Concatenate(name=f'{name}_concat', axis=-1)(output_lists)
  outputs = [
      tf.keras.layers.Dense(
          units=1,
          activation='sigmoid',
          name=f'{name}_pred_{i}',
      )(x)
      for i in range(target_count)
  ]
  assert len(outputs) == len(label_inputs)
  model = tf.keras.Model(
      inputs=[image_inputs] + label_inputs, outputs=outputs, name=name
  )
  _add_weighted_binary_crossentropy(
      model, label_inputs, outputs, main_target_weight
  )
  return model


def resnet50v2_cine(
    image_count: int,
    view_count: int = 1,
    target_count: int = 1,
    main_target_weight: float = 1.0,
    pretrain_weights: str | None = 'imagenet',
    frame_aggregation: str = 'concat',
    frame_feature_size: int = 256,
    dropout_rate: float = 0.5,
    freeze_backbone: bool = False,
    name: str = 'resnet50v2_cine',
) -> tf.keras.Model:
  """ResNet50V2 cine model using pooled 2,048-d convolutional features.

  This model shares the `[image_inputs, *label_inputs]` signature of
  `resnet50v2` and differs from it as follows:

  * Each frame is represented by the 2,048-dimensional globally average-pooled
    convolutional features of `ResNet50V2(include_top=False, pooling='avg')`
    rather than the 1,000-way ImageNet softmax probabilities.
  * Input pixel intensities in `[0, 1]` are rescaled internally to `[-1, 1]`
    (`Rescaling(scale=2.0, offset=-1.0)`), matching the input range expected by
    ImageNet-pretrained ResNetV2 weights.
  * All frames pass through the shared backbone via `TimeDistributed`, computing
    batch-normalization statistics across all frames in the batch.
  * Dropout is applied before the projection and prediction heads.

  Image inputs must have shape `(batch, image_count, 224, 224, 3)`, ordered by
  view first (all frames of view 1 in temporal order, followed by all frames of
  view 2, etc.). The `v2` TRIAD-CMR checkpoint uses `image_count=24`,
  `view_count=3` (`[LAX 4CH, LAX 3CH, LAX 2CH]`, 8 frames per view),
  `frame_aggregation='concat'`, `frame_feature_size=256`, and
  `dropout_rate=0.5`.

  Args:
    image_count: Total number of frames across all views.
    view_count: Number of cardiac MRI views (e.g., `3` for LAX 4CH, 3CH, and
      2CH). Must evenly divide `image_count`.
    target_count: Number of binary or soft `[0, 1]` targets to predict.
    main_target_weight: Weight of the first target when `target_count > 1` (must
      be `1.0` when `target_count == 1`).
    pretrain_weights: `'imagenet'` or `None`.
    frame_aggregation: `'concat'` projects each frame to `frame_feature_size`
      dimensions with a shared ReLU dense layer and flattens across all `(view,
      frame)` positions, preserving cardiac phase and view identity; `'mean'`
      averages the 2,048-d features across frames within each view and
      concatenates the per-view representations.
    frame_feature_size: Per-frame projection dimension when `frame_aggregation
      == 'concat'`.
    dropout_rate: Dropout rate in `[0, 1)` applied before projection/prediction.
    freeze_backbone: If `True`, freezes the ResNet50V2 backbone weights and runs
      its batch-normalization layers in inference mode.
    name: Keras model name.

  Returns:
    A Keras `Model` taking `[image_inputs, *label_inputs]` and returning one
    predicted probability tensor per target.
  """
  if pretrain_weights and pretrain_weights != 'imagenet':
    raise ValueError(f'Unsupported pretrain_weights: {pretrain_weights}')
  if frame_aggregation not in ('concat', 'mean'):
    raise ValueError(f'Unsupported frame_aggregation: {frame_aggregation}')
  if view_count <= 0 or image_count % view_count != 0:
    raise ValueError(
        f'view_count ({view_count}) must divide image_count ({image_count}).'
    )
  if dropout_rate < 0.0 or dropout_rate >= 1.0:
    raise ValueError(f'dropout_rate must be in [0, 1): {dropout_rate}')
  _validate_main_target_weight(target_count, main_target_weight)
  frames_per_view = image_count // view_count
  image_shape = [224, 224, 3]
  image_inputs = tf.keras.Input(
      shape=[image_count] + image_shape, name=f'{name}_input'
  )
  label_inputs = [
      tf.keras.Input(shape=[1], name=f'{name}_label_{i}')
      for i in range(target_count)
  ]
  # Rescale [0, 1] inputs to [-1, 1], equivalent to
  # `tf.keras.applications.resnet_v2.preprocess_input` on [0, 255] images.
  x = tf.keras.layers.Rescaling(scale=2.0, offset=-1.0, name=f'{name}_rescale')(
      image_inputs
  )
  backbone = tf.keras.applications.ResNet50V2(
      include_top=False,
      weights=pretrain_weights,
      input_shape=image_shape,
      pooling='avg',
  )
  backbone.trainable = not freeze_backbone
  # Shape: (batch, image_count, 2048).
  x = tf.keras.layers.TimeDistributed(backbone, name=f'{name}_backbone')(x)
  if frame_aggregation == 'concat':
    x = tf.keras.layers.Dropout(dropout_rate, name=f'{name}_frame_dropout')(x)
    x = tf.keras.layers.Dense(
        units=frame_feature_size,
        activation='relu',
        name=f'{name}_frame_dense',
    )(x)
    x = tf.keras.layers.Flatten(name=f'{name}_concat')(x)
  else:
    # Average over frames within each view:
    # (batch, view_count, frames_per_view, 2048) -> (batch, view_count, 1, 2048)
    x = tf.keras.layers.Reshape(
        (view_count, frames_per_view, x.shape[-1]), name=f'{name}_by_view'
    )(x)
    x = tf.keras.layers.AveragePooling2D(
        pool_size=(1, frames_per_view), name=f'{name}_frame_mean'
    )(x)
    x = tf.keras.layers.Flatten(name=f'{name}_concat')(x)
  x = tf.keras.layers.Dropout(dropout_rate, name=f'{name}_dropout')(x)
  outputs = [
      tf.keras.layers.Dense(
          units=1,
          activation='sigmoid',
          name=f'{name}_pred_{i}',
      )(x)
      for i in range(target_count)
  ]
  model = tf.keras.Model(
      inputs=[image_inputs] + label_inputs, outputs=outputs, name=name
  )
  _add_weighted_binary_crossentropy(
      model, label_inputs, outputs, main_target_weight
  )
  return model
