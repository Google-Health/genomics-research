## TRIAD-HFpEF model checkpoints

Due to GitHub file size limitations (each TensorFlow `SavedModel` is roughly 300
MB), the trained TRIAD-HFpEF (`TRIAD-CMR`) model checkpoints are hosted on
Google Cloud Storage under
[`gs://brain-genomics-public/research/triad-hfpef/model_checkpoint`](https://console.cloud.google.com/storage/browser/brain-genomics-public/research/triad-hfpef/model_checkpoint):

*   `v2/` (current): The `models.resnet50v2_cine` checkpoint. The download
    command, architecture, and input format below describe this version.
*   `v1/`: The checkpoint from the original release, which uses the legacy
    `models.resnet50v2` architecture.

### Downloading the Checkpoint

```bash
mkdir -p ./triad_cmr_ckpt
gcloud storage cp -r \
  gs://brain-genomics-public/research/triad-hfpef/model_checkpoint/v2/* \
  ./triad_cmr_ckpt/
```

### Checkpoint Architecture & Input Summary

*   **Architecture**: `models.resnet50v2_cine` (`image_count=24`,
    `view_count=3`, `target_count=1`, `frame_aggregation='concat'`,
    `frame_feature_size=256`, `dropout_rate=0.5`), trained with `AdamW`
    (`lr=1e-5` peak with linear warmup and cosine decay) and selected by minimum
    validation binary cross-entropy loss.
*   **Expected input**: `[image_tensor, dummy_label_tensor]`, where
    `image_tensor` has shape `(batch_size, 24, 224, 224, 3)` (`float32` in
    `[0, 1]`, ordered as `8` evenly spaced frames each of
    `[LAX 4CH, LAX 3CH, LAX 2CH]`) and `dummy_label_tensor` has shape
    `(batch_size, 1)` (`float32` zeros at inference time). See
    [`README.md`](https://github.com/Google-Health/genomics-research/blob/main/triad-hfpef/README.md)
    and
    [`preprocess.py`](https://github.com/Google-Health/genomics-research/blob/main/triad-hfpef/preprocess.py)
    for end-to-end DICOM preprocessing and inference examples.

## Notes

NOTE: the content of this research code repository
(i) is not intended to be a medical device; and
(ii) is not intended for clinical use of any kind,
including but not limited to diagnosis or prognosis.

This is not an officially supported Google product.
