# Dataset Notes

## Initial dataset: MuLAn v1.0

Source:
https://huggingface.co/datasets/mulan-dataset/v1.0

Project page:
https://mulan-dataset.github.io/

The first task is to inspect approximately 100 image/annotation pairs.

## What we need to verify

- How annotations are stored and loaded.
- How original images are paired with annotations.
- How background and object layers are represented.
- Whether alpha masks can be reconstructed.
- Whether occluded/inpainted content is available.
- Which fields can support our evaluation.

## Important limitations

MuLAn is useful for instance layers, alpha information, and
occlusion-aware decomposition. Do not assume it provides a complete
semantic segmentation taxonomy or dense metric depth ground truth.

Additional datasets or pretrained models may be needed for semantic
segmentation and depth estimation.

Check dataset and source-image licenses before redistribution.
