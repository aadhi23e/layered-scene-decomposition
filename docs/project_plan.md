# Project Plan

## Objective

Build a system that decomposes a single RGB image into semantically
meaningful, depth-aware RGBA layers that can be recomposed.

## Required outputs

1. Semantic grouping.
2. Instance separation.
3. Relative near-to-far ordering.
4. RGBA layer extraction and reconstruction.

Intrinsic decomposition (albedo and shading) is a stretch goal.

## Development strategy

- Inspect a small dataset sample before downloading the full dataset.
- Experiment in Jupyter notebooks.
- Compare suitable scratch-trained and pretrained/fine-tuned methods.
- Select models using validation data.
- Move reusable, selected implementations into `src/`.
- Reserve test data for final evaluation.

## Hardware constraint

Development GPU: NVIDIA GPU with 4 GB VRAM.

Start with small images, batch size 1, and sequential model execution
where necessary. Optimize for low-resource deployment after the
single-image pipeline works.
