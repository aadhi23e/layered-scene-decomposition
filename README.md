# Layered Scene Decomposition

A computer vision project that decomposes a single RGB image into
semantic, depth-aware, editable RGBA layers.

## Project goals

1. Semantic grouping of scene content.
2. Instance separation.
3. Relative depth ordering of objects.
4. RGBA layer extraction and image reconstruction.
5. Optional intrinsic decomposition (albedo and shading).

## Development workflow

Experiments are developed in Jupyter notebooks. Reusable, selected
implementations will be moved into `src/layered_scene/`.

## Project status

- [x] Phase 0: Repository and environment setup
- [ ] Phase 1: Inspect 100 MuLAn samples
- [ ] Phase 2: Baseline segmentation
- [ ] Phase 3: Instance separation
- [ ] Phase 4: Depth estimation and ordering
- [ ] Phase 5: RGBA extraction and reconstruction
- [ ] Phase 6: Fusion and refinement
- [ ] Phase 7: Evaluation and optimization
- [ ] Phase 8: User interface
- [ ] Optional: Intrinsic decomposition

## Dataset

Initial dataset: MuLAn.

Review `docs/dataset.md` before downloading or redistributing dataset
content. Dataset and pretrained-model licenses may differ from this
repository's code license.

## Environment

Python 3.12. See the project setup instructions for environment
installation.
