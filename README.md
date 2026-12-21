# Layered Representations from a Single Image

A small college project that creates a layered representation of an RGB image using pretrained computer-vision models.

## What it does

1. Uses **YOLO11n-seg** to detect and segment supported foreground object classes.
2. Uses **Depth Anything V2 Small** to estimate relative depth.
3. Assigns a near-to-far order to detected objects.
4. Exports transparent RGBA PNGs for detected objects and the remaining background.
5. Creates a **simple approximate albedo/shading split** using image brightness and Gaussian blur.
6. Reconstructs the image by compositing the saved RGBA layers.
7. Saves a depth visualization and JSON metadata.

## Requirements

- Python 3.9 or newer
- PyTorch
- A CUDA-compatible GPU is optional. CPU execution is supported but slower.
- Internet access on the first run may be needed to download pretrained model weights.

Install the packages:

```bash
pip install ultralytics transformers torch torchvision pillow opencv-python numpy
```

For GPU support, install the CUDA-compatible PyTorch build recommended by the official PyTorch installation selector:
https://pytorch.org/get-started/locally/

## Run

Process one image:

```bash
python layered_image.py input.jpg
```

Process multiple images:

```bash
python layered_image.py image1.jpg image2.png
```

Choose output folder and device:

```bash
python layered_image.py input.jpg --output outputs --device cuda
```

Useful options:

| Option | Default | Description |
|---|---:|---|
| `--output` | `outputs/layered_results` | Output directory |
| `--device` | `auto` | `auto`, `cuda`, or `cpu` |
| `--imgsz` | `512` | YOLO inference image size |
| `--conf` | `0.25` | Detection confidence threshold |
| `--iou` | `0.7` | NMS IoU threshold |

## Output structure

```text
outputs/
└── layered_results/
    └── input/
        ├── reconstructed_image.png
        ├── depth_map.png
        ├── albedo_full.png
        ├── shading_full.png
        ├── instance_metadata.json
        └── object_layers/
            ├── layer_01_person_01/
            │   ├── rgba.png
            │   ├── albedo.png
            │   └── shading.png
            └── background/
                ├── rgba.png
                ├── albedo.png
                └── shading.png
```

The exact object folders depend on what YOLO detects in the input image.

## Important notes and limitations

- The depth output is **relative depth**, not measured distance in metres.
- YOLO only detects classes supported by its pretrained model. Undetected objects will not receive their own object layer.
- The background layer contains all pixels not assigned to detected object masks. It is not a full semantic segmentation of sky, road, walls, grass, etc.
- The albedo and shading images are a **basic image-processing approximation**, not the output of a dedicated intrinsic-image decomposition network. They are included as a simple demonstration of the assignment's appearance-splitting idea.
- Hidden parts of objects are not reconstructed. The program does not perform object completion or inpainting.
- The reconstructed image should be close to the input because the exported layers are made from the original visible pixels. Small differences can occur due to mask boundaries and overlap handling.

## Project pipeline

```text
RGB input
   |
   +--> YOLO instance segmentation
   |
   +--> Depth Anything V2 depth estimation
   |
   +--> Depth ordering and overlap handling
   |
   +--> RGBA object/background layer export
   |
   +--> Approximate albedo and shading export
   |
   +--> Image reconstruction + metadata
```

## GPU troubleshooting

The program prints the selected processing device near the start.

- If it prints `PROCESSING DEVICE: CUDA`, CUDA was detected.
- If it prints `PROCESSING DEVICE: CPU`, PyTorch did not detect a usable CUDA device or `--device cpu` was selected.
- The first run can be slower because model weights and dependencies may need to be downloaded or initialized.
- Check CUDA availability with:

```bash
python -c "import torch; print('CUDA available:', torch.cuda.is_available()); print('PyTorch CUDA:', torch.version.cuda); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'Not detected')"
```

Run explicitly on CUDA with:

```bash
python layered_image.py input.jpg --device cuda
```

A long total runtime does not by itself prove that the GPU is unused. Check the printed device and the per-stage timing messages to identify the slow stage.

## Files

- `layered_image.py` — main application
- `README.md` — setup and usage guide
- `project_report.pdf` — short project report

## License

For academic/educational use. Check the licenses and usage terms of the pretrained models and libraries before redistributing their weights or using them commercially.
