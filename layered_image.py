"""
Layered Representations from a Single Image
-------------------------------------------

College-project implementation:
1. YOLO instance segmentation for foreground objects
2. Depth Anything V2 for relative depth estimation
3. Near-to-far layer ordering
4. RGBA object and background layers
5. Simple approximate albedo/shading decomposition
6. Image reconstruction and JSON metadata

Install dependencies:
    pip install ultralytics transformers torch torchvision pillow opencv-python numpy

Run:
    python layered_image.py input.jpg
    python layered_image.py image1.jpg image2.png --output outputs

Notes:
- The albedo/shading split is a simple approximation, not a physically accurate
  intrinsic-image model.
- The background layer contains pixels not assigned to detected objects.
- Hidden/occluded parts of objects are not magically recovered.
- Depth Anything provides relative depth, not real-world distance.
"""

from pathlib import Path
import argparse
import gc
import json
import time

import cv2
import numpy as np
import torch
from PIL import Image
from ultralytics import YOLO
from transformers import AutoImageProcessor, AutoModelForDepthEstimation


# ------------------------------------------------------------
# 1. CONFIGURATION
# ------------------------------------------------------------

YOLO_MODEL_NAME = "yolo11n-seg.pt"
DEPTH_MODEL_NAME = "depth-anything/Depth-Anything-V2-Small-hf"

DEFAULT_IMAGE_SIZE = 512
DEFAULT_CONFIDENCE = 0.25
DEFAULT_IOU = 0.7

# For this Depth Anything model, larger predicted values are generally
# treated as nearer. Check this convention on your own sample images.
NEAR_IS_HIGHER = True


# ------------------------------------------------------------
# 2. DEVICE
# ------------------------------------------------------------

def get_device(requested_device):
    if requested_device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"

    if requested_device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested, but CUDA is unavailable.")

    return requested_device


def synchronize(device):
    if device == "cuda":
        torch.cuda.synchronize()


def print_device_info(device):
    print("\n" + "=" * 55)
    print("PROCESSING DEVICE:", device.upper())
    print("=" * 55)

    if device == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))
        memory = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        print(f"GPU memory: {memory:.2f} GB")
    else:
        print("Running on CPU")


# ------------------------------------------------------------
# 3. LOAD MODELS
# ------------------------------------------------------------

def load_models(device):
    print("\nLoading pretrained models...")
    start = time.perf_counter()

    segmentation_model = YOLO(YOLO_MODEL_NAME)

    depth_processor = AutoImageProcessor.from_pretrained(DEPTH_MODEL_NAME)
    depth_model = AutoModelForDepthEstimation.from_pretrained(DEPTH_MODEL_NAME)
    depth_model = depth_model.to(device)
    depth_model.eval()

    print(f"Models loaded in {time.perf_counter() - start:.2f} seconds")

    return segmentation_model, depth_processor, depth_model


# ------------------------------------------------------------
# 4. LOAD IMAGE
# ------------------------------------------------------------

def load_image(image_path):
    image = Image.open(image_path).convert("RGB")
    image_np = np.array(image)
    height, width = image_np.shape[:2]
    return image, image_np, width, height


# ------------------------------------------------------------
# 5. YOLO INSTANCE SEGMENTATION
# ------------------------------------------------------------

def run_segmentation(model, image_np, device, image_size, confidence, iou):
    synchronize(device)
    start = time.perf_counter()

    yolo_device = 0 if device == "cuda" else "cpu"

    results = model.predict(
        source=image_np,
        imgsz=image_size,
        conf=confidence,
        iou=iou,
        device=yolo_device,
        retina_masks=True,
        verbose=False
    )

    synchronize(device)
    elapsed = time.perf_counter() - start

    result = results[0]
    instances = []

    if result.masks is not None and result.boxes is not None:
        masks = result.masks.data.cpu().numpy()
        class_ids = result.boxes.cls.cpu().numpy().astype(int)
        confidences = result.boxes.conf.cpu().numpy()

        for index, mask in enumerate(masks):
            if mask.shape != image_np.shape[:2]:
                mask = cv2.resize(
                    mask,
                    (image_np.shape[1], image_np.shape[0]),
                    interpolation=cv2.INTER_LINEAR
                )

            mask = mask > 0.5

            if not np.any(mask):
                continue

            class_id = int(class_ids[index])

            instances.append({
                "instance_id": len(instances) + 1,
                "class_id": class_id,
                "class_name": model.names[class_id],
                "confidence": float(confidences[index]),
                "mask": mask
            })

    print(f"Segmentation time: {elapsed:.2f} seconds")
    print("Detected objects:", len(instances))

    return instances, elapsed


# ------------------------------------------------------------
# 6. DEPTH ESTIMATION
# ------------------------------------------------------------

def run_depth_estimation(image, processor, model, device, width, height):
    synchronize(device)
    start = time.perf_counter()

    inputs = processor(images=image, return_tensors="pt")
    inputs = {key: value.to(device) for key, value in inputs.items()}

    with torch.inference_mode():
        outputs = model(**inputs)

        predicted_depth = outputs.predicted_depth
        predicted_depth = torch.nn.functional.interpolate(
            predicted_depth.unsqueeze(1),
            size=(height, width),
            mode="bicubic",
            align_corners=False
        ).squeeze()

    synchronize(device)
    elapsed = time.perf_counter() - start

    depth_map = predicted_depth.cpu().numpy().astype(np.float32)

    print(f"Depth estimation time: {elapsed:.2f} seconds")
    return depth_map, elapsed


# ------------------------------------------------------------
# 7. DEPTH ORDERING
# ------------------------------------------------------------

def calculate_depth_order(instances, depth_map):
    for item in instances:
        values = depth_map[item["mask"]]

        if values.size == 0:
            item["depth"] = 0.0
        else:
            # Median is less affected by extreme depth values than mean.
            item["depth"] = float(np.median(values))

    instances.sort(
        key=lambda item: item["depth"],
        reverse=NEAR_IS_HIGHER
    )

    for order, item in enumerate(instances, start=1):
        item["depth_order"] = order

    return instances


# ------------------------------------------------------------
# 8. RESOLVE OVERLAPPING MASKS
# ------------------------------------------------------------

def create_owner_map(instances, depth_map):
    height, width = depth_map.shape
    owner_map = np.full((height, width), -1, dtype=np.int32)

    if NEAR_IS_HIGHER:
        best_depth = np.full((height, width), -np.inf, dtype=np.float32)
    else:
        best_depth = np.full((height, width), np.inf, dtype=np.float32)

    for index, item in enumerate(instances):
        mask = item["mask"]

        if NEAR_IS_HIGHER:
            better_depth = depth_map > best_depth
        else:
            better_depth = depth_map < best_depth

        assign_pixels = mask & better_depth
        owner_map[assign_pixels] = index
        best_depth[assign_pixels] = depth_map[assign_pixels]

    return owner_map


# ------------------------------------------------------------
# 9. SIMPLE ALBEDO AND SHADING APPROXIMATION
# ------------------------------------------------------------

def estimate_albedo_shading(image_np):
    """
    A simple educational approximation:

        Image ~= Albedo * Shading

    Shading is estimated from a blurred grayscale brightness image.
    Albedo is estimated by dividing RGB values by the shading estimate.

    This is not a trained intrinsic-image decomposition model.
    """

    image_float = image_np.astype(np.float32) / 255.0

    # Estimate smooth illumination from image brightness.
    gray = cv2.cvtColor(image_np, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0

    # Large blur gives a smooth approximation of illumination.
    shading = cv2.GaussianBlur(gray, (0, 0), sigmaX=25, sigmaY=25)

    # Avoid division by zero and very dark values.
    shading = np.maximum(shading, 0.08)

    # Normalize shading around an average value of 1.
    shading = shading / (np.mean(shading) + 1e-8)
    shading = np.clip(shading, 0.15, 2.0)

    # Estimate albedo.
    albedo = image_float / shading[:, :, np.newaxis]
    albedo = np.clip(albedo, 0.0, 1.0)

    albedo_uint8 = (albedo * 255).astype(np.uint8)

    # Save shading as a grayscale RGB image for easy viewing.
    shading_display = np.clip(shading / 2.0, 0.0, 1.0)
    shading_uint8 = (shading_display * 255).astype(np.uint8)
    shading_rgb = np.repeat(shading_uint8[:, :, np.newaxis], 3, axis=2)

    return albedo_uint8, shading_rgb


# ------------------------------------------------------------
# 10. SAVE RGBA AND INTRINSIC LAYERS
# ------------------------------------------------------------

def save_rgba_layer(image_np, mask, output_path):
    height, width = image_np.shape[:2]

    rgba = np.zeros((height, width, 4), dtype=np.uint8)
    rgba[:, :, :3] = image_np
    rgba[:, :, 3] = mask.astype(np.uint8) * 255

    Image.fromarray(rgba, mode="RGBA").save(output_path)


def save_intrinsic_layer(albedo, shading, mask, folder):
    save_rgba_layer(albedo, mask, folder / "albedo.png")
    save_rgba_layer(shading, mask, folder / "shading.png")


def save_object_layers(image_np, instances, owner_map, albedo, shading, output_dir):
    layer_dir = output_dir / "object_layers"
    layer_dir.mkdir(parents=True, exist_ok=True)

    for index, item in enumerate(instances):
        final_mask = owner_map == index

        safe_name = "".join(
            character if character.isalnum() or character in "-_" else "_"
            for character in item["class_name"]
        )

        folder_name = f"layer_{item['depth_order']:02d}_{safe_name}_{item['instance_id']:02d}"
        object_folder = layer_dir / folder_name
        object_folder.mkdir(parents=True, exist_ok=True)

        save_rgba_layer(
            image_np,
            final_mask,
            object_folder / "rgba.png"
        )

        save_intrinsic_layer(
            albedo,
            shading,
            final_mask,
            object_folder
        )

        item["layer_folder"] = folder_name

    return layer_dir


def save_background_layer(image_np, owner_map, albedo, shading, output_dir):
    layer_dir = output_dir / "object_layers" / "background"
    layer_dir.mkdir(parents=True, exist_ok=True)

    background_mask = owner_map == -1

    save_rgba_layer(
        image_np,
        background_mask,
        layer_dir / "rgba.png"
    )

    save_intrinsic_layer(
        albedo,
        shading,
        background_mask,
        layer_dir
    )

    return layer_dir / "rgba.png"


# ------------------------------------------------------------
# 11. SAVE DEPTH VISUALIZATION
# ------------------------------------------------------------

def save_depth_visualization(depth_map, output_path):
    depth_min = float(np.min(depth_map))
    depth_max = float(np.max(depth_map))

    if depth_max - depth_min < 1e-8:
        normalized = np.zeros_like(depth_map, dtype=np.float32)
    else:
        normalized = (depth_map - depth_min) / (depth_max - depth_min)

    depth_uint8 = (normalized * 255).astype(np.uint8)

    colored = cv2.applyColorMap(depth_uint8, cv2.COLORMAP_INFERNO)
    colored = cv2.cvtColor(colored, cv2.COLOR_BGR2RGB)

    Image.fromarray(colored).save(output_path)


# ------------------------------------------------------------
# 12. RECONSTRUCT IMAGE
# ------------------------------------------------------------

def reconstruct_image(background_path, instances, layer_dir, output_dir):
    background = Image.open(background_path).convert("RGBA")
    reconstructed = Image.new("RGBA", background.size, (0, 0, 0, 0))

    reconstructed = Image.alpha_composite(reconstructed, background)

    # Far objects first, near objects last.
    for item in sorted(
        instances,
        key=lambda x: x["depth_order"],
        reverse=True
    ):
        layer_path = layer_dir / item["layer_folder"] / "rgba.png"
        layer = Image.open(layer_path).convert("RGBA")
        reconstructed = Image.alpha_composite(reconstructed, layer)

    output_path = output_dir / "reconstructed_image.png"
    reconstructed.convert("RGB").save(output_path)

    return output_path


# ------------------------------------------------------------
# 13. SAVE METADATA
# ------------------------------------------------------------

def save_metadata(instances, image_width, image_height, output_dir):
    metadata = {
        "image_width": image_width,
        "image_height": image_height,
        "depth_type": "relative depth",
        "intrinsic_decomposition": "simple approximate albedo/shading split",
        "objects": []
    }

    for item in instances:
        metadata["objects"].append({
            "instance_id": item["instance_id"],
            "class_id": item["class_id"],
            "class_name": item["class_name"],
            "confidence": item["confidence"],
            "estimated_relative_depth": item["depth"],
            "depth_order": item["depth_order"],
            "layer_folder": item["layer_folder"]
        })

    metadata_path = output_dir / "instance_metadata.json"

    with open(metadata_path, "w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=4)

    return metadata_path


# ------------------------------------------------------------
# 14. PROCESS ONE IMAGE
# ------------------------------------------------------------

def process_image(
    image_path,
    segmentation_model,
    depth_processor,
    depth_model,
    device,
    image_size,
    confidence,
    iou,
    output_root
):
    image_start = time.perf_counter()
    image_path = Path(image_path)

    print("\n" + "=" * 60)
    print("PROCESSING:", image_path.name)
    print("=" * 60)

    image, image_np, width, height = load_image(image_path)

    print(f"Image resolution: {width} x {height}")

    output_dir = output_root / image_path.stem
    output_dir.mkdir(parents=True, exist_ok=True)

    # Stage 1: Object segmentation
    instances, segmentation_time = run_segmentation(
        segmentation_model,
        image_np,
        device,
        image_size,
        confidence,
        iou
    )

    # Stage 2: Depth estimation
    depth_map, depth_time = run_depth_estimation(
        image,
        depth_processor,
        depth_model,
        device,
        width,
        height
    )

    # Stage 3: Depth ordering
    instances = calculate_depth_order(instances, depth_map)

    # Stage 4: Resolve overlapping masks
    owner_map = create_owner_map(instances, depth_map)

    # Stage 5: Approximate intrinsic decomposition
    albedo, shading = estimate_albedo_shading(image_np)

    Image.fromarray(albedo).save(output_dir / "albedo_full.png")
    Image.fromarray(shading).save(output_dir / "shading_full.png")

    # Stage 6: Save object and background layers
    layer_dir = save_object_layers(
        image_np,
        instances,
        owner_map,
        albedo,
        shading,
        output_dir
    )

    background_path = save_background_layer(
        image_np,
        owner_map,
        albedo,
        shading,
        output_dir
    )

    # Stage 7: Reconstruct image
    reconstruction_path = reconstruct_image(
        background_path,
        instances,
        layer_dir,
        output_dir
    )

    # Stage 8: Save depth and metadata
    depth_path = output_dir / "depth_map.png"
    save_depth_visualization(depth_map, depth_path)

    metadata_path = save_metadata(
        instances,
        width,
        height,
        output_dir
    )

    total_time = time.perf_counter() - image_start

    print("\nOBJECT DEPTH ORDER")
    for item in instances:
        print(
            f"{item['depth_order']}. {item['class_name']} "
            f"(confidence={item['confidence']:.2f}, "
            f"relative depth={item['depth']:.4f})"
        )

    print("\nOUTPUT FILES")
    print("Object layers:", layer_dir)
    print("Background:", background_path)
    print("Depth map:", depth_path)
    print("Reconstructed image:", reconstruction_path)
    print("Metadata:", metadata_path)
    print(f"\nTotal processing time: {total_time:.2f} seconds")

    return total_time


# ------------------------------------------------------------
# 15. MAIN
# ------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Create layered representations from RGB images."
    )

    parser.add_argument(
        "images",
        nargs="+",
        help="Input image paths"
    )

    parser.add_argument(
        "--output",
        type=str,
        default="outputs/layered_results",
        help="Output directory"
    )

    parser.add_argument(
        "--device",
        choices=["auto", "cuda", "cpu"],
        default="auto"
    )

    parser.add_argument(
        "--imgsz",
        type=int,
        default=DEFAULT_IMAGE_SIZE
    )

    parser.add_argument(
        "--conf",
        type=float,
        default=DEFAULT_CONFIDENCE
    )

    parser.add_argument(
        "--iou",
        type=float,
        default=DEFAULT_IOU
    )

    args = parser.parse_args()

    if args.imgsz <= 0:
        parser.error("--imgsz must be greater than zero.")

    if not 0.0 <= args.conf <= 1.0:
        parser.error("--conf must be between 0 and 1.")

    if not 0.0 <= args.iou <= 1.0:
        parser.error("--iou must be between 0 and 1.")

    valid_images = []

    for image_path in args.images:
        path = Path(image_path)

        if path.is_file():
            valid_images.append(path)
        else:
            print("WARNING: File not found:", path)

    if not valid_images:
        raise FileNotFoundError("No valid input images were provided.")

    device = get_device(args.device)
    print_device_info(device)

    output_root = Path(args.output)
    output_root.mkdir(parents=True, exist_ok=True)

    segmentation_model, depth_processor, depth_model = load_models(device)

    successful = 0
    failed = 0
    processing_times = []

    for index, image_path in enumerate(valid_images, start=1):
        print(f"\nIMAGE {index}/{len(valid_images)}")

        try:
            elapsed = process_image(
                image_path,
                segmentation_model,
                depth_processor,
                depth_model,
                device,
                args.imgsz,
                args.conf,
                args.iou,
                output_root
            )

            processing_times.append(elapsed)
            successful += 1

        except Exception as error:
            failed += 1
            print(f"ERROR processing {image_path.name}: {error}")

    print("\n" + "=" * 60)
    print("PROCESSING FINISHED")
    print("=" * 60)
    print("Successful images:", successful)
    print("Failed images:", failed)

    if processing_times:
        print(
            "Average processing time:",
            f"{sum(processing_times) / len(processing_times):.2f} seconds"
        )

    print("Output directory:", output_root)

    del segmentation_model
    del depth_processor
    del depth_model

    gc.collect()

    if device == "cuda":
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
