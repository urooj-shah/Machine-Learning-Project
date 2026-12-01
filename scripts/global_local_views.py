"""Full-frame crop tiling and aggregation for the global-local study."""

import time

import numpy as np
from PIL import Image
import torch

from scripts.cache_extension_features import load_backbone
from scripts.extract_features import build_transform
from scripts.run_dice_extensions import A, LO_GRID, base_models, predict


SIZE = A.MASK_448
GEOMETRIES = {"grid2": (2, .60), "grid3": (3, .50)}
AGGREGATORS = ("mean", "max", "center", "consensus")


def crop_boxes(grid, fraction, size=SIZE):
    starts = np.linspace(0, 1-fraction, grid)
    spans = [(round(start * size), round((start + fraction) * size)) for start in starts]
    return [(x0, y0, x1, y1) for y0, y1 in spans for x0, x1 in spans]


def original_box(box, image_size):
    width, height = image_size
    return tuple(round(value * side / SIZE) for value, side in zip(box, (width, height, width, height)))


def center_window(width, height):
    x = .10 + .90 * np.sin(np.pi * (np.arange(width) + .5) / width)
    y = .10 + .90 * np.sin(np.pi * (np.arange(height) + .5) / height)
    return np.outer(y, x).astype(np.float32)


def stitch(boxes, maps, size=SIZE):
    if len(boxes) != len(maps):
        raise ValueError("Every window must have one probability map")
    total, maximum, central, sum_weight = (np.zeros((size, size), np.float32) for _ in range(4))
    coverage = np.zeros((size, size), np.uint8)
    votes = np.zeros_like(coverage)
    for (x0, y0, x1, y1), probability in zip(boxes, maps):
        area = np.s_[y0:y1, x0:x1]
        scaled = A.upsample_probs(probability, x1-x0, y1-y0)
        weight = center_window(x1-x0, y1-y0)
        total[area] += scaled
        np.maximum(maximum[area], scaled, out=maximum[area])
        central[area] += scaled * weight
        sum_weight[area] += weight
        coverage[area] += 1
        votes[area] += scaled >= .5
    if coverage.min() == 0:
        raise ValueError("Crop grid left pixels unobserved")
    center = central / sum_weight
    stable = votes >= np.maximum(2, (coverage.astype(np.int16)+1)//2)
    consensus = np.where((coverage == 1) | stable, center, np.minimum(center, .499))
    return np.stack((total/coverage, maximum, center, consensus)), votes, coverage


@torch.inference_mode()
def encode_crops(images, geometries, tokens, device, batch_size=16):
    """Cache image-only features. The token store is indexed in manifest/crop order."""
    model = load_backbone(device).half()
    transform = build_transform(448)
    boxes = [(name, i, box) for name in geometries for i, box in enumerate(crop_boxes(*GEOMETRIES[name]))]
    tensors, positions = [], []
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()

    def flush():
        batch = torch.stack(tensors).to(device=device, dtype=torch.float16)
        features = model.forward_features(batch)["x_norm_patchtokens"].cpu().numpy()
        for (name, index, crop), values in zip(positions, features):
            tokens[name][index, crop] = values
        tensors.clear()
        positions.clear()

    for index, path in enumerate(images):
        with Image.open(path) as handle:
            rgb = handle.convert("RGB")
        for name, crop, box in boxes:
            tensors.append(transform(rgb.crop(original_box(box, rgb.size))))
            positions.append((name, index, crop))
            if len(positions) == batch_size:
                flush()
    if tensors:
        flush()
    torch.cuda.synchronize(device)
    return time.perf_counter() - started, torch.cuda.max_memory_allocated(device)


def predict_crops(anchor, features, device):
    flat = features.reshape(-1, LO_GRID*LO_GRID, 384)
    result = np.empty((len(flat), SIZE, SIZE), np.float16)
    for start in range(0, len(flat), 64):
        result[start:start+64] = predict(anchor, flat[start:start+64], LO_GRID, device)
    return result.reshape(*features.shape[:2], SIZE, SIZE)


def aggregate_crops(crops, geometry):
    boxes = crop_boxes(*GEOMETRIES[geometry])
    predictions, votes, coverage = zip(*(stitch(boxes, image) for image in crops))
    return np.stack(predictions).transpose(1, 0, 2, 3), np.stack(votes), coverage[0]
