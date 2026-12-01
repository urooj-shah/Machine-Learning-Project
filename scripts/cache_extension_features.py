"""Cache image-only DINOv2 views for the high-resolution and consistency experiments."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance, ImageOps
import torch
import yaml

from scripts import extract_features, run_resolution_aware as experiment
from scripts.prepare_etis import ETIS


ROOT = experiment.ROOT
PILOTS = ("polypgen_C4", "polypgen_C5", "etis")
DATASETS = ("kvasir", *(f"polypgen_{site}" for site in experiment.SITES), "etis")
VIEWS = {"672": 672, "672_flip": 672, "448_appearance": 448}


def load_backbone(device):
    hub = Path(torch.hub.get_dir())
    name = "dinov2_vits14"
    model = torch.hub.load(str(hub / "facebookresearch_dinov2_main"), name,
                           source="local", pretrained=False)
    model.load_state_dict(torch.load(hub / "checkpoints" / f"{name}_pretrain.pth",
                                     map_location="cpu", weights_only=True))
    return model.eval().to(device)


def read_config():
    config = yaml.safe_load((ROOT / "configs/datasets.yaml").read_text())
    config["datasets"]["etis"] = ETIS
    return config


def view_image(path, view, index):
    with Image.open(path) as source:
        image = source.convert("RGB")
    if view == "672_flip":
        return ImageOps.mirror(image)
    if view == "448_appearance":
        brightness, contrast = (0.80, 1.20) if index % 2 else (1.20, 0.80)
        image = ImageEnhance.Brightness(image).enhance(brightness)
        image = ImageEnhance.Contrast(image).enhance(contrast)
    return image


def cache_path(dataset, view):
    return ROOT / "features" / f"dinov2_vits14_extension_{view}" / f"{dataset}.npz"


@torch.inference_mode()
def cache_dataset(dataset, view, model, config, device, batch_size):
    path = cache_path(dataset, view)
    if path.exists():
        print(f"Reusing {path.relative_to(ROOT)}", flush=True)
        return
    names, sizes = experiment.feature_data(448, dataset, "filenames", "orig_sizes")
    images = experiment.dataset_files(config, dataset, names, "images")
    transform = extract_features.build_transform(VIEWS[view])
    grid = VIEWS[view] // 14
    tokens = np.empty((len(images), grid * grid, 384), dtype=np.float16)
    for start in range(0, len(images), batch_size):
        batch = torch.stack([
            transform(view_image(path, view, index))
            for index, path in enumerate(images[start:start + batch_size], start)
        ]).to(device=device, dtype=torch.float16)
        outputs = model.forward_features(batch)["x_norm_patchtokens"]
        tokens[start:start + len(batch)] = outputs.cpu().numpy()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp.npz")
    np.savez(temporary, filenames=names, orig_sizes=sizes, patch_tokens=tokens)
    temporary.replace(path)
    print(f"Saved {view} {dataset}: {len(names)} images", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, required=True)
    parser.add_argument("--views", nargs="+", choices=list(VIEWS), required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    if not torch.cuda.is_available() or args.batch_size < 1:
        parser.error("CUDA and a positive batch size are required")
    device = torch.device("cuda")
    model = load_backbone(device).half()
    config = read_config()
    for view in args.views:
        for dataset in args.datasets:
            cache_dataset(dataset, view, model, config, device, args.batch_size)


if __name__ == "__main__":
    main()
