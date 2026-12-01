"""Validate the public ETIS-Larib archive and cache frozen DINOv2 features."""

import argparse
import csv
import hashlib
from pathlib import Path
import re
import shutil
import zipfile

import numpy as np
import pandas as pd
from PIL import Image
from scipy.fft import dctn
from sklearn.model_selection import GroupKFold
import torch
import yaml

if __package__:
    from . import extract_features as extraction
    from . import run_resolution_aware as experiment
else:
    import extract_features as extraction
    import run_resolution_aware as experiment


ROOT = experiment.ROOT
ETIS = {
    "images": "etis_larib/images",
    "masks": "etis_larib/masks",
    "mask_pattern": "{stem}.png",
}
ARCHIVE_SOURCE = "https://www.kaggle.com/datasets/nguyenvoquocduong/etis-laribpolypdb"


def unpack(archive, root):
    with zipfile.ZipFile(archive) as dataset:
        names = dataset.namelist()
        if len(names) != 392 or len(set(names)) != 392 or any(
            not re.fullmatch(r"(images|masks)/[0-9]+\.png", name) for name in names
        ):
            raise ValueError("Expected exactly 196 ETIS PNG image/mask pairs")
        for name in names:
            path = root / "etis_larib" / name
            path.parent.mkdir(parents=True, exist_ok=True)
            if not path.exists():
                with dataset.open(name) as source, path.open("xb") as target:
                    shutil.copyfileobj(source, target)
            elif path.read_bytes() != dataset.read(name):
                raise ValueError(f"Existing file differs from the archive: {path}")


def signatures(path, perceptual=False):
    with Image.open(path) as original:
        image = original.convert("RGB")
        digest = hashlib.sha256(str(image.size).encode() + image.tobytes()).hexdigest()
        bits = 0
        if perceptual:
            gray = np.asarray(image.convert("L").resize((32, 32), Image.Resampling.LANCZOS))
            frequencies = dctn(gray, norm="ortho")[:8, :8].ravel()[1:]
            for value in frequencies > np.median(frequencies):
                bits = (bits << 1) | int(value)
        return digest, bits


def split_etis(pairs, config, out):
    names = [name for _, _, name in pairs]
    if len(pairs) != 196:
        raise ValueError(f"Expected 196 paired ETIS images, found {len(pairs)}")
    hashes, fingerprints = zip(*(signatures(path, perceptual=True) for path, _, _ in pairs))
    exact_reference = set()
    for dataset in ("kvasir", *(f"polypgen_{site}" for site in experiment.SITES)):
        (filenames,) = experiment.feature_data(448, dataset, "filenames")
        reference_images = experiment.dataset_files(config, dataset, filenames, "images")
        exact_reference.update(signatures(path)[0] for path in reference_images)
    if any(digest in exact_reference for digest in hashes):
        raise ValueError("ETIS shares decoded images with Kvasir or PolypGen")
    group = np.arange(len(pairs))
    for i, left in enumerate(fingerprints):
        for j in range(i):
            if hashes[i] == hashes[j] or (left ^ fingerprints[j]).bit_count() <= 4:
                group[group == group[i]] = group[j]
    fold = np.empty(len(pairs), dtype=int)
    for f, (_, heldout) in enumerate(GroupKFold(n_splits=3).split(names, groups=group)):
        fold[heldout] = f
    for image_path, mask_path, name in pairs:
        with Image.open(image_path) as image, Image.open(mask_path) as mask:
            if image.size != mask.size or not (np.asarray(mask.convert("L")) >= 128).any():
                raise ValueError(f"Invalid or empty ETIS mask for image {name}")
    pd.DataFrame({"site": "ETIS", "filename": names, "group": group,
                  "fold": fold, "decoded_sha256": hashes}).to_csv(out / "etis_folds.csv", index=False)
    experiment.write_json(out / "etis_provenance.json", {
        "source": ARCHIVE_SOURCE, "images": len(pairs), "groups": len(set(group)),
        "fold_sizes": np.bincount(fold).tolist(),
        "decoded_pixel_matches_to_kvasir_or_polypgen": 0,
        "grouping": "Exact decoded RGB or 63-bit DCT perceptual hash distance <= 4",
        "patient_or_video_ids": "Unavailable in the archive",
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("CUDA is required to match the prior feature extraction precision")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    config = yaml.safe_load((ROOT / "configs/datasets.yaml").read_text())
    data_root = ROOT / config["data_root"]
    unpack(args.archive, data_root)
    pairs = extraction.get_image_mask_pairs(ETIS, data_root)
    split_etis(pairs, config, args.out_dir)
    print("Validated ETIS pairs, cross-dataset exact overlap, and fold groups.", flush=True)

    device = torch.device("cuda")
    hub = Path(torch.hub.get_dir())
    backbone = "dinov2_vits14"
    model = torch.hub.load(str(hub / "facebookresearch_dinov2_main"), backbone,
                           source="local", pretrained=False)
    weights = torch.load(hub / "checkpoints/dinov2_vits14_pretrain.pth",
                         map_location="cpu", weights_only=True)
    model.load_state_dict(weights)
    model = model.eval().to(device).half()
    for size in (224, 448):
        path = experiment.feature_path(size, "etis")
        if path.is_file():
            print(f"Reusing {path}", flush=True)
            continue
        with (args.out_dir / f"etis_{size}_cost.csv").open("w") as costs:
            writer = csv.writer(costs)
            writer.writerow(["dataset", "image", "time_s", "peak_gpu_mb"])
            extraction.extract_dataset(model, device, extraction.build_transform(size),
                                       pairs, size, 14, path, writer, "ETIS")
        print(f"Saved {path}", flush=True)


if __name__ == "__main__":
    main()
