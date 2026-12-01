"""List or check the prepared inputs for the README workflows."""

import argparse
import csv
import json
import os
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RAW = Path("data/raw")
POLYPGEN = RAW / "PolypGen2021_MultiCenterData_v3"
FEATURES = Path("features/dinov2_vits14_448")
SWEEP = Path("outputs/13_resolution_aware/full_sweep")
VALIDATION = Path("outputs/23_final_crop")
SPLIT = Path("data/splits/kvasir_train_val.json")
SEEDS = (42, 43, 44, 45, 46)
CENTERS = ("C1", "C2", "C3", "C4", "C5", "C6")
CVC = ("CVC-ClinicDB", "CVC-ColonDB")
SITES = (*CENTERS, "ETIS", *CVC)


def source_inputs(seeds):
    yield FEATURES / "kvasir.npz"
    for name in json.loads((ROOT / SPLIT).read_text())["val"]:
        yield RAW / "kvasir-seg/Kvasir-SEG/Kvasir-SEG/masks" / f"{name}.jpg"
    for seed in seeds:
        settings = json.loads((ROOT / SWEEP / f"seed{seed}/settings.json").read_text())
        directory = Path("checkpoints/resolution_aware") / settings["checkpoint_signature"]
        for number in (seed, seed + 100):
            yield directory / f"decoder_448_seed{number}.pt"


def still_images(sites):
    for site in sites:
        if site in CVC:
            directory = Path("data/final_confirmation") / site
            yield directory / "images"
            yield directory / "masks"
            yield directory / "features_448.npy"
        elif site == "ETIS":
            yield RAW / "etis_larib/images"
            yield RAW / "etis_larib/masks"
            yield FEATURES / "etis.npz"
        else:
            directory = POLYPGEN / f"data_{site}"
            yield directory / f"images_{site}"
            yield directory / f"masks_{site}"
            yield FEATURES / f"polypgen_{site}.npz"


def sequence_images():
    with (ROOT / VALIDATION / "folds.csv").open(newline="") as manifest:
        for row in csv.DictReader(manifest):
            yield Path(row["image"])
            if row["mask"]:
                yield Path(row["mask"])


def inputs(workflow):
    if workflow in ("etis", "still"):
        sites, seeds = (("ETIS",), (42,)) if workflow == "etis" else (SITES, SEEDS)
        yield from source_inputs(seeds)
        yield from still_images(sites)
        for site in sites:
            for seed in seeds:
                yield Path(f"data/recall/frozen_probs_{site}_seed{seed}.npy")
                yield Path(f"data/global_local/{site}/original_grid3_seed{seed}.npz")
        if workflow == "still":
            yield Path("outputs/19_recall/archived_per_image.csv")
            for site in sites:
                for seed in seeds:
                    yield Path(f"outputs/19_recall/repeat/{site}/seed{seed}/per_image.csv")
                    archive = Path(f"outputs/20_global_local/repeat/{site}/seed{seed}")
                    yield archive / "per_image.csv"
                    yield archive / "complete.json"
    elif workflow == "sequence":
        yield from source_inputs(SEEDS)
        yield from sequence_images()
        cache = Path("data/final_crop_validation")
        for fold in (0, 1, 2):
            yield cache / f"fold{fold}.json"
            for view in ("448", "672", "672_flip", "grid3"):
                yield cache / f"fold{fold}_{view}.npy"
        for seed in SEEDS:
            extension = Path("outputs/17_dice_extensions/checkpoints")
            yield extension / f"decoder_672_seed{seed}.pt"
            yield extension / f"repair_threshold_seed{seed}.json"
    else:
        yield from still_images(SITES)
        yield from sequence_images()
        directory = Path("data/published_baselines")
        for module in ("pvt.py", "pvtv2.py"):
            yield directory / "EndoKED/EndoKED_SEG_Baselines/Polyp-PVT/lib" / module
        for module in ("MambaSeg.py", "__init__.py"):
            yield directory / "LiteMamba-Seg/models" / module
        yield directory / "endoked.pth"
        yield directory / "litemamba.pth"
        yield directory / "torchvision-cache/hub/checkpoints/resnet34-b627a593.pth"
        yield directory / "cuda_site"
        yield directory / "libc_runtime/lib/x86_64-linux-gnu"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workflow", choices=("etis", "still", "sequence", "published"))
    parser.add_argument("--check", action="store_true", help="check local inputs instead of listing transfer paths")
    args = parser.parse_args()
    try:
        paths = sorted(set(inputs(args.workflow)))
    except FileNotFoundError as error:
        parser.error(f"Missing tracked split or settings file: {error.filename}")
    if args.check:
        missing = [path for path in paths if not (ROOT / path).exists() or not os.access(ROOT / path, os.R_OK)]
        if missing:
            preview = "\n".join(str(path) for path in missing[:12])
            parser.error(f"{len(missing)} missing or unreadable input paths:\n{preview}")
        print(f"Checked {len(paths)} prepared input paths for {args.workflow}.")
    else:
        print("\n".join(str(path) for path in paths))


if __name__ == "__main__":
    main()
