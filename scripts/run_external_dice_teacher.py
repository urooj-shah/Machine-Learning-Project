"""Score independent teacher masks and adapt the 448 decoder on the locked folds."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from scripts.cache_extension_features import ROOT, read_config
from scripts.run_adaptation_followup import source_validation
from scripts.run_dice_extensions import (
    A, E, OUT, adaptation_scores, base_models, finished, save_scores, score_probs, target_cache,
)


RPG_SUPPORT = "cju0qkwl35piu0993l0dewei2"
TEACHERS = {"rpg_sam": "rpg_sam_adapt", "biomedparse_rgb": "tell2adapt_rgb_port"}


def rpg_predictor(config, *, include_model=False):
    from rpgsam import RPGSAMSegmentor
    from rpgsam.utils.seed import set_seed

    root = ROOT / "data/rpg_sam"
    split = json.loads(A.SPLIT_PATH.read_text())
    if RPG_SUPPORT not in split["train"]:
        raise ValueError("RPG-SAM support must come from the fixed Kvasir training split")
    source_image, = E.dataset_files(config, "kvasir", [RPG_SUPPORT], "images")
    source_mask, = E.dataset_files(config, "kvasir", [RPG_SUPPORT], "masks")
    set_seed(40)
    model = RPGSAMSegmentor.from_config(root / "upstream/configs/default.yaml", device="cuda:0",
                                       overrides={"paths": {
                                           "dinov2_checkpoint": str(root / "weights/dinov2_vitl14_pretrain.pth"),
                                           "sam2_checkpoint": str(root / "weights/sam2_hiera_large.pt"),
                                           "sam2_config": "configs/sam2/sam2_hiera_l.yaml",
                                       }})
    def predict(image):
        return model.predict(source_image, source_mask, image)

    return (predict, model) if include_model else predict


def generate_rpg(config, out, sites, maximum):
    predictor = rpg_predictor(config)
    for site in sites:
        dataset, names, _, _, _ = target_cache(site, 42)
        images = E.dataset_files(config, dataset, names, "images")
        directory = out / "teacher_masks" / "rpg_sam" / site
        directory.mkdir(parents=True, exist_ok=True)
        for index, (name, image) in enumerate(zip(names[:maximum], images[:maximum]), 1):
            path = directory / f"{name}.png"
            if not path.is_file():
                mask = predictor(image)
                if mask.ndim != 2 or not np.isin(mask, (0, 255)).all():
                    raise ValueError(f"RPG-SAM returned an invalid binary mask for {name}")
                temporary = path.with_suffix(".tmp")
                Image.fromarray(mask).save(temporary, format="PNG")
                temporary.replace(path)
            if index % 25 == 0 or index in (1, len(names)):
                print(f"RPG-SAM {site}: {index}/{len(names)} masks", flush=True)


def score_teacher(config, out, teacher, sites, seed, device):
    adapted_method = TEACHERS[teacher]
    anchor, _ = base_models(seed, device)
    source = source_validation(config)
    for site in sites:
        if finished(out, 42, site, teacher) and finished(out, seed, site, adapted_method):
            continue
        dataset, names, tokens, sizes, folds = target_cache(site, seed)
        directory = out / "teacher_masks" / teacher / site
        teacher_paths = [directory / f"{name}.png" for name in names]
        if any(not path.is_file() for path in teacher_paths):
            raise FileNotFoundError(f"Incomplete {teacher} mask set for {site}")
        probs = []
        for path in teacher_paths:
            with Image.open(path) as image:
                probs.append((np.asarray(image.convert("L")) >= 128).astype(np.float32))
        masks = E.dataset_files(config, dataset, names, "masks")
        if not finished(out, 42, site, teacher):
            save_scores(score_probs(probs, masks, sizes), out, teacher, 42, site, names, folds)
        labels = np.stack([A.upsample_probs(mask, A.MASK_448, A.MASK_448) >= 0.5 for mask in probs])
        scores = adaptation_scores(anchor, tokens, labels, np.ones_like(labels), folds, masks, sizes,
                                   source, seed, device)
        save_scores(scores, out, adapted_method, seed, site, names, folds)
        print(f"Completed {teacher} comparison on {site}, seed {seed}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher", choices=TEACHERS, required=True)
    parser.add_argument("--sites", nargs="+", default=["C4", "C5", "ETIS"], choices=(*E.SITES, "ETIS"))
    parser.add_argument("--seed", type=int, default=42, choices=A.SEEDS)
    parser.add_argument("--out-dir", type=Path, default=OUT)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    config = read_config()
    if args.teacher == "rpg_sam" and not args.score_only:
        generate_rpg(config, args.out_dir, args.sites, 1 if args.smoke else None)
    if not args.smoke:
        score_teacher(config, args.out_dir, args.teacher, args.sites, args.seed, torch.device("cuda"))


if __name__ == "__main__":
    main()
