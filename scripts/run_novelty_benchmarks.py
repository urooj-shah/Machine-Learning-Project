"""Run matched crop controls and published-method comparisons on archived folds."""

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
import torch

from scripts.global_local_training import write_stage_scores
from scripts.recall_training import Arm, cached_source, fit, source_dice
from scripts.run_external_dice_teacher import RPG_SUPPORT, rpg_predictor
from scripts.run_global_local import (
    A, AGGREGATORS, E, LO_GRID, archive_views, base_models, evaluate, get_site,
    predict, read_config, teacher_path, write_csv,
)
from scripts.run_recall_study import SEEDS, SITES
from scripts.run_rpanet_port import adapt as adapt_rpanet


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/22_novelty_benchmarks"
MODES = ("crop-controls", "rpanet-port", "rpg-sam")


def crop_controls(site, seed, anchor, device):
    with np.load(teacher_path(site, seed, "original", "grid3")) as archive:
        local = archive["predictions"][AGGREGATORS.index("max")] >= .5
    full = archive_views(site, seed, anchor, device)[0] >= .5
    return {"whole_frame_only": full, "local_crops_only": local, "whole_frame_crop_union": full | local}


def rpg_masks(site, predictor, directory):
    directory.mkdir(parents=True, exist_ok=True)
    masks = []
    for index, (name, image) in enumerate(zip(site.rows.filename, site.images), 1):
        path = directory / f"{name}.png"
        if not path.exists():
            mask = predictor(image)
            if mask.ndim != 2 or not np.isin(mask, (0, 255)).all():
                raise ValueError(f"Unexpected RPG-SAM output for {name}")
            temporary = path.with_suffix(".tmp")
            Image.fromarray(mask).save(temporary, format="PNG")
            temporary.replace(path)
        with Image.open(path) as saved:
            masks.append((np.asarray(saved.convert("L")) >= 128).astype(np.float32))
        if index % 50 == 0 or index == len(site.rows):
            print(f"{site.name}: RPG-SAM {index}/{len(site.rows)} masks", flush=True)
    return masks


def run(mode, config, site, seed, device, folder, predictor=None):
    anchor, _ = base_models(seed, device)
    masks = {}
    teacher_rows = []
    if mode == "crop-controls":
        masks = crop_controls(site, seed, anchor, device)
        teacher_rows = [evaluate(site, seed, name, labels) for name, labels in masks.items()]
    elif mode == "rpg-sam":
        direct = rpg_masks(site, predictor, folder.parents[2] / "rpg_masks" / site.name)
        teacher_rows = [evaluate(site, seed, "rpg_sam_direct", direct)]
        masks = {"rpg_sam_448_student": np.stack([
            A.upsample_probs(mask, A.MASK_448, A.MASK_448) >= .5 for mask in direct
        ])}

    source = cached_source()
    baseline = source_dice(predict(anchor, source[0], LO_GRID, device), source[1], source[2])
    folds = site.rows.fold.to_numpy()
    predictions = {name: np.empty((len(folds), A.MASK_448, A.MASK_448), np.float32)
                   for name in masks or ("rpanet_port",)}
    costs = []
    for fold in E.FOLD_IDS:
        train = np.flatnonzero(folds != fold)
        holdout = np.flatnonzero(folds == fold)
        if not len(holdout) or set(site.rows.group.iloc[train]) & set(site.rows.group.iloc[holdout]):
            raise ValueError(f"Invalid grouped fold {fold} at {site.name}")
        fit_tokens = site.tokens[train].astype(np.float32)
        held_tokens = site.tokens[holdout].astype(np.float32)
        for name in predictions:
            torch.cuda.synchronize(device)
            start = time.perf_counter()
            if mode == "rpanet-port":
                model = adapt_rpanet(anchor, fit_tokens, seed, device)
            else:
                labels = masks[name][train]
                model = fit(anchor, fit_tokens, Arm(name, labels, np.ones_like(labels)), seed, device)
            torch.cuda.synchronize(device)
            seconds = time.perf_counter() - start
            predictions[name][holdout] = predict(model, held_tokens, LO_GRID, device)
            kvasir = source_dice(predict(model, source[0], LO_GRID, device), source[1], source[2])
            costs.append({"site": site.name, "seed": seed, "fold": fold, "variant": name,
                          "train_seconds": seconds, "fit_images": len(train), "test_images": len(holdout),
                          "kvasir_dice": kvasir, "kvasir_source_dice": baseline})
        print(f"{mode} {site.name} seed {seed} held-out fold {fold}", flush=True)
    rows = []
    cost = pd.DataFrame(costs)
    for name, maps in predictions.items():
        scores = evaluate(site, seed, name, maps)
        rows.append(scores.merge(cost[["variant", "fold", "kvasir_dice", "kvasir_source_dice"]],
                                 on=["variant", "fold"], validate="many_to_one"))
    folder.mkdir(parents=True, exist_ok=True)
    write_stage_scores(folder, pd.concat(rows, ignore_index=True))
    write_csv(cost, folder / "cost.csv")
    if teacher_rows:
        write_csv(pd.concat(teacher_rows, ignore_index=True), folder / "teacher_per_image.csv")
    E.write_json(folder / "complete.json", {"site": site.name, "seed": seed, "mode": mode,
                                          "updates_per_fit": A.FT_STEPS, "fits": len(cost),
                                          "rpg_support_in_kvasir_train": RPG_SUPPORT if mode == "rpg-sam" else None})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=MODES)
    parser.add_argument("--sites", nargs="+", choices=SITES, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", choices=SEEDS, default=[42])
    parser.add_argument("--out-dir", type=Path, default=OUT)
    args = parser.parse_args()
    torch.set_num_threads(2)
    config = read_config()
    device = torch.device("cuda")
    predictor = None
    for site in args.sites:
        for seed in args.seeds:
            folder = args.out_dir / args.mode / site / f"seed{seed}"
            if (folder / "complete.json").exists():
                continue
            if args.mode == "rpg-sam" and predictor is None:
                predictor = rpg_predictor(config)
            run(args.mode, config, get_site(config, site, seed), seed, device, folder, predictor)


if __name__ == "__main__":
    main()
