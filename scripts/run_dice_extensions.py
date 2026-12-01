"""Run resolution, mask repair, and appearance consistency on the locked target folds."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from scripts import run_resolution_aware as E
from scripts.cache_extension_features import ROOT, cache_path, read_config
from scripts.run_adaptation_followup import load_decoder, source_validation
from scripts.run_confidence_agreement import CORE, FOLLOWUP, positions_for_cache, write_csv


A = E.ablation
OUT = ROOT / "outputs/17_dice_extensions"
HI_GRID = 48
LO_GRID = E.GRID[448]
METHODS = {
    "highres_source": "672 source-only",
    "resolution_average": "448 + 672 probability average",
    "average_adapt": "448 adapted on averaged masks",
    "stable_repair": "448 adapted on repaired masks",
    "appearance_consistency": "448 appearance consistency",
    "rpanet_port": "RPANet losses on 448 DINOv2 (port)",
    "lora_source": "448 LoRA source-only",
    "lora_agreement": "448 LoRA + agreement",
    "rpg_sam": "RPG-SAM, one Kvasir support image",
    "rpg_sam_adapt": "448 adapted on RPG-SAM masks",
    "biomedparse_rgb": "BiomedParse v1 RGB teacher",
    "tell2adapt_rgb_port": "448 adapted on BiomedParse RGB masks",
}


def load_view(dataset, view):
    with np.load(cache_path(dataset, view)) as data:
        return tuple(data[key] for key in ("filenames", "patch_tokens", "orig_sizes"))


def base_models(seed, device):
    settings = json.loads((CORE / f"seed{seed}" / "settings.json").read_text())
    signature = settings["checkpoint_signature"]
    path = ROOT / "checkpoints/resolution_aware" / signature
    if not path.is_dir():
        path = ROOT / settings["checkpoint_dir"] / signature
    return tuple(load_decoder(path, 448, number, device) for number in (seed, seed + 100))


def fold_manifest(site, seed):
    path = FOLLOWUP / "etis_folds.csv" if site == "ETIS" else CORE / f"seed{seed}" / "folds.csv"
    frame = pd.read_csv(path, dtype={"filename": str, "group": str})
    return frame[frame.site == site]


def target_cache(site, seed):
    dataset = "etis" if site == "ETIS" else f"polypgen_{site}"
    names, tokens, sizes = E.feature_data(448, dataset, "filenames", "patch_tokens", "orig_sizes")
    folds = positions_for_cache(names, fold_manifest(site, seed))
    return dataset, names, tokens, sizes, folds


def aligned_view(dataset, view, names, sizes):
    view_names, view_tokens, view_sizes = load_view(dataset, view)
    if not np.array_equal(view_names, names) or not np.array_equal(view_sizes, sizes):
        raise ValueError(f"Misaligned {view} feature cache for {dataset}")
    return view_tokens


def predict(model, tokens, grid, device):
    return A.sigmoid(A.get_logits(model, tokens.astype(np.float32, copy=False), grid, device=device))


def resize(probs, size=A.MASK_448):
    return np.stack([A.upsample_probs(prob, size, size) for prob in probs])


def save_checkpoint(model, path, **metadata):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    torch.save({"model": {name: value.detach().cpu() for name, value in model.state_dict().items()},
                **metadata}, temporary)
    temporary.replace(path)


def highres_model(config, out, seed, device):
    path = out / "checkpoints" / f"decoder_672_seed{seed}.pt"
    if path.is_file():
        model = A.PatchDecoder().to(device).eval()
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)["model"])
        return model
    names, tokens, _ = load_view("kvasir", "672")
    split = json.loads(A.SPLIT_PATH.read_text())
    source = []
    for group in ("train", "val"):
        indices = pd.Index(names).get_indexer(split[group])
        if (indices < 0).any():
            raise ValueError(f"Kvasir {group} IDs missing from the 672 cache")
        masks = E.dataset_files(config, "kvasir", split[group], "masks")
        source.extend((tokens[indices].astype(np.float32), A.load_masks(masks, HI_GRID * 8)))
    print(f"Training 672 source decoder for seed {seed}", flush=True)
    model, best = A.train_decoder(*source, HI_GRID, n_epochs=80, bs=16, seed=seed, device=device)
    save_checkpoint(model, path, seed=seed, epochs=80, val_native_dice=best)
    print(f"Saved 672 seed {seed}, Kvasir native Dice {best:.4f}", flush=True)
    return model


def calibration(anchor, high, config, out, seed, device):
    path = out / "checkpoints" / f"repair_threshold_seed{seed}.json"
    if path.is_file():
        return json.loads(path.read_text())["threshold"]
    source_tokens, masks, _ = source_validation(config)
    names, high_tokens, sizes = load_view("kvasir", "672")
    flips = aligned_view("kvasir", "672_flip", names, sizes)
    split = json.loads(A.SPLIT_PATH.read_text())
    indices = pd.Index(names).get_indexer(split["val"])
    anchor_fg = predict(anchor, source_tokens, LO_GRID, device) >= 0.5
    stable = np.minimum(resize(predict(high, high_tokens[indices], HI_GRID, device)),
                        resize(predict(high, flips[indices], HI_GRID, device)[:, :, ::-1]))
    gt = A.load_masks(masks, A.MASK_448).astype(bool)
    candidates = {}
    for threshold in (0.5, 0.6, 0.7, 0.8, 0.9, 0.95):
        updated = anchor_fg | (stable >= threshold)
        inter = np.count_nonzero(updated & gt, axis=(1, 2))
        total = np.count_nonzero(updated, axis=(1, 2)) + np.count_nonzero(gt, axis=(1, 2))
        candidates[threshold] = float(((2 * inter + 1) / (total + 1)).mean())
    threshold = max(candidates, key=lambda candidate: (candidates[candidate], candidate))
    E.write_json(path, {"threshold": threshold, "kvasir_validation_dice": candidates})
    print(f"Kvasir-selected repair threshold for seed {seed}: {threshold}", flush=True)
    return threshold


def score_probs(probs, masks, sizes):
    scores = pd.DataFrame(A.eval_at_orig(probs, masks, sizes, probs[0].shape[-1]))
    scores["gt_area_fraction"] = (scores.tp + scores.fn) / np.prod(sizes, axis=1, dtype=np.int64)
    return scores


def save_scores(scores, out, variant, seed, site, names, folds, **extra):
    path = out / variant / f"seed{seed}" / f"{site}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    write_csv(scores.assign(variant=variant, seed=seed, site=site,
                            filename=names, fold=folds, **extra), path)


def finished(out, seed, site, variant):
    return (out / variant / f"seed{seed}" / f"{site}.csv").is_file()


def adaptation_scores(anchor, tokens, labels, weights, fold_ids, masks, sizes, source, seed, device,
                      appearance=None):
    outputs = []
    for fold in E.FOLD_IDS:
        adapt = fold_ids != fold
        held_out = np.flatnonzero(~adapt)
        train_tokens = tokens[adapt].astype(np.float32)
        train_labels = labels[adapt].astype(np.float32)
        train_weights = weights[adapt].astype(np.float32)
        if appearance is not None:
            train_tokens = np.concatenate((train_tokens, appearance[adapt].astype(np.float32)))
            train_labels = np.concatenate((train_labels, train_labels))
            train_weights = np.concatenate((train_weights, train_weights))
        model = A.finetune_weighted(anchor, train_tokens, train_labels, train_weights, LO_GRID,
                                    seed=seed, device=device)
        score = E.score(model, tokens[held_out].astype(np.float32), [masks[i] for i in held_out],
                        sizes[held_out], device)
        source_dice = float(E.score(model, *source, device).dice.mean()) if source else np.nan
        score["kvasir_dice"] = source_dice
        score.index = held_out
        outputs.append(score)
    return pd.concat(outputs).sort_index()


def run_highres(config, out, seed, sites, device, train_only):
    high = highres_model(config, out, seed, device)
    if train_only:
        return
    anchor, peer = base_models(seed, device)
    source = source_validation(config)
    threshold = calibration(anchor, high, config, out, seed, device)
    variants = ("highres_source", "resolution_average", "average_adapt", "stable_repair")
    for site in sites:
        if all(finished(out, seed, site, method) for method in variants):
            continue
        dataset, names, tokens, sizes, folds = target_cache(site, seed)
        masks = E.dataset_files(config, dataset, names, "masks")
        probs_hi = predict(high, aligned_view(dataset, "672", names, sizes), HI_GRID, device)
        probs_lo = predict(anchor, tokens, LO_GRID, device)
        peer_fg = predict(peer, tokens, LO_GRID, device) >= 0.5
        probs_flip = predict(high, aligned_view(dataset, "672_flip", names, sizes), HI_GRID, device)
        hi_256 = resize(probs_hi)
        average = (probs_lo + hi_256) / 2
        primary = probs_lo >= 0.5
        repair = primary | ((hi_256 >= threshold) & (resize(probs_flip[:, :, ::-1]) >= threshold))
        weights = E.agreement_weights(primary, peer_fg)
        scores = {
            "highres_source": score_probs(probs_hi, masks, sizes),
            "resolution_average": score_probs(average, masks, sizes),
        }
        for method, labels in (("average_adapt", average >= 0.5), ("stable_repair", repair)):
            scores[method] = adaptation_scores(anchor, tokens, labels, weights, folds, masks, sizes, source,
                                                seed, device)
        for method, rows in scores.items():
            save_scores(rows, out, method, seed, site, names, folds)
        print(f"Completed high-resolution seed {seed} {site}; repaired {(repair & ~primary).sum():,} pixels",
              flush=True)


def run_appearance(config, out, seed, sites, device):
    anchor, peer = base_models(seed, device)
    source = source_validation(config)
    method = "appearance_consistency"
    for site in sites:
        if finished(out, seed, site, method):
            continue
        dataset, names, tokens, sizes, folds = target_cache(site, seed)
        masks = E.dataset_files(config, dataset, names, "masks")
        augmented = aligned_view(dataset, "448_appearance", names, sizes)
        labels = predict(anchor, tokens, LO_GRID, device) >= 0.5
        weights = E.agreement_weights(labels, predict(peer, tokens, LO_GRID, device) >= 0.5)
        scores = adaptation_scores(anchor, tokens, labels, weights, folds, masks, sizes, source,
                                   seed, device, appearance=augmented)
        save_scores(scores, out, method, seed, site, names, folds)
        print(f"Completed appearance consistency seed {seed} {site}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("highres", "appearance"), required=True)
    parser.add_argument("--sites", nargs="+", default=[*E.SITES, "ETIS"], choices=(*E.SITES, "ETIS"))
    parser.add_argument("--seeds", nargs="+", type=int, default=[42], choices=A.SEEDS)
    parser.add_argument("--out-dir", type=Path, default=OUT)
    parser.add_argument("--train-only", action="store_true")
    args = parser.parse_args()
    device = torch.device("cuda")
    config = read_config()
    for seed in args.seeds:
        if args.mode == "highres":
            run_highres(config, args.out_dir, seed, args.sites, device, args.train_only)
        else:
            run_appearance(config, args.out_dir, seed, args.sites, device)


if __name__ == "__main__":
    main()
