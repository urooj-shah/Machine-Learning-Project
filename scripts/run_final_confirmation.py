"""Run the frozen seven-arm confirmation protocol on grouped CVC datasets."""

import argparse
from datetime import datetime, timezone
import json
import time

import numpy as np
import pandas as pd
import torch

from scripts.audit_final_validity import A, E, LO_GRID, OUT, SEEDS
from scripts.cache_extension_features import load_backbone, read_config, extract_features
from scripts.prepare_final_confirmation import DATA, SITES
from scripts.run_adaptation_followup import source_validation
from scripts.run_confidence_agreement import matched_selection, write_csv
from scripts.run_dice_extensions import HI_GRID, OUT as EXT, base_models, predict, resize, score_probs
from scripts import run_lora_extension as lora


ARMS = ("source_448", "uniform", "agree_448_448", "confidence", "resolution_average",
        "stable_repair", "lora_agreement")
ADAPTED = tuple(a for a in ARMS if a not in ("source_448", "resolution_average"))


def cases(site):
    frame = pd.read_csv(OUT / "confirmation/folds.csv", dtype={"filename": str})
    rows = frame[frame.site == site].reset_index(drop=True)
    if rows.empty or set(rows.fold) != set(E.FOLD_IDS) or rows.groupby("group").fold.nunique().gt(1).any():
        raise ValueError(f"Invalid grouped manifest for {site}")
    return rows


def images_for(site, rows, kind):
    return [DATA / site / kind / f"{name}.png" for name in rows.filename]


def cache_file(site, view):
    return DATA / site / f"features_{view}.npy"


@torch.inference_mode()
def cache_views(site, device):
    from PIL import Image, ImageOps

    rows = cases(site)
    paths = images_for(site, rows, "images")
    backbone = load_backbone(device).half()
    for view, size, flipped in (("448", 448, False), ("672", 672, False), ("672_flip", 672, True)):
        path = cache_file(site, view)
        if path.is_file():
            continue
        transform = extract_features.build_transform(size)
        tokens = np.empty((len(rows), (size // 14) ** 2, 384), np.float16)
        for offset in range(0, len(paths), 8):
            images = []
            for path_item in paths[offset:offset+8]:
                with Image.open(path_item) as sample:
                    rgb = sample.convert("RGB")
                images.append(transform(ImageOps.mirror(rgb) if flipped else rgb))
            inputs = torch.stack(images).to(device=device, dtype=torch.float16)
            values = backbone.forward_features(inputs)["x_norm_patchtokens"].cpu().numpy()
            tokens[offset:offset+len(images)] = values
        temporary = path.with_suffix(".tmp.npy")
        np.save(temporary, tokens)
        temporary.replace(path)
        print(f"{site} cached {view} ({len(rows)} images)", flush=True)


def load_high(seed, device):
    checkpoint = EXT / "checkpoints" / f"decoder_672_seed{seed}.pt"
    model = A.PatchDecoder().to(device).eval()
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True)["model"])
    return model


def source_lora(config, seed, device, site, rows):
    split = json.loads(A.SPLIT_PATH.read_text())
    if not (EXT / "checkpoints" / f"lora_448_seed{seed}.pt").is_file():
        raise FileNotFoundError("Frozen LoRA checkpoint is required")
    backbone, head, _ = lora.build_models(seed, device)
    lora.fit(config, EXT, seed, device, backbone, head, split)
    val_images = E.dataset_files(config, "kvasir", split["val"], "images")
    _, masks, sizes = source_validation(config)
    val_tokens = lora.extract(val_images, backbone, device).astype(np.float32)
    torch.cuda.synchronize()
    begin = time.perf_counter()
    site_tokens = lora.extract(images_for(site, rows, "images"), backbone, device)
    torch.cuda.synchronize()
    return head, site_tokens, (val_tokens, masks, sizes), time.perf_counter() - begin


def annotate(scores, rows, method, seed, site):
    return scores.assign(site=site, seed=seed, variant=method,
                         filename=rows.filename.to_numpy(), fold=rows.fold.to_numpy(),
                         group=rows.group.to_numpy())


def run_seed(site, seed, device):
    rows = cases(site)
    output = OUT / "confirmation" / site / f"seed{seed}"
    scores_path, cost_path = output / "per_image.csv", output / "fold_cost.csv"
    if scores_path.is_file() and cost_path.is_file():
        return
    config = read_config()
    saved_448, saved_672, saved_flip = (
        np.load(cache_file(site, view), mmap_mode="r") for view in ("448", "672", "672_flip")
    )
    if any(len(tokens) != len(rows) for tokens in (saved_448, saved_672, saved_flip)):
        raise ValueError("CVC view count differs from the locked manifest")
    mask_paths = images_for(site, rows, "masks")
    sizes = rows[["width", "height"]].to_numpy()
    anchor, peer = base_models(seed, device)
    high = load_high(seed, device)
    source = source_validation(config)
    lora_head, lora_tokens, lora_source, lora_seconds = source_lora(config, seed, device, site, rows)
    threshold = json.loads((EXT / "checkpoints" / f"repair_threshold_seed{seed}.json").read_text())["threshold"]
    predictions = predict(anchor, saved_448, LO_GRID, device)
    primary = predictions >= .5
    peer_fg = predict(peer, saved_448, LO_GRID, device) >= .5
    lora_fg = predict(lora_head, lora_tokens, LO_GRID, device) >= .5
    high_probs = resize(predict(high, saved_672, HI_GRID, device))
    flipped = resize(predict(high, saved_flip, HI_GRID, device)[:, :, ::-1])
    agreement = primary == peer_fg
    repaired = primary | ((high_probs >= threshold) & (flipped >= threshold))
    average = (predictions + high_probs) / 2
    source_dice = E.score(anchor, *source, device).dice.mean()
    parts = [
        annotate(score_probs(predictions, mask_paths, sizes).assign(kvasir_dice=source_dice),
                 rows, "source_448", seed, site),
        annotate(score_probs(average, mask_paths, sizes), rows, "resolution_average", seed, site),
    ]
    costs = []
    for fold in E.FOLD_IDS:
        fit = rows.fold.to_numpy() != fold
        test = np.flatnonzero(~fit)
        clean = saved_448[fit].astype(np.float32)
        adapted_lora = lora_tokens[fit].astype(np.float32)
        labels, agree = primary[fit], agreement[fit]
        quota = matched_selection(labels, agree, 2 * np.abs(predictions[fit] - .5))
        w_agree = np.where(agree, 1, .1)
        for name, initial, tokens, targets, weight, eval_tokens, val in (
            ("uniform", anchor, clean, labels, np.ones_like(labels), saved_448, source),
            ("agree_448_448", anchor, clean, labels, w_agree, saved_448, source),
            ("confidence", anchor, clean, labels, np.where(quota, 1, .1), saved_448, source),
            ("stable_repair", anchor, clean, repaired[fit], w_agree, saved_448, source),
            ("lora_agreement", lora_head, adapted_lora, lora_fg[fit],
             E.agreement_weights(lora_fg[fit], peer_fg[fit]), lora_tokens, lora_source),
        ):
            torch.cuda.synchronize()
            begin = time.perf_counter()
            adapted = A.finetune_weighted(initial, tokens, targets.astype(np.float32),
                                          weight.astype(np.float32), LO_GRID, seed=seed, device=device)
            torch.cuda.synchronize()
            costs.append((site, seed, fold, name, int(fit.sum()), time.perf_counter()-begin,
                          lora_seconds if name == "lora_agreement" else np.nan))
            scores = E.score(adapted, eval_tokens[test].astype(np.float32),
                             [mask_paths[i] for i in test], sizes[test], device)
            scores["kvasir_dice"] = E.score(adapted, *val, device).dice.mean()
            parts.append(annotate(scores, rows.iloc[test], name, seed, site))
    output.mkdir(parents=True, exist_ok=True)
    merged = pd.concat(parts, ignore_index=True)
    if merged.duplicated(["filename", "variant"]).any() or len(merged) != len(rows) * len(ARMS):
        raise ValueError("Confirmation output has incomplete arm coverage")
    write_csv(pd.DataFrame(costs, columns=["site", "seed", "fold", "variant", "n_adapt",
                                          "adaptation_seconds", "lora_extraction_seconds_all_images"]), cost_path)
    write_csv(merged, scores_path)
    print(f"{site} seed {seed} scored {len(rows)} images in {len(ARMS)} arms", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("features", "scores"), required=True)
    parser.add_argument("--site", choices=SITES, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", choices=SEEDS, default=SEEDS)
    args = parser.parse_args()
    if not (OUT / "PREREG_CONFIRM.md").is_file():
        raise FileNotFoundError("Locked preregistration is required")
    device = torch.device("cuda")
    if args.stage == "features":
        cache_views(args.site, device)
    else:
        for seed in args.seeds:
            if datetime.now(timezone.utc).date().isoformat() >= "2026-12-01":
                raise RuntimeError("The requested experiment freeze has started")
            run_seed(args.site, seed, device)


if __name__ == "__main__":
    main()
