"""Evaluate published decoder adaptation baselines plus the external ETIS check."""

import argparse
import copy
import fcntl
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
import yaml

if __package__:
    from . import run_resolution_aware as experiment
    from .prepare_etis import ETIS
else:
    import run_resolution_aware as experiment
    from prepare_etis import ETIS


ROOT = experiment.ROOT
A = experiment.ablation
GRID = experiment.GRID[448]
BATCH_SIZE = A.FT_BS
TENT_LR = 1e-4
BASELINES = ("adabn", "offline_tent")
DEFAULT_OUT = ROOT / "outputs/14_followup"


def batches(tokens, device, order):
    for start in range(0, len(order), BATCH_SIZE):
        chunk = tokens[order[start:start + BATCH_SIZE]]
        nchw = chunk.reshape(len(chunk), GRID, GRID, -1).transpose(0, 3, 1, 2)
        yield torch.from_numpy(np.ascontiguousarray(nchw, dtype=np.float32)).to(device)


@torch.no_grad()
def calibrate_batchnorm(model, tokens, device):
    """Set population moments from the adaptation set, in decoder layer order."""
    model.eval()
    for layer in model.modules():
        if not isinstance(layer, nn.BatchNorm2d):
            continue
        observations = 0
        total = torch.zeros_like(layer.running_mean, dtype=torch.float64)
        total_square = torch.zeros_like(total)

        def accumulate(_, inputs):
            nonlocal observations
            x = inputs[0]
            count = x.numel() // x.shape[1]
            variance, average = torch.var_mean(x, dim=(0, 2, 3), correction=0)
            average = average.double()
            total.add_(average * count)
            total_square.add_((variance.double() + average.square()) * count)
            observations += count

        handle = layer.register_forward_pre_hook(accumulate)
        try:
            for batch in batches(tokens, device, np.arange(len(tokens))):
                model(batch)
        finally:
            handle.remove()
        mean = total / observations
        variance = (total_square / observations - mean.square()).clamp_min(0)
        layer.running_mean.copy_(mean)
        layer.running_var.copy_(variance)
    return model


def adapt_adabn(anchor, tokens, device):
    return calibrate_batchnorm(copy.deepcopy(anchor), tokens, device)


def adapt_tent(anchor, tokens, device, seed, steps):
    """Adapt BN affine parameters with Tent, then freeze target BN moments for scoring."""
    model = copy.deepcopy(anchor).train().requires_grad_(False)
    layers = [layer for layer in model.modules() if isinstance(layer, nn.BatchNorm2d)]
    affine = []
    for layer in layers:
        layer.track_running_stats = False
        affine.extend((layer.weight.requires_grad_(True), layer.bias.requires_grad_(True)))
    optimizer = torch.optim.Adam(affine, lr=TENT_LR)
    rng = np.random.default_rng(seed)
    updates = 0
    while updates < steps:
        for batch in batches(tokens, device, rng.permutation(len(tokens))):
            logits = model(batch)
            prob = logits.sigmoid()
            entropy = prob * F.softplus(-logits) + (1 - prob) * F.softplus(logits)
            optimizer.zero_grad()
            entropy.mean().backward()
            optimizer.step()
            updates += 1
            if updates == steps:
                break
    for layer in layers:
        layer.track_running_stats = True
    return calibrate_batchnorm(model, tokens, device)


def load_decoder(directory, size, seed, device):
    path = directory / f"decoder_{size}_seed{seed}.pt"
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = A.PatchDecoder().to(device).eval()
    model.load_state_dict(checkpoint["model"])
    return model


def source_validation(config):
    split = json.loads(A.SPLIT_PATH.read_text())
    names, tokens, sizes = experiment.feature_data(448, "kvasir", "filenames", "patch_tokens", "orig_sizes")
    indices = pd.Index(names).get_indexer(split["val"])
    if (indices < 0).any():
        raise ValueError("Kvasir validation IDs missing from the feature cache")
    paths = experiment.dataset_files(config, "kvasir", split["val"], "masks")
    return tokens[indices].astype(np.float32), paths, sizes[indices]


def run_baselines(config, dataset, site, seed, fold, assignments, data, anchor, source, device):
    names, tokens, sizes = data
    fold_ids = assignments.set_index("filename").loc[names, "fold"].to_numpy()
    adapt = np.flatnonzero(fold_ids != fold)
    evaluate = np.flatnonzero(fold_ids == fold)
    target_tokens = tokens[adapt].astype(np.float32)
    heldout_tokens = tokens[evaluate].astype(np.float32)
    heldout_masks = experiment.dataset_files(config, dataset, names[evaluate], "masks")
    outputs, metrics = [], []
    for name, method in [
        ("adabn", lambda: adapt_adabn(anchor, target_tokens, device)),
        ("offline_tent", lambda: adapt_tent(anchor, target_tokens, device, seed, A.FT_STEPS)),
    ]:
        start = time.perf_counter()
        model = method()
        torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - start
        scored = experiment.score(model, heldout_tokens, heldout_masks, sizes[evaluate], device)
        source_dice = experiment.score(model, *source, device).dice.mean()
        outputs.append(scored.assign(site=site, seed=seed, fold=fold, variant=name,
                                     filename=names[evaluate]))
        metrics.append({"site": site, "seed": seed, "fold": fold, "variant": name,
                        "source_val_dice": float(source_dice), "adaptation_seconds": elapsed,
                        "n_adapt": len(adapt), "n_eval": len(evaluate)})
    return pd.concat(outputs, ignore_index=True), metrics


def run(args):
    root = args.out_dir
    previous = args.core_dir / f"seed{args.seed}"
    previous_settings = json.loads((previous / "settings.json").read_text())
    device = torch.device("cuda")
    config = yaml.safe_load((ROOT / "configs/datasets.yaml").read_text())
    config["datasets"]["etis"] = ETIS
    # The existing run_fold helper resolves paths under polypgen_<site>.
    config["datasets"]["polypgen_ETIS"] = ETIS
    decoder_directory = Path(previous_settings["checkpoint_dir"]) / previous_settings["checkpoint_signature"]
    anchor = load_decoder(decoder_directory, 448, args.seed, device)
    source = source_validation(config)

    for collection in args.datasets:
        output = root / collection / f"seed{args.seed}"
        output.mkdir(parents=True, exist_ok=True)
        with (output / ".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            print(f"Seed {args.seed}, {collection}", flush=True)
            if collection == "polypgen":
                folds_path = previous / "folds.csv"
                sites = previous_settings["sites"]
                models = None
            else:
                folds_path = root / "etis_folds.csv"
                sites = ["ETIS"]
                models = (
                    anchor, load_decoder(decoder_directory, 448, args.seed + 100, device),
                    load_decoder(decoder_directory, 224, args.seed, device),
                )
            settings = {
                "seed": args.seed, "dataset": collection, "sites": sites,
                "core_dir": str(previous.resolve()),
                "fold_sha256": hashlib.sha256(folds_path.read_bytes()).hexdigest(),
                "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "tent_lr": TENT_LR, "tent_steps": A.FT_STEPS, "batch_size": BATCH_SIZE,
            }
            settings_path = output / "settings.json"
            if settings_path.exists():
                if settings != json.loads(settings_path.read_text()):
                    raise ValueError(f"Settings changed for {output}")
            else:
                experiment.write_json(settings_path, settings)
            folds = pd.read_csv(folds_path, dtype={"filename": str})
            all_rows, all_stats = [], []
            for site in sites:
                dataset = "etis" if site == "ETIS" else f"polypgen_{site}"
                assignments = folds[folds.site == site]
                cache_448, caches = None, None
                for fold in experiment.FOLD_IDS:
                    fold_dir = output / site / f"fold{fold}"
                    fold_dir.mkdir(parents=True, exist_ok=True)
                    score_path, marker_path = fold_dir / "per_image.csv", fold_dir / "metrics.json"
                    if not (score_path.is_file() and marker_path.is_file()):
                        if cache_448 is None:
                            cache_448 = experiment.feature_data(
                                448, dataset, "filenames", "patch_tokens", "orig_sizes",
                            )
                            if models:
                                caches = {448: cache_448, 224: experiment.feature_data(
                                    224, dataset, "filenames", "patch_tokens",
                                )}
                        rows, stats = run_baselines(
                            config, dataset, site, args.seed, fold, assignments, cache_448,
                            anchor, source, device,
                        )
                        if models:
                            paired, stats_trio = experiment.run_fold(
                                args, config, site, args.seed, fold, assignments, caches,
                                models, (None, None, source[0], None, *source[1:]), device,
                            )
                            rows = pd.concat([rows, paired], ignore_index=True)
                            stats.extend(stats_trio["variants"])
                        rows.to_csv(score_path, index=False)
                        experiment.write_json(marker_path, stats)
                        print(f"Completed {collection} {site} fold {fold}", flush=True)
                    all_rows.append(pd.read_csv(score_path, dtype={"filename": str}))
                    all_stats.extend(json.loads(marker_path.read_text()))
            pd.concat(all_rows, ignore_index=True).to_csv(output / "per_image.csv", index=False)
            pd.DataFrame(all_stats).to_csv(output / "run_metrics.csv", index=False)
            print(f"Saved {output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", required=True, choices=range(42, 47), type=int)
    parser.add_argument("--datasets", nargs="+", required=True, choices=("polypgen", "etis"))
    parser.add_argument("--core-dir", type=Path, default=ROOT / "outputs/13_resolution_aware/full_sweep")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    args.smoke = False
    if not torch.cuda.is_available():
        parser.error("CUDA is required for matched GPU runs")
    run(args)


if __name__ == "__main__":
    main()
