"""Compare symmetric and resolution-aware agreement on held-out PolypGen folds."""

import argparse
from collections import Counter
import fcntl
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
import torch
import yaml

if __package__:
    from . import ablation_multires as ablation
else:
    import ablation_multires as ablation


SITES = tuple(f"C{i}" for i in range(1, 7))
VARIANTS = (
    "source_448", "uniform", "agree_448_448", "symmetric_trio", "resolution_aware",
)
FOLD_IDS = (0, 1, 2)
GRID = {224: ablation.GRID_224, 448: ablation.GRID_448}
SOURCE_BATCH_SIZE = {224: 32, 448: 16}
ROOT = ablation.ROOT


def agreement_weights(anchor, *peers):
    """Keep the anchor labels and weight them by the fraction of peers agreeing."""
    votes = np.zeros(anchor.shape, dtype=np.float32)
    for peer in peers:
        votes += peer == anchor
    return 0.1 + 0.9 * (votes / len(peers))


def resolution_aware_weights(anchor, peer_448, peer_224, symmetric):
    """Halve the dissent penalty for foreground corroborated at 448."""
    corroborated_foreground = anchor & peer_448 & ~peer_224
    return np.where(corroborated_foreground, np.float32(0.775), symmetric)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sites", nargs="+", choices=SITES, default=["C5"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[42])
    parser.add_argument("--folds", nargs="+", choices=FOLD_IDS, type=int, default=[0])
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--out-dir", type=Path, help="Run directory. Reuse to resume.")
    parser.add_argument("--checkpoint-dir", type=Path,
                        default=ROOT / "checkpoints/resolution_aware")
    parser.add_argument("--fold-manifest", type=Path,
                        help="Optional audited CSV with site, filename, group, and fold columns")
    parser.add_argument("--smoke", action="store_true",
                        help="Use tiny subsets, one source epoch, and two adaptation steps")
    args = parser.parse_args()
    for field in ("sites", "seeds", "folds"):
        setattr(args, field, sorted(set(getattr(args, field))))
    if any(seed < 0 or seed > 2**32 - 101 for seed in args.seeds):
        parser.error("--seeds must leave room for the 448 peer's seed + 100")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable to this Python process")
    if args.out_dir is None:
        mode = "smoke" if args.smoke else "pilot"
        args.out_dir = ROOT / "outputs/13_resolution_aware" / mode
    return args


def feature_path(size, dataset):
    return ROOT / "features" / f"dinov2_vits14_{size}" / f"{dataset}.npz"


def feature_data(size, dataset, *fields):
    with np.load(feature_path(size, dataset)) as data:
        return tuple(data[field] for field in fields)


def dataset_files(config, dataset, filenames, kind):
    entry = config["datasets"][dataset]
    directory = ROOT / config["data_root"] / entry[kind]
    if kind == "masks":
        paths = [directory / entry["mask_pattern"].format(stem=name) for name in filenames]
    else:
        by_name = {path.stem: path for path in directory.iterdir()
                   if path.suffix.lower() in {".jpg", ".png", ".bmp"}}
        paths = [by_name.get(name, directory / f"{name}.jpg") for name in filenames]
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"Missing {kind} file for {dataset}: {path}")
    return paths


def make_folds(config, sites, manifest_path):
    rows = []
    if manifest_path:
        manifest = pd.read_csv(manifest_path, dtype={"site": str, "filename": str, "group": str},
                               keep_default_na=False)
        if not {"site", "filename", "group", "fold"} <= set(manifest):
            raise ValueError("Fold manifest requires site, filename, group, and fold columns")
    for site in sites:
        dataset = f"polypgen_{site}"
        (filenames,) = feature_data(448, dataset, "filenames")
        if len(set(filenames)) != len(filenames):
            raise ValueError(f"Duplicate feature IDs for {dataset}")
        paths = dataset_files(config, dataset, filenames, "images")
        # This groups byte-identical files. An audited manifest can use patients or sequences.
        hashes = [hashlib.sha256(path.read_bytes()).hexdigest() for path in paths]
        by_name = pd.DataFrame({"filename": filenames, "image_sha256": hashes})
        if manifest_path:
            supplied = manifest.loc[manifest.site == site, ["filename", "group", "fold"]]
            if set(supplied.filename) != set(filenames) or supplied.filename.duplicated().any():
                raise ValueError(f"{site} manifest must cover the cache IDs exactly once")
            by_name = by_name.merge(supplied, on="filename", validate="one_to_one")
        else:
            by_name["group"] = hashes
            by_name["fold"] = -1
            for fold, (_, heldout) in enumerate(GroupKFold(n_splits=3).split(filenames, groups=hashes)):
                by_name.loc[heldout, "fold"] = fold
        if set(by_name.fold) != set(FOLD_IDS) or (by_name.group.str.strip() == "").any():
            raise ValueError(f"{site} requires three nonempty folds and group IDs")
        for group_column in ("group", "image_sha256"):
            if by_name.groupby(group_column).fold.nunique().gt(1).any():
                raise ValueError(f"{site} splits {group_column} across folds")
        by_name.insert(0, "site", site)
        rows.append(by_name)
    return pd.concat(rows, ignore_index=True)


def source_data(config, size, split, smoke):
    filenames, tokens, sizes = feature_data(
        size, "kvasir", "filenames", "patch_tokens", "orig_sizes",
    )
    lookup = {name: i for i, name in enumerate(filenames)}
    train_names = split["train"][:8] if smoke else split["train"]
    val_names = split["val"][:4] if smoke else split["val"]
    train_idx = [lookup[name] for name in train_names]
    val_idx = [lookup[name] for name in val_names]
    train_masks = dataset_files(config, "kvasir", train_names, "masks")
    val_masks = dataset_files(config, "kvasir", val_names, "masks")
    train_tokens = tokens[train_idx].astype(np.float32)
    val_tokens = tokens[val_idx].astype(np.float32)
    mask_size = GRID[size] * 8
    return (
        train_tokens, ablation.load_masks(train_masks, mask_size),
        val_tokens, ablation.load_masks(val_masks, mask_size),
        val_masks, sizes[val_idx],
    )


def get_decoder(args, source, size, seed, signature, device):
    path = args.checkpoint_dir / signature / f"decoder_{size}_seed{seed}.pt"
    if not path.exists():
        print(f"Training {size} decoder for seed {seed}", flush=True)
        start = time.perf_counter()
        model, dice = ablation.train_decoder(
            *source[:4], GRID[size], n_epochs=1 if args.smoke else 80,
            bs=SOURCE_BATCH_SIZE[size], seed=seed, device=device,
        )
        checkpoint = {
            "model": {name: value.cpu() for name, value in model.state_dict().items()},
            "source_val_native_dice": dice,
            "train_seconds": time.perf_counter() - start,
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".pt") as staging:
            torch.save(checkpoint, staging.name)
            try:
                os.link(staging.name, path)
            except FileExistsError:
                # A concurrent run published this source checkpoint first.
                pass
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = ablation.PatchDecoder().to(device).eval()
    model.load_state_dict(checkpoint["model"])
    print(f"Using {path.name} (native source Dice {checkpoint['source_val_native_dice']:.4f})",
          flush=True)
    return model


def score(model, tokens, mask_paths, sizes, device, grid=GRID[448]):
    probabilities = ablation.sigmoid(ablation.get_logits(model, tokens, grid, device=device))
    rows = pd.DataFrame(ablation.eval_at_orig(probabilities, mask_paths, sizes, grid * 8))
    rows["gt_area_fraction"] = (rows.tp + rows.fn) / np.prod(sizes, axis=1, dtype=np.int64)
    return rows


def run_fold(args, config, site, seed, fold, assignments, caches, models, source, device):
    names_224, tokens_224 = caches[224]
    names_448, tokens_448, sizes = caches[448]
    name_to_224 = {name: index for index, name in enumerate(names_224)}
    if len(names_224) != len(name_to_224) or set(names_224) != set(names_448):
        raise ValueError(f"{site} has different or repeated image IDs across resolutions")
    fold_ids = assignments.set_index("filename").loc[names_448, "fold"].to_numpy()
    adapt_idx = np.flatnonzero(fold_ids != fold)
    score_idx = np.flatnonzero(fold_ids == fold)
    if args.smoke:
        adapt_idx, score_idx = adapt_idx[:4], score_idx[:4]
    target = tokens_448[adapt_idx].astype(np.float32)
    target_224 = tokens_224[[name_to_224[name] for name in names_448[adapt_idx]]].astype(np.float32)
    anchor_model, peer_448_model, peer_224_model = models

    start = time.perf_counter()
    anchor = ablation.sigmoid(
        ablation.get_logits(anchor_model, target, GRID[448], device=device)
    ) >= 0.5
    peer_448 = ablation.sigmoid(
        ablation.get_logits(peer_448_model, target, GRID[448], device=device)
    ) >= 0.5
    probs_224 = ablation.sigmoid(ablation.get_logits(peer_224_model, target_224, GRID[224], device=device))
    peer_224 = np.stack([ablation.upsample_probs(p, ablation.MASK_448, ablation.MASK_448)
                         for p in probs_224]) >= 0.5
    symmetric = agreement_weights(anchor, peer_448, peer_224)
    aware = resolution_aware_weights(anchor, peer_448, peer_224, symmetric)
    gate_pixels = int(np.count_nonzero(aware > symmetric))
    pseudo_seconds = time.perf_counter() - start
    weights = {
        "uniform": np.ones_like(symmetric),
        "agree_448_448": agreement_weights(anchor, peer_448),
        "symmetric_trio": symmetric,
        "resolution_aware": aware,
    }
    labels = anchor.astype(np.float32)
    steps = 2 if args.smoke else ablation.FT_STEPS
    evaluated_names = names_448[score_idx]
    evaluated_tokens = tokens_448[score_idx].astype(np.float32)
    # Only held-out target masks are opened, and only in score().
    evaluated_paths = dataset_files(config, f"polypgen_{site}", evaluated_names, "masks")
    rows, stats = [], []
    for variant in VARIANTS:
        start = time.perf_counter()
        model = anchor_model
        if variant != "source_448":
            model = ablation.finetune_weighted(
                anchor_model, target, labels, weights[variant], GRID[448],
                seed=seed, steps=steps, device=device,
            )
        if variant != "source_448" and device.type == "cuda":
            torch.cuda.synchronize(device)
        adaptation_seconds = time.perf_counter() - start if variant != "source_448" else 0.0
        start = time.perf_counter()
        metrics = score(model, evaluated_tokens, evaluated_paths, sizes[score_idx], device)
        target_score_seconds = time.perf_counter() - start
        source_metrics = score(model, source[2], source[4], source[5], device)
        metrics = metrics.assign(site=site, seed=seed, fold=fold, variant=variant,
                                 filename=evaluated_names)
        rows.append(metrics)
        stats.append({
            "site": site, "seed": seed, "fold": fold, "variant": variant,
            "n_adapt": len(adapt_idx), "n_eval": len(score_idx),
            "source_val_dice": float(source_metrics.dice.mean()),
            "target_score_seconds": target_score_seconds,
            "adaptation_seconds": adaptation_seconds,
        })
    print(f"{site} seed {seed} fold {fold}: {len(adapt_idx)} adapt, {len(score_idx)} held out, "
          f"{gate_pixels:,} of {anchor.size:,} pixels upweighted", flush=True)
    return pd.concat(rows, ignore_index=True), {
        "variants": stats, "pseudo_label_seconds": pseudo_seconds,
        "gate_pixels": gate_pixels, "total_pseudo_pixels": anchor.size,
    }


def write_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2) + "\n")
    temporary.replace(path)


def write_report(out_dir, results, unit_stats, settings):
    unit_rows = pd.DataFrame([
        dict(row, pseudo_label_seconds=unit["pseudo_label_seconds"],
             gate_pixels=unit["gate_pixels"], total_pseudo_pixels=unit["total_pseudo_pixels"])
        for unit in unit_stats for row in unit["variants"]
    ])
    results.to_csv(out_dir / "per_image.csv", index=False)
    unit_rows.to_csv(out_dir / "run_metrics.csv", index=False)
    keys = ["site", "seed", "variant"]
    positives = results[results.is_pos]
    empties = results[~results.is_pos]
    small = positives[positives.gt_area_fraction < 0.01].copy()
    small["recall"] = small.tp / (small.tp + small.fn)
    positive_dice = positives.groupby(keys).dice.mean().groupby(["site", "variant"]).mean()
    all_dice = results.groupby(keys).dice.mean().groupby(["site", "variant"]).mean()
    small_dice = small.groupby(keys).dice.mean().groupby(["site", "variant"]).mean()
    small_recall = small.groupby(keys).recall.mean().groupby(["site", "variant"]).mean()
    false_positives = empties.groupby(["site", "variant"]).fp_on_empty.mean()
    counts = empties.groupby(["site", "variant"]).fp_on_empty.size()
    source_dice = unit_rows.groupby(["site", "variant"]).source_val_dice.mean()
    title = "# Resolution-aware agreement results"
    if settings["smoke"]:
        title += " — CPU/GPU smoke check"
    lines = [
        title, "",
        f"Sites {', '.join(settings['sites'])} · seeds {settings['seeds']} · "
        f"held-out folds {settings['folds']} · device `{settings['device']}`.", "",
        f"Source epochs {settings['source_epochs']} · adaptation updates {settings['adaptation_steps']}.",
        "", settings["split_note"], "",
        "Positive Dice and small-polyp metrics are averaged within each center and seed, "
        "then across seeds. Small polyps occupy less than 1% of the original mask area.",
        "Empty-image counts include each evaluated image–seed pair. A dash indicates missing support.",
        "",
        "| Center | Method | Positive Dice | All Dice | Small Dice | Small recall | "
        "Empty FP rate | Empty n | Kvasir Dice |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    if settings["smoke"]:
        lines.insert(2, "**Tiny data subsets and shortened training. Use these values to verify the runner.**\n")
    for site in settings["sites"]:
        for variant in VARIANTS:
            key = (site, variant)
            values = [series.get(key, np.nan) for series in
                      (positive_dice, all_dice, small_dice, small_recall, false_positives)]
            columns = " | ".join(f"{value:.4f}" if pd.notna(value) else "—" for value in values)
            lines.append(f"| {site} | {variant} | {columns} | {counts.get(key, 0)} | "
                         f"{source_dice.loc[key]:.4f} |")
    if not positive_dice.empty:
        wide = positive_dice.unstack("variant")
        deltas = wide.get("resolution_aware", pd.Series(dtype=float)) - wide.get(
            "symmetric_trio", pd.Series(dtype=float))
        lines.extend(["", "## Paired positive-Dice difference", "",
                      "Resolution-aware minus symmetric, on the same images and seeds.", ""])
        lines.extend(f"- {site}  {delta:+.4f}" for site, delta in deltas.dropna().items())
        if deltas.notna().any():
            lines.append(f"- Macro across centers with positives  {deltas.mean():+.4f}")
    gate_pixels = sum(unit["gate_pixels"] for unit in unit_stats)
    total_pixels = sum(unit["total_pseudo_pixels"] for unit in unit_stats)
    lines.extend(["", "## Adaptation diagnostics", "",
                  f"The rule increased {gate_pixels:,} of {total_pixels:,} adaptation pixel weights "
                  f"({gate_pixels / total_pixels:.3%}).", "",
                  "See `per_image.csv` for individual scores, `run_metrics.csv` for timing "
                  "and source evaluation, and `folds.csv` for the split assignments."])
    (out_dir / "RESULTS.md").write_text("\n".join(lines) + "\n")


def run(args, device):
    config = yaml.safe_load((ROOT / "configs/datasets.yaml").read_text())
    split = json.loads(ablation.SPLIT_PATH.read_text())
    folds = make_folds(config, args.sites, args.fold_manifest)
    source_signature = {
        "split": split, "device": device.type, "torch": str(torch.__version__),
        "smoke": args.smoke,
        "features": {size: (feature_path(size, "kvasir").stat().st_size,
                            feature_path(size, "kvasir").stat().st_mtime_ns)
                     for size in GRID},
        "source_code": hashlib.sha256(Path(ablation.__file__).read_bytes()
                                     + (ROOT / "src/patch_decoder.py").read_bytes()).hexdigest(),
    }
    signature = hashlib.sha256(json.dumps(source_signature, sort_keys=True).encode()).hexdigest()[:16]
    settings = {
        "sites": args.sites, "seeds": args.seeds, "folds": args.folds, "smoke": args.smoke,
        "device": str(device), "source_epochs": 1 if args.smoke else 80,
        "adaptation_steps": 2 if args.smoke else ablation.FT_STEPS,
        "checkpoint_signature": signature, "checkpoint_dir": str(args.checkpoint_dir.resolve()),
        "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "target_cache_mtime_ns": {
            f"{site}_{size}": feature_path(size, f"polypgen_{site}").stat().st_mtime_ns
            for site in args.sites for size in GRID
        },
        "fold_sha256": hashlib.sha256(folds.to_csv(index=False).encode()).hexdigest(),
        "split_note": ("User-supplied folds. Rows sharing a group or exact image hash stay together."
                       if args.fold_manifest else
                       "Folds group byte-identical images within each center. "
                       "Patient independence and near-duplicate exclusion are unverified."),
    }
    settings_path = args.out_dir / "settings.json"
    if settings_path.exists():
        if settings != json.loads(settings_path.read_text()):
            raise ValueError("Settings differ from the existing run. Choose a different --out-dir.")
    else:
        write_json(settings_path, settings)
    folds.to_csv(args.out_dir / "folds.csv", index=False)

    source = {}
    complete = []
    unit_stats = []
    for seed in args.seeds:
        models = None
        for site in args.sites:
            cached_features = None
            for fold in args.folds:
                unit = args.out_dir / f"seed{seed}" / site / f"fold{fold}"
                unit.mkdir(parents=True, exist_ok=True)
                scored_file, stats_file = unit / "per_image.csv", unit / "metrics.json"
                if scored_file.exists() and stats_file.exists():
                    print(f"Reusing {site} seed {seed} fold {fold}", flush=True)
                else:
                    if models is None:
                        if not source:
                            source = {size: source_data(config, size, split, args.smoke) for size in GRID}
                        models = tuple(get_decoder(args, source[size], size, model_seed, signature, device)
                                       for size, model_seed in ((448, seed), (448, seed + 100), (224, seed)))
                    if cached_features is None:
                        dataset = f"polypgen_{site}"
                        cached_features = {
                            224: feature_data(224, dataset, "filenames", "patch_tokens"),
                            448: feature_data(448, dataset, "filenames", "patch_tokens", "orig_sizes"),
                        }
                    per_image, stats = run_fold(
                        args, config, site, seed, fold, folds[folds.site == site],
                        cached_features, models, source[448], device,
                    )
                    per_image.to_csv(scored_file, index=False)
                    write_json(stats_file, stats)
                complete.append(pd.read_csv(scored_file))
                unit_stats.append(json.loads(stats_file.read_text()))
    write_report(args.out_dir, pd.concat(complete, ignore_index=True), unit_stats, settings)
    print(f"Results saved to {args.out_dir / 'RESULTS.md'}", flush=True)


def main():
    args = parse_args()
    device = ablation.DEVICE if args.device == "auto" else torch.device(args.device)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with (args.out_dir / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(f"Another process is already writing to {args.out_dir}")
        run(args, device)


if __name__ == "__main__":
    main()
