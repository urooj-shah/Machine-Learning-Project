"""Run the matched-budget confidence and agreement ablation on saved folds."""

import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch
import yaml

if __package__:
    from . import run_resolution_aware as experiment
    from .prepare_etis import ETIS
    from .run_adaptation_followup import load_decoder, source_validation
    from .summarize_confidence_agreement import METHODS, NEW_METHODS, PAIR, write_report
else:
    import run_resolution_aware as experiment
    from prepare_etis import ETIS
    from run_adaptation_followup import load_decoder, source_validation
    from summarize_confidence_agreement import METHODS, NEW_METHODS, PAIR, write_report


A = experiment.ablation
ROOT = experiment.ROOT
CORE = ROOT / "outputs/13_resolution_aware/full_sweep"
FOLLOWUP = ROOT / "outputs/14_followup"
DEFAULT_OUT = ROOT / "outputs/16_confidence_agreement"
KEY = ["site", "fold", "seed", "variant"]
REFERENCES = [method for method in METHODS if method not in NEW_METHODS]


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def matched_selection(anchor, agreement, priority):
    """Match the high-weight quota in each class, breaking ties in cache order."""
    selected = np.zeros(anchor.size, dtype=bool)
    flattened_agreement = agreement.ravel()
    flattened_priority = priority.ravel()
    for foreground in (False, True):
        indices = np.flatnonzero(anchor.ravel() == foreground)
        high_count = np.count_nonzero(flattened_agreement[indices])
        if high_count == 0:
            continue
        if high_count == len(indices):
            selected[indices] = True
            continue
        scores = flattened_priority[indices]
        cutoff_index = len(scores) - high_count
        cutoff = np.partition(scores, cutoff_index)[cutoff_index]
        higher = scores > cutoff
        selected[indices[higher]] = True
        ties_needed = high_count - np.count_nonzero(higher)
        selected[indices[scores == cutoff][:ties_needed]] = True
    return selected.reshape(anchor.shape)


def assignments_from_predictions(probability, peer):
    anchor = probability >= 0.5
    agreed = anchor == peer
    confidence = 2 * np.abs(probability - 0.5)
    # Strongly confident disagreements can outrank low-confidence agreements.
    combined = confidence * np.where(agreed, np.float32(1), np.float32(0.5))
    return anchor, {
        PAIR: agreed,
        NEW_METHODS[0]: matched_selection(anchor, agreed, confidence),
        NEW_METHODS[1]: matched_selection(anchor, agreed, combined),
    }


def load_references(seeds):
    records = []
    fingerprints = {}
    for seed in seeds:
        core = CORE / f"seed{seed}"
        settings = json.loads((core / "settings.json").read_text())
        if (settings["smoke"] or settings["seeds"] != [seed]
                or tuple(settings["sites"]) != experiment.SITES
                or tuple(settings["folds"]) != experiment.FOLD_IDS
                or settings["adaptation_steps"] != A.FT_STEPS):
            raise ValueError(f"Incompatible reference protocol in {core}")
        for site in experiment.SITES:
            cache = experiment.feature_path(448, f"polypgen_{site}")
            if cache.stat().st_mtime_ns != settings["target_cache_mtime_ns"][f"{site}_448"]:
                raise ValueError(f"The cache used by {core} has changed: {cache}")
        decoder_dir = Path(settings["checkpoint_dir"]) / settings["checkpoint_signature"]
        for decoder_seed in (seed, seed + 100):
            path = decoder_dir / f"decoder_448_seed{decoder_seed}.pt"
            fingerprints[str(path.relative_to(ROOT))] = sha256(path)
        for collection, sites, folder, folds_path in (
            ("PolypGen", experiment.SITES, core, core / "folds.csv"),
            ("ETIS", ("ETIS",), FOLLOWUP / "etis" / f"seed{seed}", FOLLOWUP / "etis_folds.csv"),
        ):
            manifest = pd.read_csv(folds_path, dtype={"filename": str, "group": str})
            manifest_hash = sha256(folds_path)
            if collection == "PolypGen":
                expected_hash = settings["fold_sha256"]
            else:
                etis_settings = json.loads((folder / "settings.json").read_text())
                expected_hash = etis_settings["fold_sha256"]
                if Path(etis_settings["core_dir"]) != core or etis_settings["seed"] != seed:
                    raise ValueError(f"ETIS reference does not match {core}")
            if (manifest_hash != expected_hash
                    or set(manifest.site) != set(sites)
                    or manifest.duplicated(["site", "filename"]).any()
                    or manifest.group.isna().any()
                    or manifest.groupby(["site", "group"]).fold.nunique().gt(1).any()):
                raise ValueError(f"Invalid held-out assignments in {folds_path}")
            metrics_path, scores_path = folder / "run_metrics.csv", folder / "per_image.csv"
            for path in (folds_path, metrics_path, scores_path):
                fingerprints[str(path.relative_to(ROOT))] = sha256(path)
            scores = pd.read_csv(scores_path, dtype={"filename": str})
            units = pd.read_csv(metrics_path)
            scores = scores[scores.variant.isin(REFERENCES)]
            units = units[units.variant.isin(REFERENCES)]
            expected_images = manifest[["site", "fold", "filename"]].itertuples(index=False, name=None)
            expected_scores = {(site, fold, seed, method, name)
                               for site, fold, name in expected_images for method in REFERENCES}
            expected_units = {(site, fold, seed, method) for site in sites
                              for fold in experiment.FOLD_IDS for method in REFERENCES}
            for frame, columns, expected in (
                (scores, [*KEY, "filename"], expected_scores), (units, KEY, expected_units)
            ):
                actual = set(frame[columns].itertuples(index=False, name=None))
                if len(frame) != len(expected) or actual != expected:
                    raise ValueError(f"Incomplete or duplicated reference rows in {folder}")
            records.append((collection, seed, decoder_dir, manifest, scores, units))
    return records, fingerprints


def positions_for_cache(names, manifest):
    if len(set(names)) != len(names) or set(names) != set(manifest.filename):
        raise ValueError("Feature cache and held-out assignments have different image IDs")
    return manifest.set_index("filename").loc[names, "fold"].to_numpy()


def predict(model, tokens, device):
    return A.sigmoid(A.get_logits(model, tokens, experiment.GRID[448], device=device))


def fit_fold(anchor_model, peer_model, arrays, fold_ids, fold, mask_paths, source, seed, device,
             steps=A.FT_STEPS):
    names, tokens, sizes = arrays
    adapt = np.flatnonzero(fold_ids != fold)
    held_out = np.flatnonzero(fold_ids == fold)
    adapt_tokens = tokens[adapt].astype(np.float32)
    held_tokens = tokens[held_out].astype(np.float32)

    probabilities = predict(anchor_model, adapt_tokens, device)
    peer = predict(peer_model, adapt_tokens, device) >= 0.5
    labels, selections = assignments_from_predictions(probabilities, peer)
    training_labels = labels.astype(np.float32)
    rows, units = [], []
    for method in NEW_METHODS:
        weights = np.where(selections[method], np.float32(1), np.float32(0.1))
        started = time.perf_counter()
        model = A.finetune_weighted(anchor_model, adapt_tokens, training_labels, weights,
                                    experiment.GRID[448], seed=seed, steps=steps, device=device)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - started
        scores = experiment.score(model, held_tokens, mask_paths, sizes[held_out], device)
        rows.append(scores.assign(seed=seed, fold=fold, variant=method, filename=names[held_out]))
        units.append({
            "variant": method, "seed": seed, "fold": fold,
            "source_val_dice": float(experiment.score(model, *source, device).dice.mean()),
            "adaptation_seconds": elapsed, "n_adapt": len(adapt), "n_eval": len(held_out),
        })

    # This audit uses held-out masks only after both adapted models have been scored.
    held_probabilities = predict(anchor_model, held_tokens, device)
    held_peer = predict(peer_model, held_tokens, device) >= 0.5
    held_labels, held_selections = assignments_from_predictions(held_probabilities, held_peer)
    true_foreground = A.load_masks(mask_paths, A.MASK_448).astype(bool)
    audit = []
    for method, selection in held_selections.items():
        selected_foreground = selection & held_labels
        audit.append({
            "variant": method, "seed": seed, "fold": fold,
            "selected_foreground": int(np.count_nonzero(selected_foreground)),
            "true_foreground": int(np.count_nonzero(selected_foreground & true_foreground)),
            "predicted_foreground": int(np.count_nonzero(held_labels)),
        })
    return pd.concat(rows, ignore_index=True), units, audit


def write_csv(frame, path):
    temporary = path.with_suffix(".tmp")
    frame.to_csv(temporary, index=False)
    temporary.replace(path)


def run(out, device):
    references, fingerprints = load_references(A.SEEDS)
    config_path = ROOT / "configs/datasets.yaml"
    config = yaml.safe_load(config_path.read_text())
    config["datasets"]["etis"] = ETIS
    for path in (config_path, A.SPLIT_PATH):
        fingerprints[str(path.relative_to(ROOT))] = sha256(path)
    cache_times = {}
    for dataset in ("kvasir", "etis", *(f"polypgen_{site}" for site in experiment.SITES)):
        path = experiment.feature_path(448, dataset)
        cache_times[str(path.relative_to(ROOT))] = path.stat().st_mtime_ns
    settings = {
        "seeds": A.SEEDS, "folds": list(experiment.FOLD_IDS), "steps": A.FT_STEPS,
        "learning_rate": A.FT_LR, "batch_size": A.FT_BS, "device": str(device),
        "inputs_sha256": fingerprints,
        "cache_mtime_ns": cache_times,
        "runner_sha256": sha256(Path(__file__)),
        "training_sha256": sha256(Path(A.__file__)),
    }
    out.mkdir(parents=True, exist_ok=True)
    settings_path = out / "settings.json"
    if settings_path.is_file():
        if json.loads(settings_path.read_text()) != settings:
            raise ValueError("Run inputs changed. Use a new --out-dir to start a fresh sweep.")
    else:
        experiment.write_json(settings_path, settings)
    all_scores, all_units, all_audit = [], [], []
    source = None
    for collection, seed, decoder_dir, manifest, reference_scores, reference_units in references:
        all_scores.append(reference_scores.assign(dataset=collection))
        all_units.extend(reference_units.assign(dataset=collection).to_dict("records"))
        models = None
        for site, assignments in manifest.groupby("site"):
            arrays = None
            dataset = "etis" if site == "ETIS" else f"polypgen_{site}"
            for fold in experiment.FOLD_IDS:
                unit = out / collection.lower() / f"seed{seed}" / site / f"fold{fold}"
                scores_path, metrics_path = unit / "per_image.csv", unit / "metrics.json"
                if scores_path.is_file() and metrics_path.is_file():
                    rows = pd.read_csv(scores_path, dtype={"filename": str})
                    metrics = json.loads(metrics_path.read_text())
                else:
                    if source is None:
                        source = source_validation(config)
                    if models is None:
                        models = (load_decoder(decoder_dir, 448, seed, device),
                                  load_decoder(decoder_dir, 448, seed + 100, device))
                    if arrays is None:
                        arrays = experiment.feature_data(448, dataset, "filenames", "patch_tokens", "orig_sizes")
                        fold_ids = positions_for_cache(arrays[0], assignments)
                    held_paths = experiment.dataset_files(config, dataset, arrays[0][fold_ids == fold], "masks")
                    rows, units, audit = fit_fold(*models, arrays, fold_ids, fold, held_paths, source, seed, device)
                    metrics = {"units": units, "audit": audit}
                    unit.mkdir(parents=True, exist_ok=True)
                    write_csv(rows, scores_path)
                    experiment.write_json(metrics_path, metrics)
                    print(f"Completed {collection} {site} seed {seed} fold {fold}", flush=True)
                all_scores.append(rows.assign(dataset=collection, site=site))
                all_units.extend(dict(row, dataset=collection, site=site) for row in metrics["units"])
                all_audit.extend(dict(row, dataset=collection, site=site) for row in metrics["audit"])
    scores = pd.concat(all_scores, ignore_index=True).merge(
        pd.concat([manifest.assign(dataset=collection, seed=seed)
                   for collection, seed, _, manifest, _, _ in references], ignore_index=True)
        [["dataset", "seed", "site", "fold", "filename", "group"]],
        on=["dataset", "seed", "site", "fold", "filename"], how="left", validate="many_to_one",
    )
    units, audit = pd.DataFrame(all_units), pd.DataFrame(all_audit)
    for frame, columns in ((scores, ["dataset", *KEY, "filename"]),
                           (units, ["dataset", *KEY]), (audit, ["dataset", *KEY])):
        if frame.duplicated(columns).any():
            raise ValueError("Duplicate rows in the completed experiment")
    if scores.group.isna().any() or (scores.groupby(["dataset", "seed", "site", "filename"])
                                    .variant.nunique() != len(METHODS)).any():
        raise ValueError("Methods must score the same set of held-out images")
    write_csv(scores, out / "per_image.csv")
    write_csv(units, out / "run_metrics.csv")
    write_csv(audit, out / "foreground_audit.csv")
    write_report(out / "RESULTS.md", scores, units, audit, A.SEEDS)
    print(f"Results saved to {out / 'RESULTS.md'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable to this Python process. Use your GPU VM environment.")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with (args.out_dir / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args.out_dir, torch.device(args.device))


if __name__ == "__main__":
    main()
