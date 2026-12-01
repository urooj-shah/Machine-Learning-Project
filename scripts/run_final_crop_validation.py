"""Validate a fixed crop-only student on the separate PolypGen sequence partition."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import hashlib
import json
import re
import time

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold
import torch

from scripts.cache_extension_features import ROOT, load_backbone, read_config, view_image
from scripts.extract_features import build_transform
from scripts.global_local_views import AGGREGATORS, SIZE, aggregate_crops, encode_crops, predict_crops
from scripts.make_final_tables import read
from scripts.prepare_final_confirmation import DATA as CVC_DATA, fingerprint
from scripts.recall_metrics import from_counts
from scripts.recall_training import Arm, cached_source, fit, source_dice
from scripts.run_dice_extensions import A, E, HI_GRID, LO_GRID, base_models, predict, resize, save_checkpoint
from scripts.run_final_confirmation import load_high
from scripts.run_recall_study import SEEDS, repair_threshold, score_probs
from scripts.run_confidence_agreement import write_csv


OUT = ROOT / "outputs/23_final_crop"
DATA = ROOT / "data/final_crop_validation"
POLYPGEN = ROOT / "data/raw/PolypGen2021_MultiCenterData_v3"
TARGET = POLYPGEN / "sequenceData"
MANIFEST = OUT / "folds.csv"
GEOMETRY = "grid3"
FRAMES_PER_SEQUENCE = 32
METHOD = "crop_only"
SOURCE = "source_448"
UNIFORM = "whole_frame_only"
AGREEMENT = "agree_448_448"
STABLE = "stable_repair_tv3"
UNION = "crop_union"
ARMS = (SOURCE, UNIFORM, AGREEMENT, STABLE, METHOD, UNION)


def image_files(folder):
    return sorted(path for path in folder.iterdir() if path.suffix.lower() in (".jpg", ".png", ".jpeg"))


def development_images():
    config = read_config()
    for dataset in ("kvasir", "etis"):
        folder = ROOT / config["data_root"] / config["datasets"][dataset]["images"]
        yield from image_files(folder)
    for center in E.SITES:
        yield from image_files(POLYPGEN / f"data_{center}" / f"images_{center}")
    for site in ("CVC-ClinicDB", "CVC-ColonDB"):
        yield from image_files(CVC_DATA / site / "images")


def frame_number(path):
    return int(re.search(r"\d+$", path.stem).group())


def sample_frames():
    for release_type in ("positive", "negativeOnly"):
        for seq in sorted((TARGET / release_type).iterdir()):
            if not seq.is_dir():
                continue
            folder = seq / f"images_{seq.name}" if release_type == "positive" else seq
            frames = sorted(image_files(folder), key=lambda path: (frame_number(path), path.name))
            indices = np.linspace(0, len(frames) - 1, min(len(frames), FRAMES_PER_SEQUENCE), dtype=int)
            for index in indices:
                image = frames[index]
                mask = seq / f"masks_{seq.name}" / f"{image.stem}_mask.jpg"
                has_mask = release_type == "positive"
                if has_mask and not mask.is_file():
                    raise FileNotFoundError(mask)
                with Image.open(image) as sample:
                    width, height = sample.size
                yield {
                    "filename": f"{seq.name}/{image.stem}",
                    "sequence": seq.name, "release_type": release_type, "release_frames": len(frames),
                    "image": str(image.relative_to(ROOT)), "mask": str(mask.relative_to(ROOT)) if has_mask else "",
                    "width": width, "height": height, "numbered_frame": frame_number(image),
                }


def overlaps_in(record, candidates):
    digest, key, rgb = record
    image = rgb.astype(np.int16)
    for path, (other_digest, other_key, other) in candidates:
        exact = digest == other_digest
        distance = (key ^ other_key).bit_count()
        if not exact and distance > 4:
            continue
        error = float(np.abs(image - other).mean() / 255)
        if exact or error <= .02:
            yield path, exact, distance, error


def prepare():
    if MANIFEST.is_file():
        return
    previous = [(str(path.relative_to(ROOT)), fingerprint(path)) for path in development_images()]
    print(f"Fingerprinted {len(previous)} development and source images", flush=True)
    kept, seen, excluded, overlap = [], [], [], []
    groups = {}
    for row in sample_frames():
        filename, sequence = row["filename"], row["sequence"]
        signature = fingerprint(ROOT / row["image"])
        matches = list(overlaps_in(signature, previous))
        if matches:
            excluded.append(filename)
            overlap.extend((filename, path, exact, distance, error, "excluded_development_overlap")
                           for path, exact, distance, error in matches)
            continue
        groups.setdefault(sequence, sequence)
        for found, exact, distance, error in overlaps_in(signature, seen):
            other_seq = found.split("/", 1)[0]
            old, new = groups[other_seq], groups[sequence]
            if old != new:
                groups = {seq: new if group == old else group for seq, group in groups.items()}
                overlap.append((filename, found, exact, distance, error, "combined_sequence_groups"))
        seen.append((filename, signature))
        kept.append({**row, "image_sha256": signature[0]})
    frame = pd.DataFrame(kept)
    if frame.filename.duplicated().any():
        raise ValueError("Sequence manifest has duplicate frame IDs")
    frame["group"] = frame.sequence.map(groups)
    splitter = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=42)
    for fold, (_, test) in enumerate(splitter.split(frame, frame.release_type, frame.group)):
        frame.loc[test, "fold"] = fold
    frame["fold"] = frame.fold.astype(int)
    write_csv(pd.DataFrame(overlap, columns=["filename", "reference", "exact", "phash_distance",
                                            "rgb_mae", "action"]), OUT / "overlap_audit.csv")
    inventory = {"prior_images": len(previous), "sampled": len(kept)+len(excluded), "excluded": len(excluded),
                 "frames": len(frame), "release_sequences": frame.sequence.nunique(),
                 "groups": frame.group.nunique(), "folds": frame.groupby("fold").size().to_dict(),
                 "release_types": frame.release_type.value_counts().to_dict()}
    E.write_json(OUT / "provenance.json", inventory)
    write_csv(frame, MANIFEST)
    print(inventory, flush=True)


def manifest():
    rows = read(MANIFEST).fillna({"mask": ""})
    if set(rows.fold) != set(E.FOLD_IDS) or rows.groupby("group").fold.nunique().max() != 1:
        raise ValueError("Invalid validation fold manifest")
    return rows


def manifest_digest():
    return hashlib.sha256(MANIFEST.read_bytes()).hexdigest()


def cache_path(fold, view):
    return DATA / f"fold{fold}_{view}.npy"


@torch.inference_mode()
def encode_whole(rows, fold, device):
    model = load_backbone(device).half()
    paths = [ROOT / path for path in rows.image]
    for view, size in (("448", 448), ("672", 672), ("672_flip", 672)):
        path = cache_path(fold, view)
        if path.is_file():
            continue
        transform = build_transform(size)
        temporary = path.with_suffix(".tmp.npy")
        grid = size // 14
        target = np.lib.format.open_memmap(temporary, mode="w+", dtype=np.float16,
                                           shape=(len(rows), grid**2, 384))
        for start in range(0, len(paths), 12):
            batch = torch.stack([transform(view_image(item, view, 0)) for item in paths[start:start+12]])
            batch = batch.to(device, dtype=torch.float16)
            target[start:start+len(batch)] = model.forward_features(batch)["x_norm_patchtokens"].cpu().numpy()
        target.flush()
        temporary.replace(path)
        print(f"Encoded fold {fold} {view} on {len(rows)} frames", flush=True)


def encode(fold, device):
    rows = manifest().query("fold == @fold")
    DATA.mkdir(parents=True, exist_ok=True)
    marker = DATA / f"fold{fold}.json"
    identity = manifest_digest()
    if marker.exists():
        if json.loads(marker.read_text())["manifest_sha256"] != identity:
            raise ValueError("Validation manifest changed after feature extraction")
        return
    path = cache_path(fold, GEOMETRY)
    if not path.exists():
        temporary = path.with_suffix(".tmp.npy")
        target = np.lib.format.open_memmap(temporary, mode="w+", dtype=np.float16,
                                           shape=(len(rows), 9, LO_GRID**2, 384))
        paths = [ROOT / path for path in rows.image]
        elapsed, _ = encode_crops(paths, (GEOMETRY,), {GEOMETRY: target}, device, 16)
        target.flush()
        temporary.replace(path)
        print(f"Encoded fold {fold} {9*len(rows)} crops in {elapsed:.2f}s", flush=True)
    encode_whole(rows, fold, device)
    E.write_json(marker, {"manifest_sha256": identity, "frames": len(rows), "crop_passes": 9*len(rows)})


def cropped_maps(model, tokens, device):
    maps = np.empty((len(tokens), SIZE, SIZE), dtype=bool)
    for start in range(0, len(tokens), 16):
        cropped = predict_crops(model, tokens[start:start+16], device)
        stitched, _, _ = aggregate_crops(cropped, GEOMETRY)
        maps[start:start+len(cropped)] = stitched[AGGREGATORS.index("max")] >= .5
    return maps


def fitting_masks(seed, anchor, peer, high, fold, device):
    tokens = np.load(cache_path(fold, "448"), mmap_mode="r")
    whole = predict(anchor, tokens, LO_GRID, device)
    primary = whole >= .5
    twin = predict(peer, tokens, LO_GRID, device) >= .5
    weights = np.where(primary == twin, 1., .1).astype(np.float32)
    local = cropped_maps(anchor, np.load(cache_path(fold, GEOMETRY), mmap_mode="r"), device)
    higher = predict(high, np.load(cache_path(fold, "672"), mmap_mode="r"), HI_GRID, device)
    mirrored = predict(high, np.load(cache_path(fold, "672_flip"), mmap_mode="r"), HI_GRID, device)
    cutoff = repair_threshold(seed)
    stable = primary | ((resize(higher) >= cutoff) & (resize(mirrored[:, :, ::-1]) >= cutoff))
    constant = np.ones_like(primary)
    return whole, {
        UNIFORM: Arm(UNIFORM, primary, constant),
        AGREEMENT: Arm(AGREEMENT, primary, weights),
        STABLE: Arm(STABLE, stable, weights, alpha=.3),
        METHOD: Arm(METHOD, local, constant),
        UNION: Arm(UNION, primary | local, constant),
    }


def fit_seed(seed, device, out=OUT):
    result = out / f"seed{seed}"
    if (result / "complete.json").exists():
        return
    identity = manifest_digest()
    for fold in E.FOLD_IDS:
        marker = json.loads((DATA / f"fold{fold}.json").read_text())
        if marker["manifest_sha256"] != identity:
            raise ValueError("Feature cache belongs to a different manifest")
    result.mkdir(parents=True, exist_ok=True)
    anchor, peer = base_models(seed, device)
    high = load_high(seed, device)
    cached = {fold: fitting_masks(seed, anchor, peer, high, fold, device) for fold in E.FOLD_IDS}
    source = cached_source()
    baseline = source_dice(predict(anchor, source[0], LO_GRID, device), source[1], source[2])
    timings = []
    for holdout in E.FOLD_IDS:
        training = [fold for fold in E.FOLD_IDS if fold != holdout]
        fitting = np.concatenate([np.load(cache_path(fold, "448"), mmap_mode="r") for fold in training],
                                 dtype=np.float32)
        held_tokens = np.load(cache_path(holdout, "448"), mmap_mode="r").astype(np.float32)
        held_predictions = {SOURCE: cached[holdout][0]}
        timings.append((seed, holdout, SOURCE, 0., baseline, baseline))
        for name in ARMS[1:]:
            examples = [cached[fold][1][name] for fold in training]
            arm = replace(examples[0], labels=np.concatenate([a.labels for a in examples]),
                          weights=np.concatenate([a.weights for a in examples]))
            torch.cuda.synchronize(device)
            began = time.perf_counter()
            student = fit(anchor, fitting, arm, seed, device)
            torch.cuda.synchronize(device)
            elapsed = time.perf_counter() - began
            held_predictions[name] = predict(student, held_tokens, LO_GRID, device)
            source_score = source_dice(predict(student, source[0], LO_GRID, device), source[1], source[2])
            timings.append((seed, holdout, name, elapsed, source_score, baseline))
            if name == METHOD:
                save_checkpoint(student, result / f"crop_only_fold{holdout}.pt", seed=seed, fold=holdout,
                                source="DINOv2 ViT-S/14 448", teacher=METHOD, manifest_sha256=identity)
        temporary = result / f"fold{holdout}.tmp.npz"
        np.savez(temporary, **held_predictions)
        temporary.replace(result / f"fold{holdout}.npz")
        print(f"Seed {seed}, held-out fold {holdout}, {len(held_tokens)} frames", flush=True)
    write_csv(pd.DataFrame(timings, columns=["seed", "fold", "variant", "train_seconds",
                                            "kvasir_dice", "kvasir_source_dice"]), result / "cost.csv")
    E.write_json(result / "complete.json", {"manifest_sha256": identity, "fits": 15, "updates": A.FT_STEPS})


def score_fold(rows, maps):
    annotated = rows["mask"].ne("").to_numpy()
    sizes = rows[["width", "height"]].to_numpy()
    full = score_probs(maps[annotated], [ROOT / path for path in rows.loc[annotated, "mask"]], sizes[annotated])
    full.index = rows.index[annotated]
    empty = ~annotated
    counts = [np.count_nonzero(A.upsample_probs(prob, int(w), int(h)) >= .5)
              for prob, (w, h) in zip(maps[empty], sizes[empty])]
    negatives = pd.DataFrame({"tp": 0, "fp": counts, "fn": 0, "is_pos": False, "gt_area_fraction": 0.},
                             index=rows.index[empty])
    frame = pd.concat([full, negatives]).reindex(rows.index)
    return from_counts(frame.assign(pixels=sizes.prod(axis=1)))


def score_seed(seed, rows, out=OUT):
    result = out / f"seed{seed}"
    if json.loads((result / "complete.json").read_text())["manifest_sha256"] != manifest_digest():
        raise ValueError("Validation outputs belong to another manifest")
    path = result / "per_image.csv"
    if path.exists():
        return
    parts = []
    for fold, held in rows.groupby("fold"):
        with np.load(result / f"fold{fold}.npz") as archive:
            for method in ARMS:
                metrics = score_fold(held, archive[method])
                parts.append(metrics.join(held[["filename", "sequence", "group", "release_type", "fold"]])
                             .assign(seed=seed, variant=method, site="PolypGen sequences", dataset="PolypGen sequences"))
    write_csv(pd.concat(parts, ignore_index=True), path)
    print(f"Scored all methods on {len(rows)} frames for seed {seed}", flush=True)


def score(seeds, out=OUT):
    rows = manifest()
    with ThreadPoolExecutor(max_workers=3) as workers:
        list(workers.map(lambda seed: score_seed(seed, rows, out), seeds))
    if set(seeds) != set(SEEDS):
        return
    paths = [out / f"seed{seed}" / "per_image.csv" for seed in SEEDS]
    frame = pd.concat([read(path) for path in paths], ignore_index=True)
    expected = len(rows)*len(SEEDS)*len(ARMS)
    if len(frame) != expected or frame.duplicated(["filename", "seed", "variant"]).any():
        raise ValueError("Incomplete validation score coverage")
    write_csv(frame, out / "per_image.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "encode", "fit", "score"))
    parser.add_argument("--fold", type=int, choices=E.FOLD_IDS)
    parser.add_argument("--seeds", type=int, choices=SEEDS, nargs="+", default=SEEDS)
    parser.add_argument("--out-dir", type=Path, default=OUT, help="destination for fit and score")
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.stage == "prepare":
        prepare()
    elif args.stage == "encode":
        if args.fold is None:
            parser.error("--fold is required for encode")
        encode(args.fold, torch.device("cuda"))
    elif args.stage == "fit":
        for seed in args.seeds:
            fit_seed(seed, torch.device("cuda"), args.out_dir)
    else:
        score(args.seeds, args.out_dir)


if __name__ == "__main__":
    main()
