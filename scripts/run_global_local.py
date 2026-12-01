"""Stagewise global-local evaluation on existing grouped polyp datasets."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch

from scripts.cache_extension_features import read_config
from scripts.global_local_views import AGGREGATORS, GEOMETRIES, SIZE, aggregate_crops, encode_crops, predict_crops
from scripts.recall_metrics import from_counts, summarize
from scripts.run_confidence_agreement import write_csv
from scripts.run_dice_extensions import A, E, LO_GRID, base_models, predict
from scripts.run_recall_study import PILOT, SEEDS, SITES, Site, native_masks, open_site, repair_threshold, score_probs


ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs/20_global_local"
CACHE = ROOT / "data/global_local"
SOURCE_VAL = "Kvasir-val"
SOURCE_TRAIN = "Kvasir-train"


def source_site(config, partition):
    split = json.loads(A.SPLIT_PATH.read_text())
    names, tokens, sizes = E.feature_data(448, "kvasir", "filenames", "patch_tokens", "orig_sizes")
    role = "val" if partition == SOURCE_VAL else "train"
    ids = pd.Index(names).get_indexer(split[role])
    if (ids < 0).any():
        raise ValueError("Missing Kvasir split entries")
    selected = names[ids]
    rows = pd.DataFrame({"filename": selected, "fold": role, "group": selected})
    masks, images = (E.dataset_files(config, "kvasir", selected, key) for key in ("masks", "images"))
    return Site(partition, "kvasir", rows, masks, images, sizes[ids], tokens[ids].astype(np.float32))


def get_site(config, site, seed):
    return source_site(config, site) if site in (SOURCE_TRAIN, SOURCE_VAL) else open_site(config, site, seed)


def cache_features(site, geometries, device, batch_size):
    directory = CACHE / site.name
    directory.mkdir(parents=True, exist_ok=True)
    names = site.rows.filename.tolist()
    manifest = directory / "manifest.json"
    expected = {"filenames": names, "size": site.sizes.tolist(), "geometry": {k: list(v) for k, v in GEOMETRIES.items()}}
    if manifest.exists() and json.loads(manifest.read_text()) != expected:
        raise ValueError(f"Crop cache alignment changed for {site.name}")
    missing = [name for name in geometries if not (directory/f"{name}.npy").is_file()]
    if missing:
        temporary = {}
        for key in missing:
            n = GEOMETRIES[key][0]**2
            path = directory / f"{key}.partial.npy"
            temporary[key] = np.lib.format.open_memmap(path, mode="w+", dtype=np.float16,
                                                       shape=(len(names), n, LO_GRID**2, 384))
        seconds, memory = encode_crops(site.images, missing, temporary, device, batch_size)
        for key, table in temporary.items():
            table.flush()
            (directory/f"{key}.partial.npy").replace(directory/f"{key}.npy")
        E.write_json(directory/f"features_{'_'.join(missing)}.json", {
            "site": site.name, "images": len(names), "geometries": missing,
            "encoder_passes": len(names)*sum(GEOMETRIES[key][0]**2 for key in missing),
            "encoder_wall_seconds": seconds, "peak_cuda_mib": memory/2**20,
        })
    if not manifest.exists():
        E.write_json(manifest, expected)
    return {key: np.load(directory/f"{key}.npy", mmap_mode="r") for key in geometries}


def archive_views(site, seed, model, device):
    path = ROOT / "data/recall" / f"frozen_probs_{site.name}_seed{seed}.npy"
    if path.is_file():
        maps = np.load(path, mmap_mode="r")
        if maps.shape != (4, len(site.rows), SIZE, SIZE):
            raise ValueError("Archived probability cache shape mismatch")
        return maps
    if site.name in (SOURCE_TRAIN, SOURCE_VAL):
        return predict(model, site.tokens, LO_GRID, device), None, None, None
    raise FileNotFoundError(f"Required archived probability cache is absent: {path}")


def teacher_path(site, seed, teacher, geometry):
    return CACHE / site.name / f"{teacher}_{geometry}_seed{seed}.npz"


def predictions_for(site, seed, teacher, features, model, device):
    timings = []
    for geometry, data in features.items():
        path = teacher_path(site, seed, teacher, geometry)
        if path.exists():
            continue
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        start = time.perf_counter()
        cropped = predict_crops(model, data, device)
        torch.cuda.synchronize(device)
        decoder_sec = time.perf_counter() - start
        peak = torch.cuda.max_memory_allocated(device)
        blended, votes, coverage = aggregate_crops(cropped, geometry)
        stitching = time.perf_counter() - start - decoder_sec
        temp = path.with_suffix(".partial.npz")
        np.savez(temp, predictions=blended, votes=votes, coverage=coverage)
        temp.replace(path)
        timings.append({"site": site.name, "teacher": teacher, "seed": seed, "geometry": geometry,
                        "images": len(site.rows), "crop_passes_per_image": len(data[0]),
                        "decoder_wall_seconds": decoder_sec, "stitch_wall_seconds": stitching,
                        "decoder_peak_cuda_mib": peak/2**20})
    return timings


def count(mask):
    return np.count_nonzero(mask, axis=(1, 2))


def evaluate(site, seed, name, maps):
    sizes = site.sizes
    rows = from_counts(score_probs(maps, site.masks, sizes).assign(pixels=np.prod(sizes, axis=1)))
    result = site.annotate(rows, name, seed, np.arange(len(maps)))
    return result.assign(dataset="Kvasir" if site.name == SOURCE_VAL else result.dataset)


def audit_additions(site, seed, name, global_map, local, truth):
    gl, lo = global_map >= .5, local >= .5
    added = lo & ~gl
    first_err, second_err = gl != truth, lo != truth
    data = {
        "true_added": count(added & truth), "false_added": count(added & ~truth),
        "missed_fg": count(~gl & truth), "gt_fg": count(truth),
        "new_fp_negative": count(added & ~truth),
    }
    for key, conditioned in (("fg", truth), ("bg", ~truth)):
        data[f"{key}_shared_error"] = count(conditioned & first_err & second_err)
        data[f"{key}_global_only"] = count(conditioned & first_err & ~second_err)
        data[f"{key}_local_only"] = count(conditioned & ~first_err & second_err)
        data[f"{key}_shared_correct"] = count(conditioned & ~first_err & ~second_err)
    return site.annotate(pd.DataFrame(data), name, seed, np.arange(len(truth)))


def feasibility(config, site, seed, geometries, device, batch_size, teacher="original"):
    folder = OUT / "feasibility" / teacher / site.name / f"seed{seed}"
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "complete.json").exists():
        return
    anchor, _ = base_models(seed, device)
    model = anchor
    if teacher == "crop_aware":
        from scripts.global_local_training import load_crop_teacher
        model = load_crop_teacher(seed, device)
    features = cache_features(site, geometries, device, batch_size)
    costs = predictions_for(site, seed, teacher, features, model, device)
    low, _, high, flipped = archive_views(site, seed, anchor, device)
    native = native_masks(site.masks)
    base = evaluate(site, seed, "global448", low)
    scores = [base]
    audits = []
    if high is not None:
        threshold = repair_threshold(seed)
        stable = np.minimum(high, flipped) >= threshold
        addition = (low >= .5) | stable
        scores.extend([evaluate(site, seed, "global672_resized", high),
                       evaluate(site, seed, "whole_frame_average", (low + high)/2),
                       evaluate(site, seed, "whole_frame_repair_mask", addition.astype(np.float32))])
        audits.append(audit_additions(site, seed, "whole_frame_repair", low, stable, native))
    for geometry in geometries:
        with np.load(teacher_path(site, seed, teacher, geometry)) as cache:
            blends = cache["predictions"]
        for name, maps in zip(AGGREGATORS, blends):
            method = f"{geometry}_{name}"
            scores.append(evaluate(site, seed, method, maps))
            union = (maps >= .5) | (low >= .5)
            scores.append(evaluate(site, seed, method+"_union", union.astype(np.float32)))
            observed = audit_additions(site, seed, method, low, maps, native)
            audits.append(observed)
    results = pd.concat(scores, ignore_index=True)
    audit = pd.concat(audits, ignore_index=True).merge(
        base[["filename", "tp", "is_pos", "gt_area_fraction", "localized_iou10"]], on="filename",
        validate="many_to_one",
    ).rename(columns={"tp": "global_tp", "localized_iou10": "global_localization"})
    write_csv(results, folder / "per_image.csv")
    write_csv(audit, folder / "additions.csv")
    if costs:
        write_csv(pd.DataFrame(costs), folder/"cost.csv")
    write_csv(summarize(results, True), folder/"summary.csv")
    write_csv(summarize(results, True, True), folder/"by_size.csv")
    E.write_json(folder / "complete.json", {"site": site.name, "seed": seed, "teacher": teacher,
                                           "geometries": geometries, "images": len(base)})
    print(f"Feasibility {teacher} {site.name} seed {seed}: {len(base)} images", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("feasibility", "cache", "crop-train", "verify", "verify-prototype", "adapt", "gentle", "repeat"))
    parser.add_argument("--sites", nargs="+", default=list(PILOT), choices=(SOURCE_VAL, SOURCE_TRAIN, *SITES))
    parser.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=[42])
    parser.add_argument("--geometries", nargs="+", default=list(GEOMETRIES), choices=GEOMETRIES)
    parser.add_argument("--teacher", choices=("original", "crop_aware"), default="original")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()
    torch.set_num_threads(2)
    device = torch.device(args.device)
    config = read_config()
    if args.stage == "crop-train":
        from scripts.global_local_training import fit_crop_teacher
        fit_crop_teacher(config, args.seeds[0], args.geometries[0], device, args.batch_size)
        return
    for name in args.sites:
        for seed in args.seeds:
            site = get_site(config, name, seed)
            if args.stage == "feasibility":
                feasibility(config, site, seed, args.geometries, device, args.batch_size, args.teacher)
            elif args.stage == "cache":
                cache_features(site, args.geometries, device, args.batch_size)
            else:
                from scripts.global_local_training import run_student_stage
                run_student_stage(args.stage, config, site, seed, device, args.batch_size)


if __name__ == "__main__":
    import sys
    sys.modules["scripts.run_global_local"] = sys.modules[__name__]
    main()
