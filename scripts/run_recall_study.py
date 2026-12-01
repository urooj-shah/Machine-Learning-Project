"""Evaluate frozen and fold-adapted DINOv2 decoders for the recall study."""

import argparse
from dataclasses import dataclass
import sys
import json
import time
from functools import lru_cache

import numpy as np
import pandas as pd
from PIL import Image
import torch

from scripts import run_final_confirmation as final
from scripts.cache_extension_features import read_config
from scripts.recall_metrics import OUT, from_counts, histogram_pr, probability_histogram
from scripts.run_adaptation_followup import source_validation
from scripts.run_confidence_agreement import positions_for_cache, write_csv
from scripts.run_dice_extensions import (
    A, E, HI_GRID, LO_GRID, aligned_view, base_models, fold_manifest,
    predict, resize,
)


SITES = (*E.SITES, "ETIS", *final.SITES)
PILOT = ("C4", "C5", "ETIS")
SEEDS = tuple(range(42, 47))


@dataclass
class Site:
    name: str
    dataset: str
    rows: pd.DataFrame
    masks: list
    images: list
    sizes: np.ndarray
    tokens: np.ndarray

    def view(self, view):
        if self.name in final.SITES:
            return np.load(final.cache_file(self.name, view), mmap_mode="r")
        return cached_high_view(self.dataset, view, tuple(self.rows.filename), tuple(map(tuple, self.sizes)))

    def annotate(self, table, variant, seed, indices):
        rows = self.rows.iloc[indices]
        return table.assign(dataset=self.name if self.name in (*final.SITES, "ETIS") else "PolypGen",
                            site=self.name, variant=variant, seed=seed,
                            filename=rows.filename.to_numpy(), fold=rows.fold.to_numpy(),
                            group=rows.group.to_numpy())


@lru_cache(maxsize=2)
def cached_high_view(dataset, view, names, sizes):
    return aligned_view(dataset, view, np.asarray(names), np.asarray(sizes))


@lru_cache(maxsize=1)
def cached_target_448(dataset):
    return E.feature_data(448, dataset, "filenames", "patch_tokens", "orig_sizes")


def open_site(config, site, seed):
    if site in final.SITES:
        rows = final.cases(site)
        sizes = rows[["width", "height"]].to_numpy()
        tokens = np.load(final.cache_file(site, "448"), mmap_mode="r")
        masks, images = (final.images_for(site, rows, kind) for kind in ("masks", "images"))
        return Site(site, site, rows, masks, images, sizes, tokens)
    dataset = "etis" if site == "ETIS" else f"polypgen_{site}"
    names, tokens, sizes = cached_target_448(dataset)
    manifest = fold_manifest(site, seed)
    folds = positions_for_cache(names, manifest)
    groups = manifest.set_index("filename").loc[names, "group"].to_numpy()
    rows = pd.DataFrame({"filename": names, "fold": folds, "group": groups})
    masks, images = (E.dataset_files(config, dataset, names, kind) for kind in ("masks", "images"))
    return Site(site, dataset, rows, masks, images, sizes, tokens)


def source_predictions(site, anchor, peer, high, device):
    low = predict(anchor, site.tokens, LO_GRID, device)
    twin = predict(peer, site.tokens, LO_GRID, device)
    high_map = predict(high, site.view("672"), HI_GRID, device)
    flip = predict(high, site.view("672_flip"), HI_GRID, device)
    return low, twin, high_map, resize(high_map), resize(flip[:, :, ::-1])


@lru_cache(maxsize=800)
def original_mask(path):
    return A.load_gt_mask(path).astype(bool)


def score_probs(probs, masks, sizes):
    """Match original-resolution interpolation and counts while reusing decoded masks."""
    counters = []
    for prob, path, (width, height) in zip(probs, masks, sizes):
        truth = original_mask(path)
        prediction = A.upsample_probs(prob, int(width), int(height)) >= .5
        tp = np.count_nonzero(truth & prediction)
        actual, proposed = np.count_nonzero(truth), np.count_nonzero(prediction)
        counters.append((tp, proposed - tp, actual - tp, actual > 0, actual / truth.size,
                         2 * tp / (actual + proposed) if actual + proposed else 1.))
    return pd.DataFrame(counters, columns=("tp", "fp", "fn", "is_pos", "gt_area_fraction", "dice"))


def native_masks(paths):
    return A.load_masks(paths, A.MASK_448).astype(bool)


def consider_qualitative(site, variant, seed, indices, maps):
    if seed != 42 or site.name not in PILOT:
        return
    cases = pd.read_csv(OUT.parent / "18_final/qualitative_cases.csv", dtype={"filename": str})
    names = set(cases.loc[cases.site == site.name, "filename"])
    for i, prob in zip(indices, maps):
        name = site.rows.iloc[i].filename
        if name in names:
            path = OUT / "qualitative" / site.name / name / f"{variant}.png"
            path.parent.mkdir(parents=True, exist_ok=True)
            width, height = site.sizes[i]
            mask = A.upsample_probs(prob, int(width), int(height)) >= .5
            Image.fromarray(mask.astype(np.uint8)*255).save(path)


def scoring(site, variant, seed, indices, native, maps, *, boundary=False):
    masks = [site.masks[i] for i in indices]
    sizes = site.sizes[indices]
    native_probs = maps if maps.shape[1] == A.MASK_448 else resize(maps)
    hist = np.stack([probability_histogram(prob, truth) for prob, truth in zip(native_probs, native)])
    scores = from_counts(score_probs(maps, masks, sizes).assign(pixels=np.prod(sizes, axis=1)))
    aps = [histogram_pr(image_hist)[2] for image_hist in hist]
    scores = site.annotate(scores.assign(ap_native=aps), variant, seed, indices)
    if boundary:
        from scripts.recall_training import boundary_f1
        scores["boundary_f1_native"] = [boundary_f1(prob >= .5, truth) for prob, truth in zip(native_probs, native)]
    consider_qualitative(site, variant, seed, indices, maps)
    return scores, hist.sum(axis=0)


def count(values):
    return np.count_nonzero(values, axis=(1, 2))


def decoder_audit(site, seed, native, maps, threshold):
    low, twin, high, scaled, flipped = maps
    a, b = low >= .5, twin >= .5
    same = a == b
    added = ~a & (scaled >= threshold) & (flipped >= threshold)
    n = count(native)
    result = {"native_gt_fg": n, "native_pseudo_fg": count(a),
              "native_highres_tp": count((scaled >= .5) & native),
              "added_tp": count(added & native), "added_fp": count(added & ~native),
              "native_trusted_fg": count(same & a), "native_trusted_tp": count(same & a & native)}
    for name, selector in (("fg", native), ("bg", ~native)):
        error_a, error_b = a != native, b != native
        result.update({f"{name}_both_correct": count(selector & ~error_a & ~error_b),
                       f"{name}_both_wrong": count(selector & error_a & error_b),
                       f"{name}_anchor_wrong_only": count(selector & error_a & ~error_b),
                       f"{name}_peer_wrong_only": count(selector & ~error_a & error_b)})
    originals = {key: score_probs(prob, site.masks, site.sizes) for key, prob in
                 (("anchor", low), ("peer", twin), ("high", high))}
    for key, scores in originals.items():
        result[f"{key}_tp_orig"] = scores.tp
    originals["anchor"]["native_has_gt"] = n > 0
    return site.annotate(originals["anchor"].assign(**result), "frozen_decoder_audit", seed, np.arange(len(a)))


def repair_threshold(seed):
    path = final.EXT / "checkpoints" / f"repair_threshold_seed{seed}.json"
    return json.loads(path.read_text())["threshold"]


def write_stage(folder, rows, hist):
    write_csv(pd.concat(rows, ignore_index=True), folder / "per_image.csv")
    np.savez_compressed(folder / "pr_histograms.npz", **hist)


def frozen(config, site, seed, device, folder):
    anchor, peer = base_models(seed, device)
    high = final.load_high(seed, device)
    native = native_masks(site.masks)
    maps = source_predictions(site, anchor, peer, high, device)
    low, _, high_maps, up, _ = maps
    rows, hist = [], {}
    for variant, probs in (("source_448", low), ("resolution_average", (low + up)/2),
                          ("highres_source", high_maps)):
        score, hist[variant] = scoring(site, variant, seed, np.arange(len(low)), native, probs)
        rows.append(score)
    write_csv(decoder_audit(site, seed, native, maps, repair_threshold(seed)), folder / "decoder_audit.csv")
    write_stage(folder, rows, hist)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("frozen", "diagnostic", "tversky", "repair", "coverage",
                                         "retention", "retention_repair", "repeat", "replay", "boundary", "lora_tversky"))
    parser.add_argument("--sites", nargs="+", choices=SITES, default=PILOT)
    parser.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=[42])
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    torch.set_num_threads(2)
    device = torch.device(args.device)
    config = read_config()
    for name in args.sites:
        for seed in args.seeds:
            folder = OUT / args.stage / name / f"seed{seed}"
            if all((folder / path).exists() for path in ("per_image.csv", "pr_histograms.npz", "complete.json")):
                continue
            folder.mkdir(parents=True, exist_ok=True)
            started = time.perf_counter()
            site = open_site(config, name, seed)
            if args.stage == "frozen":
                frozen(config, site, seed, device, folder)
            else:
                from scripts.recall_training import adapt_stage
                adapt_stage(args.stage, config, site, seed, device, folder)
            (folder / "complete.json").write_text(json.dumps({
                "stage": args.stage, "site": name, "seed": seed, "seconds": time.perf_counter() - started,
            }, indent=2) + "\n")
            print(f"{args.stage} {name} seed {seed} completed in {time.perf_counter()-started:.1f}s", flush=True)


if __name__ == "__main__":
    sys.modules["scripts.run_recall_study"] = sys.modules[__name__]
    main()
