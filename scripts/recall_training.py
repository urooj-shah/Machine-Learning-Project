"""Fold-isolated training interventions for the recall study."""

from copy import deepcopy
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import json
import tempfile
import time

import numpy as np
import pandas as pd
from scipy import ndimage
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from scripts import run_lora_extension as lora
from scripts.recall_boundary import boundary_geometry, directional_boundary
from scripts.run_confidence_agreement import matched_selection
from scripts.run_dice_extensions import load_view
from scripts.run_recall_study import (
    A, E, LO_GRID, OUT, base_models, count, final, native_masks, predict, repair_threshold,
    score_probs, scoring, source_predictions, source_validation, write_csv, write_stage,
)


COVERAGES = (10, 25, 50, 75, 90)
PENALTIES = (.0001, .001, .01)
ALPHAS = (.4, .3, .2)
ORIGINAL = ("uniform", "agree_448_448", "confidence", "stable_repair")


@dataclass
class Arm:
    name: str
    labels: np.ndarray
    weights: np.ndarray
    alpha: float = .5
    normalize: bool = False
    penalty: float = 0.
    boundary: str = ""
    use_lora: bool = False
    boundary_weights: np.ndarray | None = None


def weighted_tversky(logits, labels, weights, alpha):
    prob = logits.sigmoid()
    axes = (1, 2, 3)
    tp = (prob * labels * weights).sum(dim=axes)
    fp = (prob * (1 - labels) * weights).sum(dim=axes)
    fn = ((1 - prob) * labels * weights).sum(dim=axes)
    return 1 - ((tp + .5) / (tp + alpha * fp + (1 - alpha) * fn + .5)).mean()


class BoundaryDataset(A.WeightedDS):
    def __init__(self, tokens, masks, weights, boundary_weights):
        super().__init__(tokens, masks, weights, LO_GRID)
        self.distance, self.reliable = boundary_geometry(masks, boundary_weights)

    def __getitem__(self, index):
        return (*super().__getitem__(index), torch.from_numpy(self.distance[index][None]),
                torch.from_numpy(self.reliable[index][None]))


def fit(initial, tokens, arm, seed, device, *, steps=A.FT_STEPS):
    labels = arm.labels.astype(np.float32)
    weight = arm.weights.astype(np.float32)
    if arm.alpha == .5 and not (arm.normalize or arm.penalty or arm.boundary):
        return A.finetune_weighted(initial, tokens, labels, weight, LO_GRID, seed=seed, device=device, steps=steps)
    torch.manual_seed(seed)
    adapted = deepcopy(initial)
    adapted.train()
    source = tuple(p.detach() for p in initial.parameters() if p.requires_grad)
    trainable = tuple(p for p in adapted.parameters() if p.requires_grad)
    if arm.boundary:
        reliability = arm.boundary_weights
        if arm.boundary == "reliable" and reliability is None:
            reliability = weight
        dataset = BoundaryDataset(tokens, labels, weight, reliability)
    else:
        dataset = A.WeightedDS(tokens, labels, weight, LO_GRID)
    loader = DataLoader(dataset, batch_size=A.FT_BS, shuffle=True, num_workers=0)
    opt = torch.optim.Adam(trainable, lr=A.FT_LR)
    step = 0
    while step < steps:
        for batch in loader:
            if step >= steps:
                break
            x, y, w, *geometry = (values.to(device) for values in batch)
            if arm.normalize:
                w = w / w.mean().clamp_min(1e-8)
            logits = adapted(x)
            loss = F.binary_cross_entropy_with_logits(logits, y, weight=w)
            loss = loss + weighted_tversky(logits, y, w, arm.alpha)
            if arm.penalty:
                loss = loss + arm.penalty * sum((p - q).square().sum() for p, q in zip(trainable, source))
            if arm.boundary:
                loss = loss + .1 * directional_boundary(logits, *geometry)
            opt.zero_grad()
            loss.backward()
            opt.step()
            step += 1
    return adapted.eval()


def apply_repair(anchor, add, remove, mode):
    if mode == "add":
        return anchor | add
    if mode == "remove":
        return anchor & ~remove
    if mode == "bidirectional":
        return (anchor | add) & ~remove
    raise ValueError(f"Unknown repair {mode}")


def patch_similarity(tokens, foreground, background):
    """Cosine to a reliable foreground prototype minus cosine to background."""
    result = np.full(foreground.shape, -np.inf, dtype=np.float32)
    grid = LO_GRID
    for i in range(len(tokens)):
        def patch_mask(mask):
            return mask.reshape(grid, 8, grid, 8).mean(axis=(1, 3)).ravel() >= .5

        fg, bg = patch_mask(foreground[i]), patch_mask(background[i])
        if not fg.any() or not bg.any():
            continue
        x = tokens[i].astype(np.float32)
        x /= np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-6)
        positive, negative = x[fg].mean(axis=0), x[bg].mean(axis=0)
        difference = positive / np.linalg.norm(positive).clip(1e-6) - negative / np.linalg.norm(negative).clip(1e-6)
        sim = (x * difference).sum(axis=1).reshape(grid, grid)
        result[i] = A.upsample_probs(sim, A.MASK_448, A.MASK_448)
    return result


def f2_native(labels, truth):
    tp, fp, fn = (count(v) for v in (labels & truth, labels & ~truth, ~labels & truth))
    return float((5 * tp / np.maximum(5 * tp + fp + 4 * fn, 1)).mean())


def calibration(config, seed, anchor, peer, high, device, source):
    folder = OUT / "calibration"
    folder.mkdir(exist_ok=True)
    path = folder / f"kvasir_seed{seed}.json"
    if path.exists():
        return json.loads(path.read_text())
    names, high_tokens, sizes = load_view("kvasir", "672")
    val_names = json.loads(A.SPLIT_PATH.read_text())["val"]
    indices = pd.Index(names).get_indexer(val_names)
    if (indices < 0).any():
        raise ValueError("Kvasir calibration fold alignment failed")
    from scripts.run_dice_extensions import aligned_view
    def view(name):
        return aligned_view("kvasir", name, names, sizes)[indices]

    from scripts.run_recall_study import HI_GRID, resize
    tokens, masks, _ = source
    low = predict(anchor, tokens, LO_GRID, device)
    twin = predict(peer, tokens, LO_GRID, device)
    hi = resize(predict(high, high_tokens[indices], HI_GRID, device))
    flip = resize(predict(high, view("672_flip"), HI_GRID, device)[:, :, ::-1])
    gt = native_masks(masks)
    primary = low >= .5
    add = np.minimum(hi, flip) >= repair_threshold(seed)
    max_high = np.maximum(hi, flip)
    removal_scores = {str(t): f2_native(primary & ~(max_high < t), gt) for t in (.2, .35, .45)}
    remove = float(max(removal_scores, key=removal_scores.get))
    similarity = patch_similarity(tokens, add, max_high < .2)
    feature_scores = {str(t): f2_native(primary | (add & (similarity >= t)), gt) for t in (-.15, 0., .15)}
    reliability = image_reliability(primary, low, twin >= .5)
    result = {"seed": seed, "site": "Kvasir validation", "selection_metric": "mean positive native-grid F2",
              "add_threshold_original_kvasir_dice": repair_threshold(seed),
              "remove_threshold": remove, "remove_f2": removal_scores,
              "feature_threshold": float(max(feature_scores, key=feature_scores.get)), "feature_f2": feature_scores,
              "reliability_cutoffs": np.quantile(reliability[np.isfinite(reliability)], [.33, .67]).tolist()}
    with tempfile.NamedTemporaryFile(mode="w", dir=folder, suffix=".json") as temporary:
        json.dump(result, temporary, indent=2)
        temporary.flush()
        try:
            path.hardlink_to(Path(temporary.name))
        except FileExistsError:
            pass
    return result


def image_reliability(primary, probability, peer):
    size = count(primary)
    total = (primary * ((probability - .5) + .5 * peer)).sum(axis=(1, 2))
    return np.divide(total, size, out=np.full(len(size), np.nan), where=size > 0)


def ranked_indices(anchor, priority, seed):
    indices = np.flatnonzero(anchor.ravel())
    ordered = np.random.default_rng(seed).permutation(indices)
    if priority is None:
        return ordered
    order = np.argsort(-priority.ravel()[ordered].astype(np.float32), kind="stable")
    return ordered[order]


def weights_at(anchor, indices):
    weights = np.where(anchor, .1, 1.).astype(np.float32)
    weights.ravel()[indices] = 1.
    return weights


def adaptive_weights(labels, prob, peer, cutoffs, seed):
    reliability = image_reliability(labels, prob, peer)
    quotas = np.take([.25, .50, .75], np.searchsorted(cutoffs, np.nan_to_num(reliability)))
    selected = np.zeros_like(labels)
    for i, (label, score, coverage) in enumerate(zip(labels, prob, quotas)):
        ranked = ranked_indices(label, score, seed + i)
        selected[i].ravel()[ranked[:round(len(ranked) * coverage)]] = True
    return weights_at(labels, np.flatnonzero(selected)), int(selected.sum())


def boundary_f1(pred, truth, distance=2):
    if not truth.any():
        return np.nan
    if not pred.any():
        return 0.
    pred_b = pred & ~ndimage.binary_erosion(pred)
    gt_b = truth & ~ndimage.binary_erosion(truth)
    precision = (ndimage.distance_transform_edt(~gt_b)[pred_b] <= distance).mean()
    recall = (ndimage.distance_transform_edt(~pred_b)[gt_b] <= distance).mean()
    return float(2 * precision * recall / max(precision + recall, 1e-12))


def load_lora(config, site, seed, device, source):
    checkpoint = final.EXT / "checkpoints" / f"lora_448_seed{seed}.pt"
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    begin = time.perf_counter()
    backbone, head, _ = lora.build_models(seed, device)
    split = json.loads(A.SPLIT_PATH.read_text())
    lora.fit(config, final.EXT, seed, device, backbone, head, split)
    folder = OUT.parents[1] / "data/recall"
    folder.mkdir(parents=True, exist_ok=True)
    def cached(name, images):
        path = folder / f"lora_{name}_seed{seed}.npy"
        if not path.is_file():
            features = lora.extract(images, backbone, device)
            with tempfile.NamedTemporaryFile(dir=folder, suffix=".npy") as temporary:
                np.save(temporary, features)
                temporary.flush()
                # Publish via link so an overlapping invocation can reuse the completed file.
                try:
                    path.hardlink_to(Path(temporary.name))
                except FileExistsError:
                    pass
        return np.load(path, mmap_mode="r")

    tokens = cached(site.name, site.images)
    val_tokens = cached("kvasir_val", E.dataset_files(config, "kvasir", split["val"], "images"))
    torch.cuda.synchronize(device)
    return head, tokens, (val_tokens, *source[1:]), time.perf_counter() - begin


def base_arms(low, peer, scaled, flipped, seed, matches_only=False):
    primary, twin = low >= .5, peer >= .5
    agree = primary == twin
    weights = np.where(agree, 1., .1).astype(np.float32)
    choices = {"agree_448_448": Arm("agree_448_448", primary, weights)}
    if matches_only:
        return choices
    addition = (scaled >= repair_threshold(seed)) & (flipped >= repair_threshold(seed))
    matched = matched_selection(primary, agree, 2 * np.abs(low - .5))
    return {
        "uniform": Arm("uniform", primary, np.ones_like(weights)),
        **choices,
        "confidence": Arm("confidence", primary, np.where(matched, 1., .1)),
        "stable_repair": Arm("stable_repair", primary | addition, weights),
    }


def fold_arms(stage, seed, low, peer, scaled, flipped, tokens, calibration_data):
    base = base_arms(low, peer, scaled, flipped, seed, matches_only=stage in ("coverage", "retention"))
    agree = base["agree_448_448"]
    if stage == "replay":
        return list(base.values())
    if stage == "tversky":
        return [Arm(f"{name}_tv{int(alpha*10)}", arm.labels, arm.weights, alpha)
                for name, arm in base.items() for alpha in (.5, *ALPHAS)]
    if stage in ("repair", "repeat", "retention_repair"):
        from dataclasses import replace
        stable = base["stable_repair"]
        add = stable.labels & ~agree.labels
        highest = np.maximum(scaled, flipped)
        def proposal(remove_threshold):
            return apply_repair(agree.labels, add, highest < remove_threshold, "bidirectional")
        asym = proposal(calibration_data["remove_threshold"])
        symmetric_cutoff = 1 - repair_threshold(seed)
        if stage == "retention_repair":
            return [Arm("repair_asymmetric_tv3", asym, agree.weights, .3),
                    Arm("repair_asymmetric_tv3_l2sp_0.01", asym, agree.weights, .3, penalty=.01)]
        if stage == "repeat":
            return [replace(agree, name="agree_448_448_tv3", alpha=.3),
                    replace(stable, name="stable_repair_tv3", alpha=.3),
                    Arm("repair_asymmetric_tv3", asym, agree.weights, .3)]
        similarity = patch_similarity(tokens, np.minimum(scaled, flipped) >= repair_threshold(seed), highest < .2)
        return [agree,
                replace(stable, name="repair_add"),
                Arm("repair_remove", apply_repair(agree.labels, add, highest < .5, "remove"), agree.weights),
                Arm("repair_bidir", proposal(symmetric_cutoff), agree.weights),
                Arm("repair_asymmetric", asym, agree.weights),
                Arm("repair_asymmetric_tv3", asym, agree.weights, .3),
                Arm("repair_feature", agree.labels | (add & (similarity >= calibration_data["feature_threshold"])),
                    agree.weights)]
    if stage == "coverage":
        requested = []
        twin = peer >= .5
        foreground_count = int(agree.labels.sum())
        for name, priority in (("confidence", low), ("agreement", twin), ("random", None)):
            order = ranked_indices(agree.labels, priority, seed)
            for fraction in COVERAGES:
                cut = round(foreground_count * fraction / 100)
                requested.append(Arm(f"coverage_{name}_{fraction}", agree.labels,
                                     weights_at(agree.labels, order[:cut]), normalize=True))
            if name == "confidence":
                weighted, retained = adaptive_weights(agree.labels, low, twin,
                                                       calibration_data["reliability_cutoffs"], seed)
                requested.append(Arm("coverage_confidence_adaptive", agree.labels, weighted, normalize=True))
                requested.append(Arm("coverage_confidence_equal_budget", agree.labels,
                                     weights_at(agree.labels, order[:retained]), normalize=True))
        return [agree, *requested]
    if stage == "retention":
        regularized = [Arm(f"agree_l2sp_{x:g}", agree.labels, agree.weights, penalty=x) for x in PENALTIES]
        return [agree, *regularized]
    if stage == "boundary":
        stable = base["stable_repair"]
        high_threshold = repair_threshold(seed)
        consistent = ((scaled >= high_threshold) == stable.labels) & ((flipped >= high_threshold) == stable.labels)
        return [agree, stable,
                Arm("agree_directional_boundary", agree.labels, agree.weights, boundary="all"),
                Arm("agree_reliable_boundary", agree.labels, agree.weights, boundary="reliable"),
                Arm("repair_reliable_boundary", stable.labels, stable.weights, boundary="reliable",
                    boundary_weights=consistent.astype(np.float32))]
    raise ValueError(f"Unknown training stage {stage}")


def record_pseudo(site, seed, fold, fitting, arm, primary, truth):
    target = arm.labels
    keep = target & (arm.weights == 1)
    add, remove = target & ~primary, primary & ~target
    rows = site.annotate(pd.DataFrame({
        "native_gt_fg": count(truth), "anchor_pseudo_fg": count(primary), "pseudo_fg": count(target),
        "pseudo_tp": count(target & truth), "retained_pseudo_fg": count(keep), "retained_tp": count(keep & truth),
        "added_true": count(add & truth), "added_false": count(add & ~truth),
        "removed_true": count(remove & truth), "removed_false": count(remove & ~truth),
    }), arm.name, seed, fitting).rename(columns={"fold": "image_fold"})
    return rows.assign(adaptation_fold=fold)


def training_predictions(site, seed, anchor, peer, high, device):
    folder = OUT.parents[1] / "data/recall"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"frozen_probs_{site.name}_seed{seed}.npy"
    if not path.is_file():
        low, twin, _, scaled, flipped = source_predictions(site, anchor, peer, high, device)
        with tempfile.NamedTemporaryFile(dir=folder, suffix=".npy") as temporary:
            np.save(temporary, np.stack((low, twin, scaled, flipped)))
            temporary.flush()
            try:
                path.hardlink_to(Path(temporary.name))
            except FileExistsError:
                pass
    return np.load(path, mmap_mode="r")


def reuse_pilot(site, seed, source_baseline, rows, costs, hist, sources):
    reused = set()
    for stage, variants in sources.items():
        folder = OUT / stage / site.name / f"seed{seed}"
        if not (folder / "complete.json").is_file():
            continue
        score = pd.read_csv(folder/"per_image.csv", dtype={"filename": str, "group": str})
        cost = pd.read_csv(folder/"cost.csv")
        with np.load(folder/"pr_histograms.npz") as histograms:
            for variant in variants:
                if variant not in histograms:
                    continue
                rows.append(score[score.variant.eq(variant)].assign(kvasir_source_dice=source_baseline))
                costs.extend(cost[cost.variant.eq(variant)].assign(
                    kvasir_source_dice=source_baseline, reused_from=stage).to_dict("records"))
                hist[variant] = histograms[variant]
                reused.add(variant)
    return reused


def adapt_stage(stage, config, site, seed, device, folder):
    anchor, peer = base_models(seed, device)
    source = cached_source()
    fold_ids = site.rows.fold.to_numpy()
    rows, costs, pseudo, hist = [], [], [], {}
    if stage != "diagnostic":
        native = native_masks(site.masks)
    if stage not in ("diagnostic", "lora_tversky"):
        high = final.load_high(seed, device)
        low, twin, scaled, flipped = training_predictions(site, seed, anchor, peer, high, device)
        fit_calibration = {}
        if stage in ("repair", "coverage"):
            fit_calibration = calibration(config, seed, anchor, peer, high, device, source)
        if stage in ("repeat", "retention_repair"):
            fit_calibration = json.loads((OUT/"calibration/kvasir_seed42.json").read_text())
    if stage in ("replay", "lora_tversky"):
        lora_head, lora_tokens, lora_source, lora_seconds = load_lora(config, site, seed, device, source)
        lora_labels = predict(lora_head, lora_tokens, LO_GRID, device) >= .5
    if stage == "lora_tversky":
        twin = predict(peer, site.tokens, LO_GRID, device)
    metrics_only = stage in ("repair", "coverage")
    source_baseline = (source_dice(predict(anchor, source[0], LO_GRID, device), source[1], source[2])
                       if stage in ("retention", "repeat", "retention_repair") else np.nan)
    previous = {"repair": ("repair_asymmetric_tv3",)}
    if stage == "repeat":
        previous["tversky"] = ("agree_448_448_tv3", "stable_repair_tv3")
    reused = (reuse_pilot(site, seed, source_baseline, rows, costs, hist, previous)
              if stage in ("repeat", "retention_repair") else set())
    for fold in E.FOLD_IDS:
        fitting, heldout = np.flatnonzero(fold_ids != fold), np.flatnonzero(fold_ids == fold)
        tokens = site.tokens[fitting].astype(np.float32)
        if stage == "diagnostic":
            fit_truth = native_masks([site.masks[i] for i in fitting])
            test_truth = native_masks([site.masks[i] for i in heldout])
            arms = [Arm("target_supervised", fit_truth, np.ones_like(fit_truth))]
        elif stage == "lora_tversky":
            test_truth = native[heldout]
            labels = lora_labels[fitting]
            agreement = labels == (twin[fitting] >= .5)
            arms = [Arm(f"lora_agreement_tv{int(alpha*10)}", labels, np.where(agreement, 1., .1),
                        alpha=alpha, use_lora=True) for alpha in (.5, .3)]
        else:
            test_truth = native[heldout]
            arms = fold_arms(stage, seed, low[fitting], twin[fitting], scaled[fitting], flipped[fitting],
                             tokens, fit_calibration)
        if stage == "replay":
            agreement = lora_labels[fitting] == (twin[fitting] >= .5)
            arms.append(Arm("lora_agreement", lora_labels[fitting], np.where(agreement, 1., .1), use_lora=True))
        for arm in arms:
            if arm.name in reused:
                continue
            initial, train_tokens, all_tokens, val = anchor, tokens, site.tokens, source
            if arm.use_lora:
                initial, train_tokens, all_tokens, val = lora_head, lora_tokens[fitting].astype(np.float32), lora_tokens, lora_source
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
            start = time.perf_counter()
            adapted = fit(initial, train_tokens, arm, seed, device)
            torch.cuda.synchronize(device)
            seconds = time.perf_counter() - start
            peak = torch.cuda.max_memory_allocated(device)
            test_tokens = all_tokens[heldout].astype(np.float32, copy=False)
            begin = time.perf_counter()
            probs = predict(adapted, test_tokens, LO_GRID, device)
            torch.cuda.synchronize(device)
            eval_sec = time.perf_counter() - begin
            val_maps = predict(adapted, val[0], LO_GRID, device)
            kvasir = source_dice(val_maps, val[1], val[2])
            result, histogram = scoring(site, arm.name, seed, heldout, test_truth, probs, boundary=stage == "boundary")
            rows.append(result.assign(kvasir_dice=kvasir, kvasir_source_dice=source_baseline))
            hist[arm.name] = hist.get(arm.name, 0) + histogram
            costs.append({
                "site": site.name, "fold": fold, "seed": seed, "variant": arm.name,
                "train_seconds": seconds, "peak_cuda_allocated_bytes": peak,
                "decoder_eval_seconds": eval_sec, "eval_images": len(heldout), "adaptation_images": len(fitting),
                "trainable_decoder_parameters": sum(p.numel() for p in adapted.parameters() if p.requires_grad),
                "kvasir_dice": kvasir, "kvasir_source_dice": source_baseline, "lora_load_or_extract_seconds": lora_seconds if arm.use_lora else np.nan,
            })
            if metrics_only:
                # Evaluation only. These masks and measurements are never passed to fit().
                pseudo.append(record_pseudo(site, seed, fold, fitting, arm, low[fitting] >= .5, native[fitting]))
        print(f"{stage} {site.name} seed {seed} fold {fold} finished {len(arms)} arms", flush=True)
    write_stage(folder, rows, hist)
    write_csv(pd.DataFrame(costs), folder / "cost.csv")
    if pseudo:
        write_csv(pd.concat(pseudo, ignore_index=True), folder / "pseudo_label_metrics.csv")


@lru_cache(maxsize=1)
def cached_source():
    from scripts.cache_extension_features import read_config
    return source_validation(read_config())


def source_dice(maps, paths, sizes):
    scores = score_probs(maps, paths, sizes)
    return float(scores.dice.mean())
