"""Compare matched supervised Kvasir continuation with and without a boundary term."""

import argparse
import json
import time

import numpy as np
import pandas as pd
import torch

from scripts.recall_training import A, E, LO_GRID, OUT, Arm, base_models, fit, predict, write_csv
from scripts.run_recall_study import PILOT, Site, native_masks, open_site, read_config, scoring
from scripts.recall_metrics import summarize


def run(seed, device):
    folder = OUT / "source_boundary" / f"seed{seed}"
    if (folder / "per_image.csv").exists():
        return
    folder.mkdir(parents=True, exist_ok=True)
    config = read_config()
    split = json.loads(A.SPLIT_PATH.read_text())
    train, labels, tokens, actual, masks, sizes = E.source_data(config, 448, split, False)
    source, _ = base_models(seed, device)
    names = split["val"]
    rows = pd.DataFrame({"filename": names, "fold": "Kvasir validation", "group": names})
    site = Site("Kvasir", "Kvasir", rows, masks, [], sizes, tokens)
    scores, costs, hist = [], [], {}
    models = {}
    for mode in ("archived_checkpoint", "source_continuation_dice", "source_continuation_boundary"):
        model = source
        sec = 0.
        peak = np.nan
        if mode != "archived_checkpoint":
            torch.cuda.reset_peak_memory_stats(device)
            started = time.perf_counter()
            arm = Arm(mode, labels, np.ones_like(labels), boundary="all" if mode.endswith("boundary") else "")
            model = fit(source, train, arm, seed, device)
            torch.cuda.synchronize(device)
            sec = time.perf_counter() - started
            peak = torch.cuda.max_memory_allocated(device)
        models[mode] = model
        prob = predict(model, tokens, LO_GRID, device)
        report, hist[mode] = scoring(site, mode, seed, np.arange(len(tokens)), actual.astype(bool), prob,
                                      boundary=True)
        scores.append(report.assign(dataset="Kvasir"))
        costs.append({"variant": mode, "seed": seed, "train_seconds": sec, "peak_cuda_allocated_bytes": peak,
                      "trainable_decoder_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad)})
        print(f"Kvasir {mode} {sec:.2f}s", flush=True)
    target_scores = []
    for name in PILOT:
        target = open_site(config, name, seed)
        truth = native_masks(target.masks)
        for mode, model in models.items():
            maps = predict(model, target.tokens, LO_GRID, device)
            result, _ = scoring(target, mode, seed, np.arange(len(maps)), truth, maps, boundary=True)
            target_scores.append(result)
        print(f"Source continuation variants assessed on {name}", flush=True)
    target_scores = pd.concat(target_scores, ignore_index=True)
    write_csv(target_scores, folder/"target_per_image.csv")
    write_csv(summarize(target_scores, True), folder/"target_by_center.csv")
    write_csv(pd.DataFrame(costs), folder / "cost.csv")
    np.savez_compressed(folder/"pr_histograms.npz", **hist)
    write_csv(pd.concat(scores, ignore_index=True), folder / "per_image.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", default=42, type=int)
    args = parser.parse_args()
    torch.set_num_threads(2)
    run(args.seed, torch.device(args.device))


if __name__ == "__main__":
    main()
