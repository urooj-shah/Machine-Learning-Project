"""Check which gated foreground pixels match target masks on held-out images."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
import torch
import yaml

if __package__:
    from . import run_resolution_aware as experiment
else:
    import run_resolution_aware as experiment


def audit_site(config, site, folds, models, device):
    ablation = experiment.ablation
    dataset = f"polypgen_{site}"
    evaluated_names = folds.filename.to_numpy()
    votes = []
    for size, model in zip((448, 448, 224), models):
        if size == 448 and not votes:
            names_448, tokens_448 = experiment.feature_data(448, dataset, "filenames", "patch_tokens")
            indices_448 = pd.Index(names_448).get_indexer(evaluated_names)
            if (indices_448 < 0).any():
                raise ValueError(f"Missing 448 images for {site}")
            evaluated_448 = tokens_448[indices_448].astype(np.float32)
            del tokens_448
        if size == 224:
            names, tokens = experiment.feature_data(size, dataset, "filenames", "patch_tokens")
            indices = pd.Index(names).get_indexer(evaluated_names)
            if (indices < 0).any():
                raise ValueError(f"Missing 224 images for {site}")
            evaluated = tokens[indices].astype(np.float32)
            del tokens
        else:
            evaluated = evaluated_448
        probs = ablation.sigmoid(
            ablation.get_logits(model, evaluated, experiment.GRID[size], device=device)
        )
        if size == 224:
            probs = np.stack([ablation.upsample_probs(p, 256, 256) for p in probs])
        votes.append(probs >= 0.5)
    anchor, high, low = votes
    paths = experiment.dataset_files(config, dataset, evaluated_names, "masks")
    records = []
    for i, (name, fold, path) in enumerate(zip(evaluated_names, folds.fold, paths)):
        original = ablation.load_gt_mask(path)
        area = float(original.mean())
        category = "empty" if area == 0 else "small" if area < 0.01 else "larger"
        gt = np.asarray(Image.fromarray(original).resize((256, 256), Image.Resampling.NEAREST),
                        dtype=bool)
        upweighted = anchor[i] & high[i] & ~low[i]
        unanimous = anchor[i] & high[i] & low[i]
        records.append({
            "site": site, "fold": fold, "filename": name, "category": category,
            "boosted_pixels": int(upweighted.sum()),
            "boosted_true_foreground": int((upweighted & gt).sum()),
            "unanimous_pixels": int(unanimous.sum()),
            "unanimous_true_foreground": int((unanimous & gt).sum()),
        })
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Single-seed run directory with saved source checkpoints")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()
    settings = json.loads((args.run / "settings.json").read_text())
    if len(settings["seeds"]) != 1 or settings["smoke"]:
        parser.error("The audit requires a single-seed research run")
    device = torch.device(args.device)
    seed = settings["seeds"][0]
    checkpoint_dir = Path(settings["checkpoint_dir"]) / settings["checkpoint_signature"]
    models = []
    for size, model_seed in ((448, seed), (448, seed + 100), (224, seed)):
        weights = torch.load(checkpoint_dir / f"decoder_{size}_seed{model_seed}.pt",
                             map_location="cpu", weights_only=True)
        model = experiment.ablation.PatchDecoder().to(device).eval()
        model.load_state_dict(weights["model"])
        models.append(model)
    config = yaml.safe_load((experiment.ROOT / "configs/datasets.yaml").read_text())
    folds = pd.read_csv(args.run / "folds.csv", dtype={"filename": str})
    rows = []
    for site in settings["sites"]:
        selected = folds[folds.site.eq(site) & folds.fold.isin(settings["folds"])]
        rows.extend(audit_site(config, site, selected, models, device))
        print(f"Audited {len(selected)} held-out images at {site}", flush=True)
    table = pd.DataFrame(rows)
    table.to_csv(args.run / "gate_audit.csv", index=False)
    lines = [
        "# Foreground agreement audit", "",
        f"Source seed {seed} · inference on `{device}`.",
        "Ground truth was resized to the 256 × 256 prediction grid with nearest-neighbor sampling. "
        "The image size category uses the original mask. The audit measures where the rule fires "
        "on held-out images using the fixed source decoders.", "",
        "| Center | Image type | Images | Boosted pixels | Boosted precision | Unanimous precision |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for (site, category), group in table.groupby(["site", "category"]):
        boosted = group.boosted_pixels.sum()
        unanimous = group.unanimous_pixels.sum()
        boosted_precision = f"{group.boosted_true_foreground.sum() / boosted:.1%}" if boosted else "—"
        unanimous_precision = (f"{group.unanimous_true_foreground.sum() / unanimous:.1%}"
                               if unanimous else "—")
        lines.append(f"| {site} | {category} | {len(group)} | {boosted:,} | "
                     f"{boosted_precision} | {unanimous_precision} |")
    (args.run / "GATE_AUDIT.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
