"""Evaluate a binary decoder port of RPANet's CCPL and region contrastive losses."""

import argparse
import copy
import math

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from scripts.cache_extension_features import read_config
from scripts.run_adaptation_followup import source_validation
from scripts.run_dice_extensions import A, E, LO_GRID, OUT, base_models, finished, save_scores, target_cache


BANK_SIZE = 256
METHOD = "rpanet_port"


def ccpl(current, previous):
    # Express the binary logit z as the equivalent two logits [-z/2, z/2].
    norm = ((current.square() + previous.square()) / 2).sqrt().clamp_min(1e-6)
    return ((current / norm).sigmoid() + (previous / norm).sigmoid()) / 2


def regions(features, probabilities):
    probs = F.interpolate(probabilities, size=features.shape[-2:], mode="bilinear", align_corners=False)
    probs = probs.clamp(1e-6, 1 - 1e-6)
    foreground = probs >= 0.5
    membership = torch.cat((~foreground, foreground), dim=1).flatten(2).float()
    certainty = (1 + (probs * probs.log() + (1 - probs) * (1 - probs).log()) / math.log(2))
    weights = membership * certainty.flatten(2)
    areas = membership.sum(dim=-1)
    centroids = weights @ features.flatten(2).transpose(1, 2) / areas.clamp_min(1).unsqueeze(2)
    labels = torch.arange(2, device=features.device).expand(len(features), -1)
    present = areas > 0
    return F.normalize(centroids[present], dim=-1), labels[present]


def region_loss(centroids, labels, bank, bank_labels):
    similarities = centroids @ bank.T / 0.1
    loss = similarities.sum() * 0
    for label in (0, 1):
        candidates = similarities[labels == label]
        positive = candidates[:, bank_labels == label]
        negative = candidates[:, bank_labels != label]
        if positive.numel() and negative.numel():
            loss = loss + F.softplus(negative.logsumexp(1, keepdim=True) - positive).mean()
    return loss


def adapt(anchor, tokens, seed, device):
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    model = copy.deepcopy(anchor)
    previous = torch.from_numpy(A.get_logits(anchor, tokens, LO_GRID, device=device))
    inputs = torch.from_numpy(tokens).reshape(-1, LO_GRID, LO_GRID, 384).permute(0, 3, 1, 2)
    optimizer = torch.optim.SGD(model.parameters(), lr=2.5e-4, momentum=0.9)
    bank = torch.empty((0, 64), device=device)
    bank_labels = torch.empty(0, dtype=torch.long, device=device)
    model.train()
    step = 0
    while step < A.FT_STEPS:
        for indices in torch.randperm(len(inputs), generator=generator).split(4):
            if step == A.FT_STEPS:
                break
            features = model.up2(model.up1(inputs[indices].contiguous().to(device)))
            logits = model.head(model.up3(features))
            with torch.no_grad():
                soft = ccpl(logits.detach(), previous[indices, None].to(device))
                previous[indices] = logits.detach().cpu()[:, 0]
            centroids, labels = regions(features, soft)
            loss = F.binary_cross_entropy_with_logits(logits, soft)
            loss = loss + region_loss(centroids, labels, bank, bank_labels)
            for group in optimizer.param_groups:
                group["lr"] = 2.5e-4 * (1 - step / A.FT_STEPS) ** 0.9
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            bank = torch.cat((bank, centroids.detach()))[-BANK_SIZE:]
            bank_labels = torch.cat((bank_labels, labels))[-BANK_SIZE:]
            step += 1
    return model.eval()


def run(seed, sites):
    device = torch.device("cuda")
    config = read_config()
    anchor, _ = base_models(seed, device)
    source = source_validation(config)
    for site in sites:
        if finished(OUT, seed, site, METHOD):
            continue
        dataset, names, tokens, sizes, fold_ids = target_cache(site, seed)
        masks = E.dataset_files(config, dataset, names, "masks")
        rows = []
        for fold in E.FOLD_IDS:
            held = np.flatnonzero(fold_ids == fold)
            model = adapt(anchor, tokens[fold_ids != fold].astype(np.float32), seed, device)
            score = E.score(model, tokens[held].astype(np.float32), [masks[i] for i in held],
                            sizes[held], device)
            score.index = held
            score["kvasir_dice"] = float(E.score(model, *source, device).dice.mean())
            rows.append(score)
        save_scores(pd.concat(rows).sort_index(), OUT, METHOD, seed, site, names, fold_ids)
        print(f"Completed RPANet loss port seed {seed} {site}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42, choices=A.SEEDS)
    parser.add_argument("--sites", nargs="+", default=[*E.SITES, "ETIS"], choices=(*E.SITES, "ETIS"))
    args = parser.parse_args()
    run(args.seed, args.sites)


if __name__ == "__main__":
    main()
