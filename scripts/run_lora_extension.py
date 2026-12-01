"""Fit DINOv2 LoRA on Kvasir, then evaluate source-only and agreement adaptation."""

import argparse
import json

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from PIL import Image

from scripts.cache_extension_features import extract_features, load_backbone, read_config
from scripts.run_dice_extensions import (
    A, E, LO_GRID, OUT, adaptation_scores, base_models, finished, predict, save_scores,
    score_probs, target_cache,
)


RANK = 8
BLOCKS = 4
BATCH = 8
MAX_EPOCHS = 12


class LowRankQKV(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base = base
        self.down = nn.Linear(base.in_features, RANK, bias=False)
        self.up = nn.Linear(RANK, base.out_features, bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self, value):
        return self.base(value) + self.up(self.down(value))


class RGBInputs(Dataset):
    def __init__(self, paths, masks=None):
        self.paths = paths
        self.masks = masks
        self.transform = extract_features.build_transform(448)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        with Image.open(self.paths[index]) as image:
            tensor = self.transform(image.convert("RGB"))
        if self.masks is None:
            return tensor
        return tensor, self.masks[index][None]


def loader(paths, masks=None, shuffle=False, seed=42):
    return DataLoader(RGBInputs(paths, masks), batch_size=BATCH, shuffle=shuffle,
                      num_workers=4, pin_memory=True, persistent_workers=True,
                      generator=torch.Generator().manual_seed(seed))


def dense_features(backbone, images):
    return backbone.forward_features(images)["x_norm_patchtokens"]


def logits_from_tokens(decoder, tokens):
    return decoder(tokens.transpose(1, 2).reshape(len(tokens), -1, LO_GRID, LO_GRID))


def build_models(seed, device):
    torch.manual_seed(seed)
    backbone = load_backbone(device).requires_grad_(False)
    for block in backbone.blocks[-BLOCKS:]:
        block.attn.qkv = LowRankQKV(block.attn.qkv).to(device)
    decoder, peer = base_models(seed, device)
    return backbone, decoder, peer


def source_paths(config, names, kind):
    return E.dataset_files(config, "kvasir", names, kind)


def fit(config, out, seed, device, backbone, decoder, split):
    path = out / "checkpoints" / f"lora_448_seed{seed}.pt"
    params = {name: value for name, value in backbone.named_parameters() if value.requires_grad}
    if not path.is_file():
        train_images = source_paths(config, split["train"], "images")
        train_masks = A.load_masks(source_paths(config, split["train"], "masks"), A.MASK_448)
        val_images = source_paths(config, split["val"], "images")
        val_masks = A.load_masks(source_paths(config, split["val"], "masks"), A.MASK_448)
        train = loader(train_images, train_masks, shuffle=True, seed=seed)
        validate = loader(val_images, val_masks)
        optimizer = torch.optim.AdamW([
            {"params": params.values(), "lr": 1e-4},
            {"params": decoder.parameters(), "lr": 3e-4},
        ])
        best, selected = -1.0, None
        for epoch in range(1, MAX_EPOCHS + 1):
            decoder.train()
            for images, masks in train:
                images, masks = images.to(device, non_blocking=True), masks.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits = logits_from_tokens(decoder, dense_features(backbone, images))
                    loss = nn.functional.binary_cross_entropy_with_logits(logits, masks)
                    loss = loss + A.dice_loss(logits.float(), masks)
                loss.backward()
                optimizer.step()
            decoder.eval()
            total_dice = 0.0
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                for images, masks in validate:
                    pred = logits_from_tokens(decoder, dense_features(backbone, images.to(device))) >= 0
                    masks = masks.to(device)
                    inter = (pred * masks).sum((1, 2, 3))
                    total = pred.sum((1, 2, 3)) + masks.sum((1, 2, 3))
                    total_dice += ((2 * inter + 1) / (total + 1)).sum().item()
            value = total_dice / len(val_images)
            print(f"LoRA seed {seed} epoch {epoch}/{MAX_EPOCHS}, validation Dice {value:.4f}",
                  flush=True)
            if value > best:
                best = value
                selected = {
                    "lora": {key: val.detach().cpu().clone() for key, val in params.items()},
                    "decoder": {key: val.detach().cpu().clone() for key, val in decoder.state_dict().items()},
                    "seed": seed, "epoch": epoch, "val_native_dice": value,
                }
                path.parent.mkdir(exist_ok=True, parents=True)
            if epoch == MAX_EPOCHS:
                temporary = path.with_suffix(".tmp")
                torch.save(selected, temporary)
                temporary.replace(path)
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    with torch.no_grad():
        for name, param in params.items():
            param.copy_(checkpoint["lora"][name])
    decoder.load_state_dict(checkpoint["decoder"])
    decoder.eval()
    print(f"Using LoRA seed {seed} from epoch {checkpoint['epoch']}", flush=True)


@torch.inference_mode()
def extract(paths, backbone, device):
    tokens = np.empty((len(paths), LO_GRID * LO_GRID, 384), dtype=np.float16)
    position = 0
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for images in loader(paths):
            view = dense_features(backbone, images.to(device)).half().cpu().numpy()
            tokens[position:position + len(view)] = view
            position += len(view)
    return tokens


def run(out, seed, sites, device):
    config = read_config()
    split = json.loads(A.SPLIT_PATH.read_text())
    backbone, decoder, peer = build_models(seed, device)
    fit(config, out, seed, device, backbone, decoder, split)
    val_images = source_paths(config, split["val"], "images")
    val_masks = source_paths(config, split["val"], "masks")
    val_tokens = extract(val_images, backbone, device).astype(np.float32)
    names, sizes = E.feature_data(448, "kvasir", "filenames", "orig_sizes")
    lookup = {name: index for index, name in enumerate(names)}
    val_sizes = sizes[[lookup[name] for name in split["val"]]]
    source = (val_tokens, val_masks, val_sizes)
    source_dice = float(E.score(decoder, *source, device).dice.mean())
    for site in sites:
        if all(finished(out, seed, site, variant) for variant in ("lora_source", "lora_agreement")):
            continue
        dataset, names, original, sizes, folds = target_cache(site, seed)
        images = E.dataset_files(config, dataset, names, "images")
        masks = E.dataset_files(config, dataset, names, "masks")
        tokens = extract(images, backbone, device)
        probability = predict(decoder, tokens, LO_GRID, device)
        labels = probability >= 0.5
        weights = E.agreement_weights(labels, predict(peer, original, LO_GRID, device) >= 0.5)
        save_scores(score_probs(probability, masks, sizes), out, "lora_source", seed, site, names,
                    folds, kvasir_dice=source_dice)
        scores = adaptation_scores(decoder, tokens, labels, weights, folds, masks, sizes, source,
                                   seed, device)
        save_scores(scores, out, "lora_agreement", seed, site, names, folds)
        print(f"Completed LoRA seed {seed} {site}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sites", nargs="+", default=[*E.SITES, "ETIS"], choices=(*E.SITES, "ETIS"))
    parser.add_argument("--seed", type=int, default=42, choices=A.SEEDS)
    parser.add_argument("--out-dir", type=type(OUT), default=OUT)
    args = parser.parse_args()
    run(args.out_dir, args.seed, args.sites, torch.device("cuda"))


if __name__ == "__main__":
    main()
