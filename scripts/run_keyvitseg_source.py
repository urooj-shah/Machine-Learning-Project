"""Train the authors' frozen KeyViTSeg components on the fixed Kvasir split."""

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from PIL import Image
import torch
from torchvision import transforms

from scripts.global_local_training import write_stage_scores
from scripts.run_global_local import A, E, SOURCE_TRAIN, SOURCE_VAL, evaluate, get_site, read_config
from scripts.run_novelty_benchmarks import OUT, ROOT
from scripts.run_recall_study import SITES


SIZE = 224
STRIDE = 7
BATCH = 4
LR = 1e-5
REPO = ROOT / "data/rep_matters/keyvitseg"
TRANSFORM = transforms.Compose([
    transforms.Resize((SIZE, SIZE)), transforms.ToTensor(),
    transforms.Normalize((.485, .456, .406), (.229, .224, .225)),
])


def modules(device):
    sys.path.insert(0, str(REPO))
    from model_parts import Decoder_classic, ViTExtractor
    from losses import dice_loss

    cache = Path(torch.hub.get_dir()) / "facebookresearch_dinov2_main"
    backbone = torch.hub.load(str(cache), "dinov2_vits14", source="local")
    extractor = ViTExtractor("dino_vits14", STRIDE, model=backbone, device=str(device), version="2")
    decoder = torch.nn.Sequential(torch.nn.Conv2d(384, 1024, 1), Decoder_classic(3, 2))
    return extractor.eval().requires_grad_(False), decoder.to(device, memory_format=torch.channels_last), dice_loss


@torch.no_grad()
def keys(extractor, paths, device):
    steps = (SIZE - 14) // STRIDE + 1
    features = []
    for start in range(0, len(paths), 16):
        images = []
        for path in paths[start:start+16]:
            with Image.open(path) as image:
                images.append(TRANSFORM(image.convert("RGB")))
        batch = torch.stack(images).to(device)
        tokens = extractor.extract_descriptors(batch, layer=11, facet="key")
        features.append(tokens.reshape(-1, steps, steps, 384).half().cpu())
    return torch.cat(features)


def batch_inputs(features, device):
    return features.to(device, dtype=torch.bfloat16).permute(0, 3, 1, 2)


@torch.no_grad()
def probabilities(decoder, features, device):
    decoder.eval()
    outputs = []
    for batch in features.split(8):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = decoder(batch_inputs(batch, device))
        outputs.append((logits[:, 1] - logits[:, 0]).float().sigmoid().cpu().numpy())
    return np.concatenate(outputs)


def run(args):
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    device = torch.device("cuda")
    config = read_config()
    folder = OUT / "keyvitseg-source" / f"seed{args.seed}"
    folder.mkdir(parents=True, exist_ok=True)
    extractor, decoder, loss_fn = modules(device)
    training = get_site(config, SOURCE_TRAIN, args.seed)
    validation = get_site(config, SOURCE_VAL, args.seed)
    train_keys = keys(extractor, training.images, device)
    val_keys = keys(extractor, validation.images, device)
    train_masks = torch.as_tensor(A.load_masks(training.masks, SIZE), dtype=torch.float32)
    print(f"Extracted {len(train_keys)} train and {len(val_keys)} validation key maps", flush=True)
    optimizer = torch.optim.AdamW(decoder.parameters(), lr=LR)
    metrics, best = [], -1.
    checkpoint = folder / "decoder.pt"
    for epoch in range(1, args.epochs+1):
        decoder.train()
        for indices in torch.randperm(len(train_keys)).split(BATCH):
            labels = train_masks[indices, None].to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = decoder(batch_inputs(train_keys[indices], device))
            loss = loss_fn(logits[:, 1:2].float().sigmoid(), labels)
            loss.backward()
            optimizer.step()
        score = evaluate(validation, args.seed, "keyvitseg_kvasir_source",
                         probabilities(decoder, val_keys, device)).dice.mean()
        metrics.append({"epoch": epoch, "kvasir_val_dice": float(score)})
        if score > best:
            best = float(score)
            torch.save({"state": decoder.state_dict(), "epoch": epoch}, checkpoint)
        print(f"KeyViTSeg epoch {epoch}: Kvasir validation Dice {score:.4f}", flush=True)

    saved = torch.load(checkpoint, map_location=device, weights_only=True)
    decoder.load_state_dict(saved["state"])
    rows = []
    for name in (SOURCE_VAL, *SITES):
        site = get_site(config, name, args.seed)
        features = val_keys if name == SOURCE_VAL else keys(extractor, site.images, device)
        rows.append(evaluate(site, args.seed, "keyvitseg_kvasir_source", probabilities(decoder, features, device)))
        print(f"Scored KeyViTSeg {name}, {len(site.rows)} images", flush=True)
    write_stage_scores(folder, pd.concat(rows, ignore_index=True))
    pd.DataFrame(metrics).to_csv(folder / "training.csv", index=False)
    E.write_json(folder / "complete.json", {"seed": args.seed, "epochs": args.epochs,
                                          "selected_epoch": saved["epoch"], "best_kvasir_dice": best,
                                          "image_size": SIZE, "stride": STRIDE, "batch_size": BATCH,
                                          "learning_rate": LR, "augmentation": False})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=20)
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
