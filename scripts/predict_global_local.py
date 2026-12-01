"""Run single-pass 448 inference with a saved global-local student."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from scripts.cache_extension_features import load_backbone
from scripts.extract_features import build_transform
from scripts.run_dice_extensions import A, LO_GRID


@torch.inference_mode()
def predict_frame(image, backbone, decoder, transform, device):
    tensor = transform(image).unsqueeze(0).to(device)
    if device.type == "cuda":
        tensor = tensor.half()
    tokens = backbone.forward_features(tensor)["x_norm_patchtokens"]
    features = tokens.transpose(1, 2).reshape(1, 384, LO_GRID, LO_GRID).float()
    probability = decoder(features).sigmoid()[0,0].cpu().numpy()
    return A.upsample_probs(probability,*image.size) >= .5


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image",type=Path,required=True)
    parser.add_argument("--checkpoint",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--device",default="cuda:0")
    args = parser.parse_args()
    torch.set_num_threads(2)
    device = torch.device(args.device)
    saved = torch.load(args.checkpoint,map_location="cpu",weights_only=True)
    if saved.get("source") != "DINOv2 ViT-S/14 448":
        raise ValueError("Expected a global-local 448 student checkpoint")
    decoder = A.PatchDecoder().to(device).eval()
    decoder.load_state_dict(saved["model"])
    backbone = load_backbone(device)
    if device.type == "cuda":
        backbone = backbone.half()
    with Image.open(args.image) as image:
        prediction = predict_frame(image.convert("RGB"),backbone,decoder,build_transform(448),device)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    Image.fromarray(prediction.astype(np.uint8)*255).save(args.output)


if __name__ == "__main__":
    main()
