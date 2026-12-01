"""Generate native RGB BiomedParse v1 masks with Tell2Adapt's canonical polyp prompt."""

import argparse
import os
import sys

import numpy as np
from PIL import Image
import torch

from scripts.cache_extension_features import ROOT, read_config
from scripts.run_dice_extensions import E, OUT, fold_manifest


PROMPT = "Polyp in colon endoscopes."


def load_teacher(*, include_model=False):
    root = ROOT / "data/tell2adapt"
    upstream = root / "biomedparse-v1"
    sys.path.insert(0, str(upstream))
    os.chdir(upstream)
    if not hasattr(Image, "LINEAR"):
        Image.LINEAR = Image.Resampling.BILINEAR  # Alias expected by the Detectron2 fork.
    from modeling import build_model
    from modeling.BaseModel import BaseModel
    from utilities.arguments import load_opt_from_config_files
    from utilities.constants import BIOMED_CLASSES
    from utilities.distributed import init_distributed
    from inference_utils.inference import interactive_infer_image

    opts = init_distributed(load_opt_from_config_files(["configs/biomedparse_inference.yaml"]))
    model = BaseModel(opts, build_model(opts))
    model.from_pretrained(str(root / "weights/biomedparse_v1.pt")).eval().cuda()
    with torch.inference_mode():
        model.model.sem_seg_head.predictor.lang_encoder.get_text_embeddings(
            BIOMED_CLASSES + ["background"], is_eval=True,
        )
    def predict(image):
        return interactive_infer_image(model, image, [PROMPT])[0]

    return (predict, model) if include_model else predict


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sites", nargs="+", default=["C4", "C5", "ETIS"], choices=(*E.SITES, "ETIS"))
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    config = read_config()
    predict = load_teacher()
    for site in args.sites:
        dataset = "etis" if site == "ETIS" else f"polypgen_{site}"
        names = fold_manifest(site, 42).filename.to_numpy()
        paths = E.dataset_files(config, dataset, names, "images")
        directory = OUT / "teacher_masks" / "biomedparse_rgb" / site
        directory.mkdir(parents=True, exist_ok=True)
        limit = 1 if args.smoke else len(names)
        for index, (name, path) in enumerate(zip(names[:limit], paths[:limit]), 1):
            output = directory / f"{name}.png"
            if not output.is_file():
                with Image.open(path) as image:
                    probabilities = predict(image.convert("RGB"))
                if not np.isfinite(probabilities).all():
                    raise ValueError(f"Non-finite BiomedParse prediction for {site} {name}")
                mask = ((probabilities >= 0.5) * 255).astype(np.uint8)
                temporary = output.with_suffix(".tmp")
                Image.fromarray(mask).save(temporary, format="PNG")
                temporary.replace(output)
            if index % 25 == 0 or index in (1, limit):
                print(f"BiomedParse RGB {site}: {index}/{len(names)} masks", flush=True)


if __name__ == "__main__":
    main()
