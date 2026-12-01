"""Score released polyp segmenters on the project's shared reference masks."""

import argparse
import hashlib
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from PIL import Image
import torch
import torch.nn.functional as F
from torchvision import transforms

from scripts.cache_extension_features import ROOT, read_config
from scripts.make_final_tables import read
from scripts.recall_metrics import summarize
from scripts.run_confidence_agreement import write_csv
from scripts.run_final_crop_validation import manifest, score_fold
from scripts.run_global_local import get_site
from scripts.run_recall_study import SITES


DATA = ROOT / "data/published_baselines"
OUT = ROOT / "outputs/24_published_baselines"
SEQUENCES = "PolypGen sequences"
BENCHMARKS = (*SITES, SEQUENCES)
CHECKPOINT_HASHES = {
    "endoked": "e21e4014e912dd734b163ba9f8da4215b92f55257d8643fa3bc29df1c4a5b5fe",
    "litemamba": "29a17af083112f2918078e9bf45f2b05e983d89931fbf822051fab4fb20b6e2d",
}
MEAN = (.485, .456, .406)
STD = (.229, .224, .225)


def load_endoked(state):
    source = DATA / "EndoKED/EndoKED_SEG_Baselines/Polyp-PVT"
    sys.path.insert(0, str(source))
    from lib.pvt import PolypPVT

    state = {key.removeprefix("module."): value for key, value in state.items()}
    backbone = {key.removeprefix("backbone."): value
                for key, value in state.items() if key.startswith("backbone.")}
    # The author class requires a backbone initialization file even at inference.
    # Supply the same backbone already present in the full released state dictionary.
    cwd = Path.cwd()
    with TemporaryDirectory(prefix="endoked-init-") as temporary:
        convention = Path(temporary) / "EndoKED_SEG_Baselines/Polyp-PVT-main/pretrained_pth"
        convention.mkdir(parents=True)
        torch.save(backbone, convention / "pvt_v2_b2.pth")
        try:
            os.chdir(temporary)
            model = PolypPVT()
        finally:
            os.chdir(cwd)
    model.load_state_dict(state, strict=True)
    return model


def load_litemamba(state):
    sys.path.insert(0, str(DATA / "cuda_site"))
    sys.path.insert(0, str(DATA / "LiteMamba-Seg"))
    from models.MambaSeg import MambaSeg_UNet

    original_hub = torch.hub.get_dir()
    try:
        torch.hub.set_dir(str(DATA / "torchvision-cache/hub"))
        model = MambaSeg_UNet(n_classes=1, use_layer3_mamba=False, use_d4_mamba=True,
                              use_bottleneck_mamba=True, use_conv_refine=True)
    finally:
        torch.hub.set_dir(original_hub)
    model.load_state_dict(state, strict=True)
    return model


def cases(config, site):
    if site == SEQUENCES:
        return manifest().assign(site=site, dataset=site)
    data = get_site(config, site, 42)
    rows = data.rows.copy()
    rows[["width", "height"]] = data.sizes
    rows["image"] = [str(path) for path in data.images]
    rows["mask"] = [str(path) for path in data.masks]
    return rows.assign(site=site, dataset="PolypGen" if data.dataset.startswith("polypgen_") else site)


def read_image(path, transform):
    with Image.open(ROOT / path) as image:
        return transform(image.convert("RGB"))


@torch.inference_mode()
def score_release(name, model, cases, device, batch_size):
    processing = [transforms.Resize((352, 352)), transforms.ToTensor()]
    if name == "litemamba":
        processing.append(transforms.Normalize(MEAN, STD))
    transform = transforms.Compose(processing)
    rows = []
    for start in range(0, len(cases), batch_size):
        block = cases.iloc[start:start+batch_size]
        batch = torch.stack([read_image(path, transform) for path in block.image]).to(device)
        with torch.autocast("cuda", dtype=torch.float16, enabled=name == "litemamba"):
            logits = model(batch)
        if name == "endoked":
            logits = logits[0] + logits[1]
        native = np.empty(len(block), dtype=object)
        author = np.empty(len(block), dtype=object)
        for index, (logit, width, height) in enumerate(zip(logits, block.width, block.height)):
            prob = F.interpolate(logit[None].float(), (height, width), mode="bilinear",
                                 align_corners=False).sigmoid()[0, 0]
            if not torch.isfinite(prob).all():
                raise ValueError(f"Nonfinite prediction at {block.filename.iloc[index]}")
            native[index] = prob.cpu().numpy()
            if name == "endoked":
                author[index] = (native[index] - native[index].min()) / (np.ptp(native[index]) + 1e-8)
        modes = {name: author, "endoked_fixed_050": native} if name == "endoked" else {name: native}
        for scheme, predictions in modes.items():
            metrics = score_fold(block, predictions)
            rows.append(metrics.join(block[["dataset", "site", "filename", "fold", "group"]])
                         .assign(seed="released", variant=scheme))
    result = pd.concat(rows, ignore_index=True)
    if result.duplicated(["variant", "filename"]).any() or len(result) != len(cases)*len(modes):
        raise ValueError("Incomplete released checkpoint scoring")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["endoked", "litemamba"], required=True)
    parser.add_argument("--sites", nargs="+", choices=BENCHMARKS)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--out-dir", type=Path, default=OUT)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    excluded = ("CVC-ClinicDB",) if args.model == "litemamba" else ()
    sites = args.sites if args.sites is not None else [site for site in BENCHMARKS if site not in excluded]
    if any(site in excluded for site in sites):
        parser.error("The LiteMamba release used labeled ClinicDB frames during development")
    torch.set_num_threads(2)
    device = torch.device("cuda")
    checkpoint = DATA / f"{args.model}.pth"
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    if digest != CHECKPOINT_HASHES[args.model]:
        raise ValueError(f"Unexpected SHA-256 for {checkpoint}: {digest}")
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    builder = load_endoked if args.model == "endoked" else load_litemamba
    model = builder(state).eval().to(device)
    print(f"Loaded {args.model} SHA-256 {digest}, {sum(p.numel() for p in model.parameters())} parameters", flush=True)
    config = read_config()
    folder = args.out_dir / args.model
    folder.mkdir(parents=True, exist_ok=True)
    for site in sites:
        path = folder / f"{site}.csv"
        if path.is_file():
            continue
        frame = cases(config, site)
        write_csv(score_release(args.model, model, frame, device, args.batch_size), path)
        print(f"{args.model} scored {len(frame)} frames at {site}", flush=True)

    frame = pd.concat([read(folder / f"{site}.csv") for site in BENCHMARKS
                       if site not in excluded and (folder / f"{site}.csv").is_file()], ignore_index=True)
    for key, options in (("summary", (False,)), ("by_center", (True,)), ("by_size", (False, True))):
        write_csv(summarize(frame, *options), folder / f"{key}.csv")
    empty = frame[~frame.is_pos].copy()
    empty["any_false_fg"] = empty.fp.gt(0)
    if not empty.empty:
        stats = empty.groupby(["dataset", "variant"], as_index=False).any_false_fg.mean()
        write_csv(stats, folder / "empty_frame_any_false.csv")


if __name__ == "__main__":
    main()
