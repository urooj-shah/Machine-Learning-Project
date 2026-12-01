"""Measure deployment, source training, and adaptation costs on an NVIDIA GPU."""

import argparse
from datetime import datetime, timezone
import json
import tempfile
import time

import numpy as np
import pandas as pd
from PIL import Image
import torch

from scripts.audit_final_validity import A, E, LO_GRID, OUT, ROOT, SEEDS
from scripts.cache_extension_features import read_config, load_backbone, extract_features
from scripts.make_final_tables import NAMES
from scripts.run_adaptation_followup import adapt_adabn, adapt_tent, load_decoder
from scripts.run_confidence_agreement import CORE, assignments_from_predictions, write_csv
from scripts.run_dice_extensions import (
    HI_GRID, OUT as EXT, aligned_view, base_models, highres_model, predict, resize, target_cache,
)
from scripts.run_final_confirmation import load_high
from scripts import run_lora_extension as lora, run_rpanet_port as rpa


DEVICE = torch.device("cuda")
BATCH_ONE_IMAGES = 12
MIB = 2**20


def limits():
    if datetime.now(timezone.utc).date().isoformat() >= "2026-12-01":
        raise RuntimeError("The requested experiment freeze has started")


def sampled_images(config):
    names = json.loads(A.SPLIT_PATH.read_text())["val"][:BATCH_ONE_IMAGES]
    return E.dataset_files(config, "kvasir", names, "images")


def measure(operation, *args):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    value = operation(*args)
    torch.cuda.synchronize()
    return value, time.perf_counter() - start, torch.cuda.max_memory_allocated() / MIB


def parameter_count(*models):
    return sum(p.numel() for model in models for p in model.parameters())


def benchmark(operation, images):
    operation(images[0])
    results = [measure(operation, image)[1:] for image in images]
    values = np.asarray(results)
    return len(images), values[:, 0].mean() * 1000, np.median(values[:, 0]) * 1000, values[:, 1].max()


@torch.inference_mode()
def normal_profiles(config, mode):
    torch.cuda.empty_cache()
    backbone = load_backbone(DEVICE).half() if mode != "lora_448" else None
    head_448, _ = base_models(42, DEVICE) if mode in ("448", "448+672") else (None, None)
    head_672 = load_high(42, DEVICE) if mode in ("672", "448+672") else None
    if mode == "lora_448":
        backbone, head_448, _ = lora.build_models(42, DEVICE)
        lora.fit(config, EXT, 42, DEVICE, backbone, head_448, json.loads(A.SPLIT_PATH.read_text()))
    sizes = tuple(size for size, model in [(448, head_448), (672, head_672)] if model is not None)
    transforms = {size: extract_features.build_transform(size) for size in sizes}
    with torch.inference_mode():
        images = []
        for path in sampled_images(config):
            with Image.open(path) as image:
                images.append(image.convert("RGB"))

        def features(image, size):
            tensor = transforms[size](image)[None].to(DEVICE)
            if mode != "lora_448":
                tensor = tensor.half()
            with torch.autocast("cuda", enabled=mode == "lora_448", dtype=torch.bfloat16):
                return backbone.forward_features(tensor)["x_norm_patchtokens"]

        def deploy(image):
            predictions = []
            for size, head in ((448, head_448), (672, head_672)):
                if head is not None:
                    grid = size // 14
                    encoded = features(image, size).transpose(1, 2).reshape(1, 384, grid, grid)
                    predictions.append(head(encoded.float()).sigmoid()[0, 0].cpu().numpy())
            if len(predictions) > 1:
                probabilities = (predictions[0] + A.upsample_probs(predictions[1], 256, 256)) / 2
            else:
                probabilities = predictions[0]
            return A.upsample_probs(probabilities, *image.size) >= .5

        feature_rows = []
        for size in sizes:
            count, mean, median, peak = benchmark(lambda image: features(image, size), images)
            feature_rows.append((mode, size, count, mean, median, peak,
                                 torch.cuda.get_device_name(), 42))
        count, mean, median, peak = benchmark(deploy, images)
    modules = (backbone, *(head for head in (head_448, head_672) if head is not None))
    profile = (mode, "+".join(map(str, sizes)), count, mean, median, peak,
               parameter_count(*modules), torch.cuda.get_device_name(), 42)
    return feature_rows, profile


def deployment(mode):
    config = read_config()
    directory = OUT / "profiles"
    directory.mkdir(exist_ok=True)
    feature_columns = ["graph", "input_resolution", "n_images", "feature_ms_mean", "feature_ms_median",
                       "peak_allocated_mib", "gpu", "seed"]
    deploy_columns = ["graph", "input_resolution", "n_images", "deploy_ms_mean", "deploy_ms_median",
                      "peak_allocated_mib", "deployed_parameters", "gpu", "seed"]
    for graph in (("448", "672", "448+672", "lora_448") if mode == "standard" else (mode,)):
        path = directory / f"deploy_{graph}.csv"
        if path.exists():
            continue
        if mode == "standard":
            rows, record = normal_profiles(config, graph)
            write_csv(pd.DataFrame(rows, columns=feature_columns), directory / f"features_{graph}.csv")
        else:
            paths = sampled_images(config)
            if graph == "biomedparse_rgb":
                from scripts.cache_biomedparse_rgb import load_teacher
                predict_rgb, model = load_teacher(include_model=True)

                def operation(path):
                    with Image.open(path) as image:
                        return predict_rgb(image.convert("RGB"))

                params, input_size = parameter_count(model), "1024"
            else:
                from scripts.run_external_dice_teacher import rpg_predictor
                operation, model = rpg_predictor(config, include_model=True)
                params = parameter_count(model.dinov2.model, model.sam2.predictor.model)
                input_size = "560+1024"
            count, mean, median, peak = benchmark(operation, paths)
            record = (graph, input_size, count, mean, median, peak, params, torch.cuda.get_device_name(), 42)
        write_csv(pd.DataFrame([record], columns=deploy_columns), path)
        print(f"Deployment profiled {graph}", flush=True)


def training():
    limits()
    config = read_config()
    directory = OUT / "profiles"
    directory.mkdir(exist_ok=True)
    raw = []
    settings = json.loads((CORE/"seed42/settings.json").read_text())
    checkpoints = ROOT / "checkpoints/resolution_aware" / settings["checkpoint_signature"]
    for path in sorted(checkpoints.glob("decoder_*.pt")):
        state = torch.load(path, map_location="cpu", weights_only=True)
        _, resolution, seed = path.stem.split("_")
        if "train_seconds" in state:
            raw.append((f"head_{resolution}", int(seed[4:]), 80, state["train_seconds"], np.nan,
                        parameter_count(A.PatchDecoder()), "archived training"))
    write_csv(pd.DataFrame(raw, columns=["component", "seed", "epochs", "seconds", "peak_allocated_mib",
                                         "trainable_parameters", "provenance"]),
              directory / "training_archived.csv")
    columns = ["component", "seed", "epochs", "seconds", "peak_allocated_mib",
               "trainable_parameters", "provenance"]
    high_file = directory / "training_672.csv"
    if not high_file.exists():
        with tempfile.TemporaryDirectory(dir=ROOT/"data/final_confirmation") as temp:
            from pathlib import Path
            start = time.perf_counter()
            torch.cuda.reset_peak_memory_stats()
            model = highres_model(config, Path(temp), 42, DEVICE)
            torch.cuda.synchronize()
            row = ("head_672", 42, 80, time.perf_counter() - start, torch.cuda.max_memory_allocated()/MIB,
                   parameter_count(model), "L4 timing repeat on Kvasir")
            write_csv(pd.DataFrame([row], columns=columns), high_file)
            del model
    lora_file = directory / "training_lora.csv"
    if not lora_file.exists():
        with tempfile.TemporaryDirectory(dir=ROOT/"data/final_confirmation") as temp:
            from pathlib import Path
            backbone, decoder, _ = lora.build_models(42, DEVICE)
            split = json.loads(A.SPLIT_PATH.read_text())
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            lora.fit(config, Path(temp), 42, DEVICE, backbone, decoder, split)
            torch.cuda.synchronize()
            trainable = parameter_count(decoder) + sum(p.numel() for p in backbone.parameters() if p.requires_grad)
            row = ("lora_additional_448", 42, lora.MAX_EPOCHS, time.perf_counter()-start,
                   torch.cuda.max_memory_allocated()/MIB, trainable, "L4 timing repeat on Kvasir")
            write_csv(pd.DataFrame([row], columns=columns), lora_file)
    print("Source training timing complete", flush=True)


def time_adaptation():
    limits()
    config = read_config()
    directory = OUT / "profiles"
    directory.mkdir(exist_ok=True)
    anchor, peer = base_models(42, DEVICE)
    high = load_high(42, DEVICE)
    settings = json.loads((CORE/"seed42/settings.json").read_text())
    checkpoints = ROOT / "checkpoints/resolution_aware" / settings["checkpoint_signature"]
    peer_low = load_decoder(checkpoints, 224, 42, DEVICE)
    backbone, decoder_lora, _ = lora.build_models(42, DEVICE)
    lora.fit(config, EXT, 42, DEVICE, backbone, decoder_lora, json.loads(A.SPLIT_PATH.read_text()))
    threshold = json.loads((EXT/"checkpoints/repair_threshold_seed42.json").read_text())["threshold"]
    for site in (*E.SITES, "ETIS"):
        path = directory / f"adapt_{site}.csv"
        if path.exists():
            continue
        dataset, names, tokens, sizes, folds = target_cache(site, 42)
        fit = folds != 0
        tokens448 = tokens[fit].astype(np.float32)
        probs = predict(anchor, tokens448, LO_GRID, DEVICE)
        primary = probs >= .5
        yes = predict(peer, tokens448, LO_GRID, DEVICE) >= .5
        names_low, values_low = E.feature_data(224, dataset, "filenames", "patch_tokens")
        at = pd.Index(names_low).get_indexer(names[fit])
        if (at < 0).any():
            raise ValueError("Missing low resolution adaptation images")
        low = resize(predict(peer_low, values_low[at], E.GRID[224], DEVICE)) >= .5
        hi = resize(predict(high, aligned_view(dataset, "672", names, sizes)[fit], HI_GRID, DEVICE))
        flip = resize(predict(high, aligned_view(dataset, "672_flip", names, sizes)[fit],
                              HI_GRID, DEVICE)[:, :, ::-1])
        average = (probs + hi) / 2 >= .5
        repaired = primary | ((hi >= threshold) & (flip >= threshold))
        pair_w = E.agreement_weights(primary, yes)
        sym_w = E.agreement_weights(primary, yes, low)
        _, selection = assignments_from_predictions(probs, yes)
        records = []

        def record(method, fn, *args, extra=0., trainable=None):
            model, seconds, peak = measure(fn, *args)
            actual = sum(p.numel() for p in model.parameters() if p.requires_grad)
            records.append((site, method, int(fit.sum()), 42, 0, seconds, extra, peak,
                            actual if trainable is None else trainable, torch.cuda.get_device_name()))

        def weighted(model, tokens, target, w):
            return A.finetune_weighted(model, tokens, target.astype(np.float32), w.astype(np.float32),
                                       LO_GRID, seed=42, device=DEVICE)

        for method, target, weight in (
            ("uniform", primary, np.ones_like(primary)), ("agree_448_448", primary, pair_w),
            ("symmetric_trio", primary, sym_w),
            ("resolution_aware", primary, E.resolution_aware_weights(primary, yes, low, sym_w)),
            ("confidence", primary, np.where(selection["confidence"], 1, .1)),
            ("confidence_agreement", primary, np.where(selection["confidence_agreement"], 1, .1)),
            ("average_adapt", average, pair_w), ("stable_repair", repaired, pair_w),
        ):
            record(method, weighted, anchor, tokens448, target, weight)
        record("adabn", adapt_adabn, anchor, tokens448, DEVICE, trainable=0)
        record("offline_tent", adapt_tent, anchor, tokens448, DEVICE, 42, A.FT_STEPS)
        record("rpanet_port", rpa.adapt, anchor, tokens448, 42, DEVICE)
        shifted = aligned_view(dataset, "448_appearance", names, sizes)[fit].astype(np.float32)
        record("appearance_consistency", weighted, anchor, np.concatenate((tokens448, shifted)),
               np.concatenate((primary, primary)), np.concatenate((pair_w, pair_w)))
        image_paths = E.dataset_files(config, dataset, names[fit], "images")
        lora_tokens, lora_seconds, _ = measure(lora.extract, image_paths, backbone, DEVICE)
        lora_fg = predict(decoder_lora, lora_tokens, LO_GRID, DEVICE) >= .5
        record("lora_agreement", weighted, decoder_lora, lora_tokens.astype(np.float32),
               lora_fg, E.agreement_weights(lora_fg, yes), extra=lora_seconds)
        for teacher, method in (("biomedparse_rgb", "tell2adapt_rgb_port"), ("rpg_sam", "rpg_sam_adapt")):
            directory_teacher = EXT/"teacher_masks"/teacher/site
            if not directory_teacher.exists():
                continue
            masks = []
            for name in names[fit]:
                with Image.open(directory_teacher/f"{name}.png") as mask:
                    pixels = np.asarray(mask.convert("L"), dtype=np.float32) / 255.
                    masks.append(A.upsample_probs(pixels, 256, 256) >= .5)
            target = np.stack(masks)
            record(method, weighted, anchor, tokens448, target, np.ones_like(target))
        write_csv(pd.DataFrame(records, columns=["site", "variant", "n_adapt_images", "seed", "heldout_fold",
                                                "adapt_seconds", "lora_feature_pass_seconds",
                                                "peak_allocated_mib", "adaptation_trainable_parameters", "gpu"]),
                  path)
        print(f"Adaptation profiled {site}", flush=True)


def consolidate():
    directory = OUT / "profiles"
    deploy = pd.concat([pd.read_csv(p, dtype={"graph": str, "input_resolution": str})
                        for p in sorted(directory.glob("deploy_*.csv"))])
    training_rows = pd.concat([pd.read_csv(p) for p in sorted(directory.glob("training_*.csv"))])
    adapt = pd.concat([pd.read_csv(p) for p in sorted(directory.glob("adapt_*.csv"))])
    features = pd.concat([pd.read_csv(p, dtype={"graph": str})
                          for p in sorted(directory.glob("features_*.csv"))])
    rows = []
    for variant in NAMES:
        graph = {
            "highres_source": "672", "resolution_average": "448+672",
            "lora_source": "lora_448", "lora_agreement": "lora_448",
            "rpg_sam": "rpg_sam", "biomedparse_rgb": "biomedparse_rgb",
        }.get(variant, "448")
        measurement = deploy.loc[deploy.graph == graph]
        if len(measurement) != 1:
            raise ValueError(f"Expected one deployment measurement for {graph}, found {len(measurement)}")
        values = measurement.iloc[0].to_dict()
        subset = adapt[adapt.variant == variant]
        values["adaptation_trainable_parameters"] = subset.adaptation_trainable_parameters.max() if len(subset) else 0
        values["median_decoder_adapt_s_across_profiled_centers"] = subset.adapt_seconds.median()
        values["median_lora_backbone_feature_pass_s"] = subset.lora_feature_pass_seconds.median()
        peaks = features[features.graph == graph]
        values["feature_ms_each_resolution"] = " / ".join(
            f"{int(row.input_resolution)}={row.feature_ms_median:.2f}" for row in peaks.itertuples())
        values["feature_peak_mib_each_resolution"] = " / ".join(
            f"{int(row.input_resolution)}={row.peak_allocated_mib:.1f}" for row in peaks.itertuples())
        parts = []
        if graph not in ("rpg_sam", "biomedparse_rgb", "672"):
            parts.append(("head_448", 42))
        if variant in ("agree_448_448", "symmetric_trio", "resolution_aware", "confidence",
                        "confidence_agreement", "stable_repair", "average_adapt", "lora_agreement",
                        "appearance_consistency"):
            parts.append(("head_448", 142))
        if variant in ("symmetric_trio", "resolution_aware"):
            parts.append(("head_224", 42))
        if variant in ("stable_repair", "average_adapt", "highres_source", "resolution_average"):
            parts.append(("head_672", 42))
        if graph == "lora_448":
            parts.append(("lora_additional_448", 42))
        seconds = [training_rows.loc[training_rows.component.eq(part) & training_rows.seed.eq(seed), "seconds"]
                   for part, seed in parts]
        values["source_training_seconds_components"] = (
            sum(float(r.iloc[0]) for r in seconds if len(r)) if parts else np.nan
        )
        values["source_training_component_count"] = f"{sum(bool(len(r)) for r in seconds)}/{len(parts)}"
        values["source_training_peak_trainable_parameters"] = max([
            int(value) for part, seed in parts for value in training_rows.loc[
                training_rows.component.eq(part) & training_rows.seed.eq(seed), "trainable_parameters"]
        ], default=0)
        values["variant"] = variant
        rows.append(values)
    frame = pd.DataFrame(rows)
    write_csv(frame[["variant", *[key for key in frame if key != "variant"]]], OUT/"cost_profiles.csv")
    write_csv(training_rows, OUT/"source_training_costs.csv")
    confirmation = list((OUT/"confirmation").glob("*/seed*/fold_cost.csv"))
    adapt["timing_scope"] = "seed-42 replay on adaptation images"
    if confirmation:
        extra = pd.concat([pd.read_csv(path) for path in sorted(confirmation)]).rename(columns={
            "fold": "heldout_fold",
            "n_adapt": "n_adapt_images",
            "adaptation_seconds": "adapt_seconds",
        })
        extra["timing_scope"] = "confirmation fit; LoRA pass over all site images"
        adapt = pd.concat((adapt, extra), ignore_index=True)
    write_csv(adapt, OUT/"adaptation_costs.csv")
    write_csv(features, OUT/"feature_costs.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["standard", "biomedparse_rgb", "rpg_sam",
                                           "training", "adaptation", "aggregate"], required=True)
    args = parser.parse_args()
    if args.mode == "training":
        training()
    elif args.mode == "adaptation":
        time_adaptation()
    elif args.mode == "aggregate":
        consolidate()
    else:
        deployment(args.mode)


if __name__ == "__main__":
    main()
