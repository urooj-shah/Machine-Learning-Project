"""Prepare label-free Tell2Adapt inputs and score predictions on the existing folds."""

import argparse
import json
from pathlib import Path
from urllib.parse import quote

import numpy as np
import pandas as pd
from PIL import Image
import yaml

if __package__:
    from . import run_resolution_aware as experiment
    from .prepare_etis import ETIS
    from .summarize_resolution_aware import markdown_table, paired_interval
else:
    import run_resolution_aware as experiment
    from prepare_etis import ETIS
    from summarize_resolution_aware import markdown_table, paired_interval


ROOT = experiment.ROOT
CORE = ROOT / "outputs/13_resolution_aware/full_sweep"
FOLLOWUP = ROOT / "outputs/14_followup"
PROMPT = "Polyp in colon endoscopes."
VARIANT_NAMES = {
    "source_448": "Source-only 448",
    "agree_448_448": "Two 448 decoders",
    "symmetric_trio": "Symmetric trio",
    "resolution_aware": "Resolution-aware trio",
}


def config_for_project():
    config = yaml.safe_load((ROOT / "configs/datasets.yaml").read_text())
    config["datasets"]["etis"] = ETIS
    return config


def target_cases(dataset, config):
    path = (FOLLOWUP / "etis_folds.csv" if dataset == "etis"
            else CORE / "seed42/folds.csv")
    folds = pd.read_csv(path, dtype={"filename": str, "group": str})
    if (folds.duplicated(["site", "filename"]).any()
            or folds.groupby(["site", "group"]).fold.nunique().gt(1).any()
            or set(folds.fold) != set(experiment.FOLD_IDS)):
        raise ValueError(f"Invalid fold manifest: {path}")
    rows = []
    for site, group in folds.groupby("site", sort=False):
        key = "etis" if site == "ETIS" else f"polypgen_{site}"
        names = group.filename.to_numpy()
        images = experiment.dataset_files(config, key, names, "images")
        for row, image_path in zip(group.itertuples(index=False), images):
            with Image.open(image_path) as image:
                width, height = image.size
            rows.append({
                "site": site, "filename": row.filename,
                "case_id": f"{site}__{quote(row.filename, safe='')}",
                "fold": row.fold, "group": row.group, "image": str(image_path),
                "prompt": PROMPT, "width": width, "height": height,
            })
    return pd.DataFrame(rows)


def prepare(dataset, out):
    config = config_for_project()
    cases = target_cases(dataset, config)
    image_dir = out / "teacher_images"
    image_dir.mkdir(parents=True, exist_ok=True)
    for row in cases.itertuples(index=False):
        original = Path(row.image)
        link = image_dir / (row.case_id + original.suffix.lower())
        if link.is_symlink() and link.resolve() == original.resolve():
            continue
        link.symlink_to(original)

    cases.to_csv(out / "teacher_cases.csv", index=False)
    (out / "prompt.txt").write_text(PROMPT + "\n")
    for fold in experiment.FOLD_IDS:
        for site, center in cases.groupby("site", sort=False):
            fold_dir = out / site / f"fold{fold}"
            fold_dir.mkdir(parents=True, exist_ok=True)
            adapting = center.fold != fold
            center[adapting].to_csv(fold_dir / "adapt.csv", index=False)
            center[~adapting].to_csv(fold_dir / "heldout.csv", index=False)

    split = json.loads(experiment.ablation.SPLIT_PATH.read_text())
    source_rows = []
    for role, names in split.items():
        images = experiment.dataset_files(config, "kvasir", names, "images")
        masks = experiment.dataset_files(config, "kvasir", names, "masks")
        source_rows.extend({"split": role, "filename": name, "image": image, "mask": mask}
                           for name, image, mask in zip(names, images, masks))
    pd.DataFrame(source_rows).to_csv(out / "kvasir_source.csv", index=False)
    print(f"Prepared {len(cases)} teacher images and three label-free folds per center in {out}")


def stage_source(out):
    """Export RGB Kvasir cases and the fixed source train/validation split for nnU-Net."""
    config = config_for_project()
    split = json.loads(experiment.ablation.SPLIT_PATH.read_text())
    filenames = split["train"] + split["val"]
    if len(set(filenames)) != len(filenames):
        raise ValueError("Kvasir train and validation must be disjoint")
    image_paths = experiment.dataset_files(config, "kvasir", filenames, "images")
    mask_paths = experiment.dataset_files(config, "kvasir", filenames, "masks")
    for folder in ("imagesTr", "labelsTr"):
        (out / folder).mkdir(parents=True, exist_ok=True)
    for filename, image_path, mask_path in zip(filenames, image_paths, mask_paths):
        image_output = out / "imagesTr" / f"{filename}_0000.png"
        label_output = out / "labelsTr" / f"{filename}.png"
        with Image.open(image_path) as image, Image.open(mask_path) as mask:
            if image.size != mask.size:
                raise ValueError(f"Shape mismatch for source image {filename}")
            if not image_output.is_file():
                image.convert("RGB").save(image_output, compress_level=1)
            if not label_output.is_file():
                binary = (np.asarray(mask.convert("L")) >= 128).astype(np.uint8)
                Image.fromarray(binary).save(label_output, compress_level=1)
    experiment.write_json(out / "dataset.json", {
        "channel_names": {"0": "R", "1": "G", "2": "B"},
        "labels": {"background": 0, "polyp": 1},
        "numTraining": len(filenames), "file_ending": ".png",
        "overwrite_image_reader_writer": "NaturalImage2DIO",
    })
    experiment.write_json(out / "splits_final.json", [split])
    print(f"Staged {len(filenames)} nnU-Net source pairs in {out}")


def load_prediction(directory, case):
    stem = directory / case.site / f"fold{case.fold}" / case.case_id
    candidates = [Path(f"{stem}{suffix}") for suffix in (".npy", ".npz", ".png")]
    available = [path for path in candidates if path.is_file()]
    if len(available) != 1:
        raise ValueError(f"Expected one saved prediction for {stem}, found {len(available)}")
    path = available[0]
    if path.suffix == ".npy":
        values = np.load(path, allow_pickle=False)
    elif path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as archive:
            values = archive["segs"]
    else:
        with Image.open(path) as image:
            values = np.asarray(image)
    if values.shape != (case.height, case.width) and values.ndim == 3 and 1 in values.shape:
        values = values.squeeze()
    if values.shape != (case.height, case.width):
        raise ValueError(f"{path} has shape {values.shape}, expected {(case.height, case.width)}")
    if path.suffix == ".png" and np.isin(values, [0, 255]).all():
        values = values.astype(np.float32) / 255
    if not np.isfinite(values).all() or values.min() < 0 or values.max() > 1:
        raise ValueError(f"{path} must store finite probabilities or binary masks")
    return values


def score(dataset, predictions, seed, label, out):
    config = config_for_project()
    cases = target_cases(dataset, config)
    masks = {}
    for site, group in cases.groupby("site", sort=False):
        key = "etis" if site == "ETIS" else f"polypgen_{site}"
        paths = experiment.dataset_files(config, key, group.filename, "masks")
        masks.update(zip(group.case_id, paths))
    rows = []
    for case in cases.itertuples(index=False):
        values = load_prediction(predictions, case)
        mask_path = masks[case.case_id]
        with Image.open(mask_path) as mask:
            mask_size = mask.size
        metrics, = experiment.ablation.eval_at_orig(
            [values], [mask_path], [mask_size], out_size=None,
        )
        rows.append(dict(metrics, site=case.site, filename=case.filename, fold=case.fold,
                         group=case.group, seed=seed, variant="candidate"))

    result = pd.DataFrame(rows)
    previous_root = FOLLOWUP / "etis" if dataset == "etis" else CORE
    previous = pd.read_csv(previous_root / f"seed{seed}/per_image.csv", dtype={"filename": str})
    reference = previous[previous.variant.isin(VARIANT_NAMES)].merge(
        cases[["site", "filename", "fold", "group"]],
        on=["site", "filename", "fold"], how="inner", validate="many_to_one",
    )
    if (len(reference) != len(result) * len(VARIANT_NAMES)
            or reference.duplicated(["site", "filename", "variant"]).any()):
        raise ValueError("The saved agreement reference does not cover the same images")
    combined = pd.concat([result, reference], ignore_index=True)
    positives = combined[combined.is_pos]
    overall = combined.groupby(["site", "variant"]).dice.mean().unstack().mean()
    positive = positives.groupby(["site", "variant"]).dice.mean().unstack().mean()
    candidate = positive["candidate"]
    empty = combined[~combined.is_pos].groupby("variant").fp_on_empty.agg(["sum", "count"])
    table = []
    for key, text in {**VARIANT_NAMES, "candidate": label}.items():
        fp = f"{empty.at[key, 'sum']}/{empty.at[key, 'count']}" if key in empty.index else "—"
        table.append((text, f"{positive[key]:.4f}", f"{overall[key]:.4f}", fp))
    low, high = paired_interval(positives, "candidate", "agree_448_448")
    lines = [
        f"# {label} on the {dataset} held-out folds", "",
        f"Seed {seed}, {len(result):,} images. The scoring adapter reads the submitted "
        "predictions on the frozen folds. Adaptation provenance is supplied by the experimenter.",
        "", *markdown_table(["Method", "Positive Dice", "All-image Dice", "Empty false positives"], table),
        f"Paired difference versus two 448 decoders · {100 * (candidate - positive['agree_448_448']):+.2f} "
        f"Dice points (image-group bootstrap 95% interval {100 * low:+.2f} to {100 * high:+.2f}).",
    ]
    out.mkdir(parents=True, exist_ok=True)
    result.to_csv(out / "per_image.csv", index=False)
    (out / "RESULTS.md").write_text("\n".join(lines) + "\n")
    print(f"Scored {len(result)} held-out predictions in {out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="action", required=True)
    staging = subparsers.add_parser("prepare")
    source = subparsers.add_parser("stage-source")
    source.add_argument("--out-dir", type=Path, required=True)
    evaluation = subparsers.add_parser("score")
    for subparser in (staging, evaluation):
        subparser.add_argument("--dataset", choices=("etis", "polypgen"), required=True)
        subparser.add_argument("--out-dir", type=Path, required=True)
    evaluation.add_argument("--predictions", type=Path, required=True)
    evaluation.add_argument("--seed", choices=range(42, 47), type=int, required=True)
    evaluation.add_argument("--label", required=True,
                            help="Label that identifies the submitted model or pipeline variant")
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.dataset, args.out_dir)
    elif args.action == "stage-source":
        stage_source(args.out_dir)
    else:
        score(args.dataset, args.predictions, args.seed, args.label, args.out_dir)


if __name__ == "__main__":
    main()
