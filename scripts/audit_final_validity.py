"""Audit the locked folds and frozen pseudo-labels for the final results package."""

import argparse
import hashlib

import numpy as np
import pandas as pd
import torch

from scripts.cache_extension_features import read_config
from scripts.run_adaptation_followup import source_validation
from scripts.run_confidence_agreement import CORE, write_csv
from scripts.run_dice_extensions import A, E, LO_GRID, ROOT, base_models, predict, target_cache
from scripts.summarize_resolution_aware import markdown_table


OUT = ROOT / "outputs/18_final"
SEEDS = tuple(A.SEEDS)
BUDGETS = (10, 25, 50, 75, 90)
AREA_THRESHOLDS = (0, .0001, .00025, .0005, .001, .0025, .005, .01, .02)


def fold_audit(out):
    manifest = pd.read_csv(CORE / "seed42/folds.csv", dtype={"filename": str})
    for seed in SEEDS:
        other = pd.read_csv(CORE / f"seed{seed}/folds.csv", dtype={"filename": str})
        pd.testing.assert_frame_equal(manifest, other)
    summaries, cases = [], []
    for site, rows in manifest.groupby("site"):
        names, features = E.feature_data(224, f"polypgen_{site}", "filenames", "cls_tokens")
        lookup = pd.Index(names).get_indexer(rows.filename)
        if (lookup < 0).any():
            raise ValueError(f"224 CLS cache is missing held-out images for {site}")
        features = features[lookup].astype(np.float32)
        features /= np.maximum(np.linalg.norm(features, axis=1, keepdims=True), 1e-12)
        similarity = features @ features.T
        np.fill_diagonal(similarity, -np.inf)
        same = rows.fold.to_numpy()[:, None] == rows.fold.to_numpy()
        audited = rows[["site", "filename", "fold", "group", "image_sha256"]].copy()
        for key, eligible in (("adaptation", ~same), ("other_held_out", same)):
            scores = np.where(eligible, similarity, -np.inf)
            values = scores.max(axis=1)
            audited[f"{key}_max_cosine"] = values
            audited[f"{key}_nearest"] = rows.filename.to_numpy()[scores.argmax(axis=1)]
            cuts = np.quantile(values, [0, .05, .25, .5, .75, .95, 1])
            summaries.append({
                "site": site, "comparison": key, "images": len(values),
                **dict(zip(("min", "p05", "p25", "median", "p75", "p95", "max"), cuts)),
                "mean": float(values.mean()), "above_0.95": int((values > .95).sum()),
            })
        cases.append(audited)
    write_csv(pd.concat(cases, ignore_index=True), out / "fold_similarity_per_image.csv")
    write_csv(pd.DataFrame(summaries), out / "fold_similarity_distribution.csv")
    audit_release_metadata(out, manifest)
    print(f"Audited {len(manifest)} locked fold images", flush=True)


def audit_release_metadata(out, manifest):
    raw = ROOT / "data/raw/PolypGen2021_MultiCenterData_v3"
    metadata = sorted((raw / "dataDetails_PolypGen_SingleFrames").glob("*.csv"))
    metadata_rows = [(item.name, len(pd.read_csv(item)), ", ".join(pd.read_csv(item, nrows=0).columns))
                     for item in metadata]
    seq = raw / "sequenceData"
    suffixes = {".jpg", ".jpeg", ".png", ".tif", ".bmp"}
    sequences = [p for p in seq.rglob("*")
                 if p.is_file() and p.suffix.lower() in suffixes and p.parent.name.startswith("images_")]
    names, hashes = set(manifest.filename), set(manifest.image_sha256)
    matches = []
    for path in sequences:
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest in hashes or path.stem in names:
            matching = manifest[(manifest.image_sha256 == digest) | (manifest.filename == path.stem)]
            for row in matching.itertuples():
                matches.append((row.site, row.filename, row.fold, path.relative_to(seq).as_posix(),
                                digest == row.image_sha256, path.stem == row.filename))
    overlap = pd.DataFrame(matches, columns=["site", "filename", "fold", "sequence_path",
                                             "byte_match", "stem_match"])
    write_csv(overlap, out / "fold_sequence_matches.csv")
    groups = manifest.groupby("site").agg(images=("filename", "size"), sha_groups=("group", "nunique"))
    cross_fold = int(manifest.groupby(["site", "image_sha256"]).fold.nunique().gt(1).sum())
    lines = [
        "# PolypGen fold audit", "",
        "Cosine similarity uses normalized DINOv2 ViT-S/14 CLS embeddings from the 224-input cache. "
        "Each row in the per-image file has two nearest neighbors from the same center. "
        "The adaptation pool covers the other two folds. The held-out pool excludes the query image. "
        "The two pools have different sizes. Counts and quantiles use unique images. CI method is inapplicable.", "",
        *markdown_table(["Center", "Images", "SHA-256 groups"],
                        [(site, row.images, row.sha_groups) for site, row in groups.iterrows()]),
        f"Recorded rule · Within-center GroupKFold on byte-identical files. "
        f"Across-fold byte-identical groups = {cross_fold}. All five seeds shared these folds.", "",
        "Single-frame filenames contain center-dependent prefixes and numeric suffixes. "
        "The release provides video IDs through separate sequence directories. "
        "An exact stem and byte-hash join to the supplied sequence images is tabulated below. "
        "Patient-to-single-frame mapping is unverified.", "",
        *markdown_table(["Single-frame metadata file", "Rows", "Columns"], metadata_rows),
        *markdown_table(["Sequence image files searched", "Unique held-out stems matched",
                         "Unique held-out files with exact byte matches"], [
            (len(sequences), overlap.loc[overlap.stem_match.astype(bool), ["site", "filename"]]
             .drop_duplicates().shape[0], overlap.loc[overlap.byte_match.astype(bool), ["site", "filename"]]
             .drop_duplicates().shape[0]),
        ]),
        "[Per-image similarities](fold_similarity_per_image.csv) · "
        "[Center distributions](fold_similarity_distribution.csv) · "
        "[Sequence matches](fold_sequence_matches.csv) · "
        "[PolypGen data paper](https://www.nature.com/articles/s41597-023-01981-y)", "",
    ]
    (out / "FOLD_AUDIT.md").write_text("\n".join(lines))


def calibrate_detection(out, config, device):
    path = out / "detection_threshold.json"
    if path.exists():
        return
    source = source_validation(config)
    masks, areas = [], []
    for seed in SEEDS:
        anchor, _ = base_models(seed, device)
        scores = E.score(anchor, *source, device)
        masks.append(scores.is_pos.to_numpy())
        areas.append((scores.tp + scores.fp).to_numpy() / np.prod(source[2], axis=1))
    positive, area = np.stack(masks), np.stack(areas)
    if not positive.any():
        raise ValueError("Kvasir threshold validation has zero positive masks")
    sensitivities = {str(threshold): float((area[positive] > threshold).mean())
                     for threshold in AREA_THRESHOLDS}
    bound = sensitivities["0"] - .01
    threshold = max(value for value in AREA_THRESHOLDS if sensitivities[str(value)] >= bound)
    E.write_json(path, {
        "area_threshold": threshold,
        "source": "Kvasir validation, 448 source-only, five seeds",
        "criterion": "Largest fixed-grid cutoff losing at most one absolute sensitivity percent versus area > 0",
        "grid_sensitivity": sensitivities,
        "is_positive_images": int(positive[0].sum()),
        "empty_images": int((~positive[0]).sum()),
        "rule": "prediction is positive when full-resolution foreground fraction is strictly above the cutoff",
    })


def precision_cases(out, config, device):
    directory = out / "precision_cases"
    directory.mkdir(exist_ok=True)
    for site in (*E.SITES, "ETIS"):
        path = directory / f"{site}.csv"
        if path.exists():
            continue
        dataset, names, tokens, _, _ = target_cache(site, 42)
        gt = A.load_masks(E.dataset_files(config, dataset, names, "masks"), A.MASK_448).astype(bool)
        rows = []
        for seed in SEEDS:
            anchor, peer = base_models(seed, device)
            probability = predict(anchor, tokens, LO_GRID, device)
            agree = predict(peer, tokens, LO_GRID, device) >= .5
            for index, name in enumerate(names):
                primary = probability[index] >= .5
                actual = gt[index][primary]
                matches = agree[index][primary]
                confidence = 2 * np.abs(probability[index][primary] - .5)
                mixed = confidence * np.where(matches, 1, .5)
                # Seed ties by image so a resumed site generates the same ranks.
                token = f"{site}/{name}/{seed}".encode()
                rng = np.random.default_rng(int.from_bytes(hashlib.sha256(token).digest()[:8], "little"))
                shuffled = rng.permutation(len(actual))
                ranks = {"uniform": shuffled}
                for variant, scores in (("agreement", matches.astype(np.float32)),
                                        ("confidence", confidence), ("combined", mixed)):
                    ranks[variant] = shuffled[np.argsort(-scores[shuffled], kind="stable")]
                for variant, rank in ranks.items():
                    accum = np.r_[0, np.cumsum(actual[rank], dtype=np.int32)]
                    for budget in BUDGETS:
                        retained = int(np.ceil(len(actual) * budget / 100))
                        rows.append((site, name, seed, variant, budget, len(actual),
                                     retained, int(accum[retained])))
        write_csv(pd.DataFrame(rows, columns=["site", "filename", "seed", "variant", "budget",
                                              "available", "retained", "true"]), path)
        print(f"Frozen precision audit completed {site}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["folds", "frozen"], required=True)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.mode == "folds":
        fold_audit(OUT)
    else:
        device = torch.device("cuda")
        config = read_config()
        calibrate_detection(OUT, config, device)
        precision_cases(OUT, config, device)


if __name__ == "__main__":
    main()
