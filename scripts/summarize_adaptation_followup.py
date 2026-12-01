"""Combine the original held-out sweep, published baselines, and the ETIS results."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

if __package__:
    from .summarize_resolution_aware import dice_points, markdown_table, paired_interval
else:
    from summarize_resolution_aware import dice_points, markdown_table, paired_interval


ROOT = Path(__file__).resolve().parents[1]
SEEDS = range(42, 47)
METHODS = {
    "source_448": "Source-only 448",
    "adabn": "AdaBN",
    "offline_tent": "Offline Tent-style",
    "uniform": "Uniform self-training",
    "agree_448_448": "Two 448 decoders",
    "symmetric_trio": "Symmetric trio",
    "resolution_aware": "Resolution-aware trio",
}


def collect(collection, root, core):
    frames, metrics = [], []
    for seed in SEEDS:
        new = root / collection / f"seed{seed}"
        original = core / f"seed{seed}"
        runs = (new, original) if collection == "polypgen" else (new,)
        fold_path = (original / "folds.csv" if collection == "polypgen"
                     else root / "etis_folds.csv")
        fold_ids = pd.read_csv(fold_path, dtype={"filename": str, "group": str})
        rows = pd.concat([pd.read_csv(run / "per_image.csv", dtype={"filename": str})
                          for run in runs], ignore_index=True)
        rows = rows.merge(fold_ids[["site", "filename", "fold", "group"]],
                          on=["site", "filename", "fold"], how="left", validate="many_to_one")
        if (len(rows) != len(fold_ids) * len(METHODS) or rows.group.isna().any()
                or set(rows.seed) != {seed} or set(rows.variant) != set(METHODS)
                or rows.duplicated(["site", "filename", "variant"]).any()):
            raise ValueError(f"Missing or unmatched held-out scores in {collection} seed {seed}")
        units = pd.concat([pd.read_csv(run / "run_metrics.csv") for run in runs], ignore_index=True)
        expected_units = len(fold_ids[["site", "fold"]].drop_duplicates()) * len(METHODS)
        if (len(units) != expected_units
                or units.duplicated(["site", "fold", "variant"]).any()):
            raise ValueError(f"Missing or duplicate fold scores in {collection} seed {seed}")
        frames.append(rows)
        metrics.append(units)
    return pd.concat(frames, ignore_index=True), pd.concat(metrics, ignore_index=True)


def macro(values, column):
    return values.groupby(["site", "seed", "variant"])[column].mean().groupby(
        ["site", "variant"]
    ).mean().unstack().mean()


def summarize(scores, units, name):
    source_name = "source_448"
    positives = scores[scores.is_pos]
    empty = scores[~scores.is_pos]
    positive = macro(positives, "dice")
    all_images = macro(scores, "dice")
    small = macro(positives[positives.gt_area_fraction < 0.01], "dice")
    source = units.groupby(["site", "seed", "variant"]).source_val_dice.mean().groupby("variant").mean()
    fp = empty.groupby("variant").fp_on_empty.agg(["sum", "count"])
    images = scores[scores.seed.eq(42) & scores.variant.eq(source_name)]
    best = positive.idxmax()
    lines = [
        f"## {name}", "",
        f"{len(images):,} held-out images per seed across {images.site.nunique()} "
        f"{'center' if images.site.nunique() == 1 else 'centers'}. "
        f"{int(images.is_pos.sum()):,} positive images and {int((~images.is_pos).sum()):,} empty masks.",
        f"Highest mean positive-image Dice · **{METHODS[best]}**, {positive[best]:.4f} "
        f"({dice_points(positive[best] - positive[source_name])} Dice points vs. source-only).",
        "",
    ]
    lines.extend(markdown_table(
        ["Method", "Positive Dice", "Δ points", "All Dice", "Small-polyp Dice",
         "Empty false positives", "Kvasir Dice", "Kvasir Δ points"],
        [
            (label, f"{positive[key]:.4f}", dice_points(positive[key] - positive[source_name]),
             f"{all_images[key]:.4f}", f"{small.get(key, np.nan):.4f}",
             f"{fp.at[key, 'sum']}/{fp.at[key, 'count']}" if key in fp.index else "—",
             f"{source[key]:.4f}", dice_points(source[key] - source[source_name]))
            for key, label in METHODS.items()
        ],
    ))
    comparisons = []
    for method, comparator in (
        ("adabn", source_name), ("offline_tent", source_name),
        ("agree_448_448", source_name), ("symmetric_trio", source_name),
        ("agree_448_448", "adabn"), ("agree_448_448", "offline_tent"),
        ("resolution_aware", source_name), ("symmetric_trio", "agree_448_448"),
        ("resolution_aware", "agree_448_448"), ("resolution_aware", "uniform"),
        ("resolution_aware", "symmetric_trio"),
    ):
        low, high = paired_interval(positives, method, comparator)
        comparisons.append((f"{METHODS[method]} vs. {METHODS[comparator]}",
                            dice_points(positive[method] - positive[comparator]),
                            f"{dice_points(low)} to {dice_points(high)}"))
    lines.extend(markdown_table(
        ["Paired positive-Dice comparison", "Δ points", "95% interval (points)"], comparisons,
    ))
    if images.site.nunique() > 1:
        by_center = positives.groupby(["site", "seed", "variant"]).dice.mean().groupby(
            ["site", "variant"]
        ).mean().unstack()
        lines.extend(markdown_table(
            ["Center", *METHODS.values()],
            [(site, *(f"{row[key]:.4f}" for key in METHODS)) for site, row in by_center.iterrows()],
        ))
    return lines


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "outputs/14_followup")
    parser.add_argument("--core-dir", type=Path, default=ROOT / "outputs/13_resolution_aware/full_sweep")
    args = parser.parse_args()
    provenance = json.loads((args.out_dir / "etis_provenance.json").read_text())
    lines = [
        "# Published baseline comparison and external validation", "",
        "All comparisons use the saved Kvasir-trained decoders, seeds 42–46, and three held-out "
        "folds. Each adaptation sees only the other two folds. PolypGen retains its original "
        "folds and agreement scores. Dice points are changes on a 0–100 scale, and the PolypGen "
        "average gives each center equal weight.", "",
        "**AdaBN** replaces decoder BatchNorm means and variances with target moments. "
        "**Offline Tent-style** runs 50 Adam updates on BatchNorm affine parameters at "
        "learning rate 0.0001 using binary pixel entropy, then freezes BatchNorm target moments. "
        "This keeps held-out inputs out of its adaptation statistics. "
        "[AdaBN paper](https://arxiv.org/abs/1603.04779) · "
        "[Tent paper](https://arxiv.org/abs/2006.10726)", "",
        "Paired 95% bootstrap intervals resample image groups within each center on "
        "seed-averaged scores. They describe these sampled datasets. Empty false-positive "
        "counts pool image–seed evaluations. Small polyps occupy less than 1% of the image.", "",
    ]
    for collection, name in (("polypgen", "PolypGen C1–C6"), ("etis", "ETIS-Larib external check")):
        lines.extend(summarize(*collect(collection, args.out_dir, args.core_dir), name))
    lines.extend([
        "## ETIS provenance and split limitations", "",
        f"The archive supplied {provenance['images']} matched image–mask pairs. It yielded "
        f"{provenance['groups']} image groups and folds of {provenance['fold_sizes']}. "
        "Decoded-pixel hashes found zero exact matches with Kvasir or PolypGen. "
        "The external folds group exact matches and near-duplicates using a 63-bit DCT hash "
        "distance of at most four. The archive lacks patient and video identifiers, so patient "
        "independence is unverified. All ETIS masks contain polyps, so empty-frame false-positive "
        "rates are unavailable. [Public ETIS archive](https://www.kaggle.com/datasets/nguyenvoquocduong/etis-laribpolypdb)",
        "", "## Commands", "",
        "```bash",
        "curl -fL https://www.kaggle.com/api/v1/datasets/download/nguyenvoquocduong/etis-laribpolypdb "
        "-o data/raw/etis_larib_download.zip",
        "python3 -B scripts/prepare_etis.py --archive data/raw/etis_larib_download.zip "
        "--out-dir outputs/14_followup",
        "# Run once per seed (42–46).",
        "python3 -B scripts/run_adaptation_followup.py --seed 42 --datasets polypgen etis",
        "python3 -B scripts/summarize_adaptation_followup.py",
        "```", "",
    ])
    output = args.out_dir / "REPORT.md"
    output.write_text("\n".join(lines))
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
