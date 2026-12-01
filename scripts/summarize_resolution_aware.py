"""Write a readable comparison from one or more completed resolution-aware runs."""

import argparse
import json
import os
from pathlib import Path
from statistics import mean

import numpy as np
import pandas as pd


METHODS = {
    "source_448": "Source-only 448",
    "uniform": "Uniform self-training",
    "agree_448_448": "Two 448 decoders",
    "symmetric_trio": "Symmetric trio",
    "resolution_aware": "Resolution-aware trio",
}
BASELINE = "source_448"
PAIR = "agree_448_448"
SYMMETRIC = "symmetric_trio"
AWARE = "resolution_aware"
SOURCE_MARGIN = 0.005


def load_results(paths):
    samples, timings, manifests, settings = [], [], [], []
    for path in paths:
        config = json.loads((path / "settings.json").read_text())
        if config["smoke"]:
            raise ValueError(f"{path} contains a smoke run")
        samples.append(pd.read_csv(path / "per_image.csv", dtype={"filename": str}))
        timings.append(pd.read_csv(path / "run_metrics.csv"))
        manifests.append(pd.read_csv(path / "folds.csv", dtype={"filename": str, "group": str}))
        settings.append(config)
    reference = settings[0]
    matching_fields = ("sites", "folds", "source_epochs", "adaptation_steps",
                       "fold_sha256", "checkpoint_signature", "runner_sha256")
    if any(config[key] != reference[key] for config in settings for key in matching_fields):
        raise ValueError("Runs must share sites, folds, training protocol, and fold assignments")
    seeds = [seed for config in settings for seed in config["seeds"]]
    if len(seeds) != len(set(seeds)):
        raise ValueError("Each seed must occur in exactly one input run")

    scores = pd.concat(samples, ignore_index=True)
    units = pd.concat(timings, ignore_index=True)
    manifest = pd.concat(manifests, ignore_index=True).drop_duplicates()
    manifest = manifest[manifest.fold.isin(reference["folds"])]
    if manifest.duplicated(["site", "filename"]).any():
        raise ValueError("Conflicting split assignments")
    scores = scores.merge(manifest[["site", "filename", "fold", "group"]],
                          on=["site", "filename", "fold"], how="left", validate="many_to_one")
    if scores.group.isna().any():
        raise ValueError("Some scored images have no held-out fold assignment")
    if set(scores.variant) != set(METHODS) or set(scores.seed) != set(seeds):
        raise ValueError("Expected all variants and seeds")
    key = ["site", "filename", "seed"]
    if scores.duplicated([*key, "variant"]).any():
        raise ValueError("A seed scores the same image twice for a variant")
    expected_rows = len(seeds) * len(manifest) * len(METHODS)
    if len(scores) != expected_rows:
        raise ValueError(f"Expected {expected_rows} score rows, found {len(scores)}")
    expected_units = len(seeds) * len(reference["sites"]) * len(reference["folds"]) * len(METHODS)
    if len(units) != expected_units or units.duplicated(["site", "fold", "seed", "variant"]).any():
        raise ValueError("Run metrics must cover each site, fold, seed, and method once")
    return scores, units, reference, sorted(seeds)


def paired_interval(positives, variant, comparator):
    paired = positives.pivot(index=["site", "group", "filename", "seed"],
                             columns="variant", values="dice")
    differences = (paired[variant] - paired[comparator]).groupby(
        ["site", "group", "filename"]
    ).mean()
    rng = np.random.default_rng(42)
    center_estimates = []
    for _, center in differences.groupby("site"):
        groups = center.groupby("group").agg(["sum", "count"])
        indices = rng.integers(len(groups), size=(10_000, len(groups)))
        count = groups["count"].to_numpy()[indices].sum(axis=1)
        center_estimates.append(groups["sum"].to_numpy()[indices].sum(axis=1) / count)
    return np.percentile(np.mean(center_estimates, axis=0), (2.5, 97.5))


def markdown_table(headers, rows):
    return [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
        *["| " + " | ".join(map(str, row)) + " |" for row in rows],
        "",
    ]


def dice_points(value):
    return f"{100 * value:+.2f}"


def plot_dice_changes(path, metrics, coverage):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    variants = [key for key in METHODS if key != BASELINE]
    figure, axes = plt.subplots(1, 3, figsize=(13, 4.6), sharey=True)
    colors = ["#6B7B8C", "#287D78", "#3971A8", "#B36238"]
    for axis, (title, metric) in zip(axes, metrics.items()):
        changes = 100 * (metric.loc[variants] - metric[BASELINE])
        bars = axis.barh([METHODS[key] for key in variants], changes, color=colors)
        axis.bar_label(bars, labels=[f"{value:+.2f}" for value in changes], padding=4)
        axis.axvline(0, color="#253847", linewidth=1)
        if title == "Kvasir retention":
            axis.axvline(-100 * SOURCE_MARGIN, color="#777777", linestyle="--", linewidth=1)
        axis.margins(x=0.28)
        axis.set_title(title)
        axis.set_xlabel("Dice points vs. source-only 448")
        axis.set_axisbelow(True)
        axis.grid(axis="x", alpha=0.2)
        for side in ("top", "right", "left"):
            axis.spines[side].set_visible(False)
    axes[0].invert_yaxis()
    figure.suptitle("What changes after adaptation?", fontweight="bold")
    figure.text(0.5, 0.89, coverage, ha="center", color="#405569")
    figure.tight_layout(rect=(0, 0, 1, 0.85))
    figure.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(figure)


def make_report(paths, output, figure=None):
    scores, units, protocol, seeds = load_results(paths)
    positives = scores[scores.is_pos]
    small = positives[positives.gt_area_fraction < 0.01]
    empty = scores[~scores.is_pos]
    target = positives.groupby(["site", "seed", "variant"]).dice.mean()
    target_by_seed = target.groupby(["seed", "variant"]).mean().unstack()
    center_positive = target.groupby(["site", "variant"]).mean().unstack()
    center_all = scores.groupby(["site", "seed", "variant"]).dice.mean().groupby(
        ["site", "variant"]
    ).mean().unstack()
    overall = center_all.mean()
    positive = center_positive.mean()
    small_dice = small.groupby(["site", "seed", "variant"]).dice.mean().groupby(
        ["site", "variant"]
    ).mean().unstack().mean()
    source = units.groupby(["site", "seed", "variant"]).source_val_dice.mean().groupby("variant").mean()
    false_positives = empty.groupby("variant").fp_on_empty.agg(["sum", "count"])
    images = scores[(scores.seed == seeds[0]) & (scores.variant == BASELINE)]
    gate_counts = units[units.variant == AWARE]
    gate_fraction = gate_counts.gate_pixels.sum() / gate_counts.total_pseudo_pixels.sum()

    best_positive = positive.idxmax()
    best_all = overall.idxmax()
    lines = [
        "# Held-out polyp segmentation results", "",
        f"**Coverage** · {', '.join(protocol['sites'])} · "
        f"{len(seeds)} {'seed' if len(seeds) == 1 else 'seeds'} "
        f"({', '.join(map(str, seeds))}) · folds {', '.join(map(str, protocol['folds']))} · "
        f"{len(images):,} held-out images per seed ({int(images.is_pos.sum()):,} with polyps).", "",
        f"**Best positive-image Dice** · {METHODS[best_positive]} at {positive[best_positive]:.4f} "
        f"({dice_points(positive[best_positive] - positive[BASELINE])} Dice points vs. source-only).", "",
        f"**Best all-image Dice** · {METHODS[best_all]} at {overall[best_all]:.4f} "
        f"({dice_points(overall[best_all] - overall[BASELINE])} points vs. source-only).", "",
        f"The resolution-aware trio scored **{dice_points(positive[AWARE] - positive[PAIR])} "
        f"positive-image Dice points** versus the two-448 pair and "
        f"**{dice_points(positive[AWARE] - positive[SYMMETRIC])}** versus the symmetric trio.", "",
        "Positive-image Dice measures mask overlap on images containing a polyp. All-image Dice "
        "also gives a correctly predicted empty image a score of 1. A method can improve all-image "
        "Dice by suppressing empty-frame false positives while losing overlap on positive images.", "",
        "## Overall comparison", "",
        "Dice is on a 0–1 scale. A change of 0.010 is one Dice point. "
        "Each target center has equal weight. Empty-frame counts pool image–seed evaluations.", "",
        *markdown_table(
            ["Method", "Positive Dice", "Δ points", "Centers improved", "All Dice", "Δ points",
             "Small-polyp Dice", "Empty false positives", "Kvasir Dice", "Kvasir Δ points"],
            [
                (label, f"{positive[key]:.4f}", dice_points(positive[key] - positive[BASELINE]),
                 f"{int((center_positive[key] > center_positive[BASELINE]).sum())}/"
                 f"{len(center_positive)}" if key != BASELINE else "—",
                 f"{overall[key]:.4f}", dice_points(overall[key] - overall[BASELINE]),
                 f"{small_dice.get(key, np.nan):.4f}",
                 f"{false_positives.at[key, 'sum']}/{false_positives.at[key, 'count']}"
                 if key in false_positives.index else "—",
                 f"{source[key]:.4f}", dice_points(source[key] - source[BASELINE]))
                for key, label in METHODS.items()
            ],
        ),
        "## Center-by-center positive-image Dice", "",
        *markdown_table(
            ["Center", *METHODS.values(), "Resolution-aware vs. pair (points)"],
            [
                (site, *(f"{row[key]:.4f}" for key in METHODS),
                 dice_points(row[AWARE] - row[PAIR]))
                for site, row in center_positive.iterrows()
            ],
        ),
        "## Center-by-center all-image Dice and false positives", "",
        *markdown_table(
            ["Center", "Source-only all Dice", "Two-448 all Dice", "Symmetric all Dice",
             "Resolution-aware all Dice", "Empty false positives (source / pair / symmetric / aware)",
             "Empty evaluations"],
            [
                (site, *(f"{row[key]:.4f}" for key in (BASELINE, PAIR, SYMMETRIC, AWARE)),
                 " / ".join(str(empty[empty.site.eq(site) & empty.variant.eq(key)].fp_on_empty.sum())
                            for key in (BASELINE, PAIR, SYMMETRIC, AWARE)),
                 int((empty.site.eq(site) & empty.variant.eq(BASELINE)).sum()))
                for site, row in center_all.iterrows()
            ],
        ),
        "## How consistent are the differences?", "",
        "Differences are paired on the same images, folds, and seeds. The 95% bootstrap interval "
        "resamples the recorded image groups within each center, with seed-averaged scores. "
        "Seed wins show how often the macro difference is positive across the selected seeds.", "",
    ]
    comparisons = []
    for variant, comparator in (("uniform", BASELINE), (PAIR, BASELINE),
                                (SYMMETRIC, BASELINE), (AWARE, BASELINE), (SYMMETRIC, PAIR),
                                (AWARE, PAIR), (AWARE, SYMMETRIC)):
        low, high = paired_interval(positives, variant, comparator)
        differences = target_by_seed[variant] - target_by_seed[comparator]
        std = dice_points(differences.std()).lstrip("+") if len(seeds) > 1 else "—"
        comparisons.append((
            f"{METHODS[variant]} vs. {METHODS[comparator]}",
            dice_points(differences.mean()),
            f"{dice_points(low)} to {dice_points(high)}",
            f"{int((differences > 0).sum())}/{len(seeds)}", std,
        ))
    lines.extend(markdown_table(
        ["Comparison", "Δ Dice points", "95% interval (points)", "Seed wins", "Seed SD (points)"],
        comparisons,
    ))
    retain = [METHODS[key] for key in METHODS if key != BASELINE
              and source[key] - source[BASELINE] >= -SOURCE_MARGIN]
    lines.extend([
        "## Source retention and scope", "",
        f"The rule upweighted **{gate_fraction:.2%}** of adaptation pixels. Small polyps have "
        "masks covering less than 1% of the original image.",
        f"Adapted methods within the planned 0.50-point Kvasir margin · "
        f"{', '.join(retain) if retain else 'none in this run'}.", "",
        protocol["split_note"], "",
        f"Training used {protocol['source_epochs']} source epochs and "
        f"{protocol['adaptation_steps']} adaptation updates per fold.", "",
    ])
    audited = [path for path in paths if (path / "gate_audit.csv").is_file()]
    if audited:
        pixels = pd.concat([pd.read_csv(path / "gate_audit.csv") for path in audited])
        lines.extend([
            "## What did the resolution-aware rule boost?", "",
            f"The held-out pixel audit covers {len(audited)} of {len(seeds)} seeds. Precision "
            "counts the share of predicted foreground pixels that were foreground in the mask "
            "on the 256 × 256 grid. Counts pool pixel–image–seed observations.", "",
            *markdown_table(
                ["Image type", "Boosted pixels", "Boosted precision", "Unanimous precision"],
                [
                    (category, f"{rows.boosted_pixels.sum():,}",
                     f"{rows.boosted_true_foreground.sum() / rows.boosted_pixels.sum():.1%}"
                     if rows.boosted_pixels.sum() else "—",
                     f"{rows.unanimous_true_foreground.sum() / rows.unanimous_pixels.sum():.1%}"
                     if rows.unanimous_pixels.sum() else "—")
                    for category, rows in pixels.groupby("category")
                ],
            ),
        ])
    lines.extend([
        "## Inputs", "",
        *[f"- [{path.name} raw run]({os.path.relpath(path / 'RESULTS.md', output.parent)})"
          for path in paths],
        *[f"- [{path.name} pixel audit]({os.path.relpath(path / 'GATE_AUDIT.md', output.parent)})"
          for path in audited],
    ])
    if figure:
        plot_dice_changes(
            figure, {"Polyp-positive images": positive, "All target images": overall,
                     "Kvasir retention": source},
            f"{', '.join(protocol['sites'])} · {len(seeds)} "
            f"{'seed' if len(seeds) == 1 else 'seeds'} · held-out target scoring",
        )
        lines.extend(["", "The dashed line in the Kvasir panel marks the planned 0.50-point margin.",
                      "", f"[Open the Dice comparison figure]({os.path.relpath(figure, output.parent)})"])
    output.write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path, help="Completed run directories")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--figure", type=Path, help="Optional PNG of Dice changes")
    args = parser.parse_args()
    make_report(args.runs, args.out, args.figure)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
