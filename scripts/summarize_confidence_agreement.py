"""Summarize matched-budget confidence and agreement results by dataset."""

import os
from pathlib import Path

if __package__:
    from .summarize_resolution_aware import dice_points, markdown_table, paired_interval
else:
    from summarize_resolution_aware import dice_points, markdown_table, paired_interval


SOURCE = "source_448"
UNIFORM = "uniform"
PAIR = "agree_448_448"
NEW_METHODS = ("confidence", "confidence_agreement")
METHODS = {
    SOURCE: "Source-only",
    UNIFORM: "Uniform self-training",
    PAIR: "Two-decoder agreement",
    NEW_METHODS[0]: "Confidence ranking",
    NEW_METHODS[1]: "Confidence + agreement",
}
SMALL_MASK_FRACTION = 0.01
SOURCE_MARGIN = 0.005


def center_dice(frame):
    by_seed = frame.groupby(["site", "seed", "variant"]).dice.mean()
    return by_seed.groupby(["site", "variant"]).mean().unstack()


def describe_interval(low, high):
    if low > 0:
        return "Favors the new rule"
    if high < 0:
        return "Favors two-decoder agreement"
    return "Interval includes zero"


def dataset_section(dataset, scores, units, audit, seeds):
    positives = scores[scores.is_pos]
    small = positives[positives.gt_area_fraction < SMALL_MASK_FRACTION]
    empty = scores[~scores.is_pos]
    center_positive = center_dice(positives)
    positive = center_positive.mean()
    overall = center_dice(scores).mean()
    small_dice = center_dice(small).mean()
    kvasir = units.groupby(["site", "seed", "variant"]).source_val_dice.mean().groupby("variant").mean()
    misses = small.assign(zero_overlap=small.tp == 0).groupby("variant").zero_overlap.agg(["sum", "size"])
    false_positives = empty.groupby("variant").fp_on_empty.agg(["sum", "size"])
    images = scores[(scores.seed == seeds[0]) & (scores.variant == SOURCE)]
    best = positive.idxmax()
    pair_vs_uniform = positive[PAIR] - positive[UNIFORM]
    pair_vs_confidence = positive[PAIR] - positive[NEW_METHODS[0]]
    combo_vs_pair = positive[NEW_METHODS[1]] - positive[PAIR]
    combo_vs_conf = positive[NEW_METHODS[1]] - positive[NEW_METHODS[0]]
    lines = [
        f"## {dataset}", "",
        f"{len(images):,} held-out images per seed, including {int(images.is_pos.sum()):,} positive "
        f"images and {len(small) // len(METHODS) // len(seeds):,} images with small masks.", "",
        f"**Highest positive-image Dice** · {METHODS[best]} at **{positive[best]:.4f}** "
        f"({dice_points(positive[best] - positive[SOURCE])} points vs. source-only).", "",
        f"**What agreement adds** · Two-decoder agreement scored {dice_points(pair_vs_uniform)} points "
        f"vs. uniform and {dice_points(pair_vs_confidence)} vs. confidence ranking. Combining confidence "
        f"with agreement scored {dice_points(combo_vs_pair)} points vs. two-decoder agreement and "
        f"{dice_points(combo_vs_conf)} vs. confidence ranking.", "",
        *markdown_table(
            ["Method", "Positive Dice", "Δ source (points)", "Δ agreement (points)", "All-image Dice",
             "Small-mask Dice", "Small masks with zero overlap", "Empty frames with false positives",
             "Kvasir Dice", "Δ Kvasir (points)"],
            [(label, f"{positive[method]:.4f}", dice_points(positive[method] - positive[SOURCE]),
              dice_points(positive[method] - positive[PAIR]), f"{overall[method]:.4f}",
              f"{small_dice[method]:.4f}", f"{misses.at[method, 'sum']}/{misses.at[method, 'size']}",
              f"{false_positives.at[method, 'sum']}/{false_positives.at[method, 'size']}"
              if method in false_positives.index else "—",
              f"{kvasir[method]:.4f}", dice_points(kvasir[method] - kvasir[SOURCE]))
             for method, label in METHODS.items()],
        ),
    ]
    paired_rows = []
    for method in NEW_METHODS:
        low, high = paired_interval(positives, method, PAIR)
        paired_rows.append((METHODS[method], dice_points(positive[method] - positive[PAIR]),
                            f"[{dice_points(low)}, {dice_points(high)}]", describe_interval(low, high),
                            dice_points(small_dice[method] - small_dice[PAIR]),
                            "Within margin" if kvasir[method] - kvasir[SOURCE] >= -SOURCE_MARGIN
                            else "Exceeds drop margin"))
    lines.extend([
        "### Paired changes against two-decoder agreement", "",
        *markdown_table(["Method", "Positive Dice Δ", "95% group bootstrap interval", "Interval reading",
                         "Small-mask Dice Δ", "Kvasir retention"],
                        paired_rows),
        "Dice changes are in points. The paired bootstrap first averages per-image differences across "
        "seeds, then resamples image groups within each center. The predefined Kvasir drop margin "
        "is 0.50 Dice points relative to source-only.", "",
        "### Positive-image Dice by center", "",
        *markdown_table(["Center", *METHODS.values()],
                        [(site, *(f"{row[method]:.4f}" for method in METHODS))
                         for site, row in center_positive.iterrows()]),
        "### Are the high-weight foreground pseudo-labels correct?", "",
    ])
    audit_counts = audit.groupby("variant")[["selected_foreground", "true_foreground", "predicted_foreground"]].sum()
    if (audit_counts.selected_foreground.nunique() != 1
            or audit_counts.predicted_foreground.nunique() != 1):
        raise ValueError("Held-out pseudo-label audit must use matched foreground budgets")
    audit_rows = []
    for method in (PAIR, *NEW_METHODS):
        selected, correct, predicted = audit_counts.loc[method]
        precision = f"{correct / selected:.2%}" if selected else "—"
        coverage = f"{selected / predicted:.2%}" if predicted else "—"
        audit_rows.append((METHODS[method], f"{selected:,}", f"{correct:,}", coverage, precision))
    lines.extend([
        *markdown_table(["Ranking", "High-weight foreground pixels", "True foreground pixels",
                         "Share of predicted foreground", "Foreground precision"], audit_rows),
        "The audit re-ranks held-out predictions from the frozen source decoders and compares them "
        "with masks resized to 256 × 256 by nearest neighbor. It measures pseudo-label quality "
        "before adaptation. Held-out masks enter only evaluation.", "",
    ])
    return lines


def write_report(path, scores, units, audit, seeds):
    root = Path(__file__).resolve().parents[1]
    workbook = os.path.relpath(root / "colorectal_polyp_segmentation_literature_review.xlsx", path.parent)
    polypgen = os.path.relpath(root / "outputs/13_resolution_aware/full_sweep/INTERPRETATION.md", path.parent)
    etis = os.path.relpath(root / "outputs/14_followup/REPORT.md", path.parent)
    lines = [
        "# Confidence and agreement ablation", "",
        "**Research question** · Does a second decoder help identify reliable pseudo-label pixels "
        "beyond the source decoder’s own confidence, especially on images with small polyps?", "",
        f"Seeds {', '.join(map(str, seeds))}. Three existing grouped folds per center. "
        "Kvasir-trained 448-input decoders and cached DINOv2 features were reused. Each new "
        "adaptation used 50 steps on the other two folds from the same center and scored the held-out "
        "fold. Positive Dice is the primary endpoint. Dice averages weight centers equally. "
        "A move from 0.68 to 0.70 is +2 Dice points. Counts pool image–seed evaluations.", "",
    ]
    for dataset in ("PolypGen", "ETIS"):
        lines.extend(dataset_section(dataset, scores[scores.dataset == dataset],
                                     units[units.dataset == dataset], audit[audit.dataset == dataset], seeds))
    lines.extend([
        "## What changed in training", "",
        "The primary decoder supplies the same hard 0.5-thresholded mask for all adapted methods. "
        "Uniform self-training weights every pixel equally. Two-decoder agreement assigns weight 1 "
        "to agreeing pixels and 0.1 to disagreements. Confidence ranking orders pixels by "
        "`c = 2 × |p − 0.5|`, where `p` is the primary decoder’s foreground probability. "
        "The combined ranking uses `c × (0.5 + 0.5 × a)`, where `a` is 1 on agreement and 0 "
        "otherwise. High-confidence disagreements can outrank low-confidence agreements.", "",
        "Both new rankings assign weights 1 and 0.1. Within predicted foreground and background, "
        "they assign weight 1 to exactly as many pixels as the agreement rule does. "
        "Agreement determines the quota for the confidence ranking control. The control isolates "
        "ranking by confidence at this budget. The optimizer, number of steps and primary decoder "
        "stay fixed across adapted methods.", "",
        "## Inspiration from the literature workbook", "",
        *markdown_table(
            ["Workbook location", "How it informed the experiment"],
            [
                ("Research Gaps · G8 (row 9), Uncertainty and failure detection",
                 "Compare confidence with agreement at equal high-weight coverage. Measure how often "
                 "the prioritized foreground pixels actually overlap the mask."),
                ("Research Gaps · G3 (row 4), Small and flat polyp segmentation",
                 "Report Dice and zero-overlap counts for positive images with masks under 1% of "
                 "the image. The dataset does not provide morphology labels for this test."),
                ("Research Gaps · G2 (row 3) and G10 (row 11), target access and benchmarking",
                 "Separate source-only from adaptation using unlabeled target folds. Keep the same "
                 "held-out assignments across all methods and report both target datasets."),
                ("Individual Paper Analysis · ID 19 (row 20), [PolypMixNet](https://pubmed.ncbi.nlm.nih.gov/38325216/)",
                 "Its consistency-based use of unlabeled examples motivated the reliability comparison. "
                 "This experiment uses hard pseudo-labels and the existing weighted loss."),
                ("Individual Paper Analysis · ID 12 (row 13), [EFCNet](https://pmc.ncbi.nlm.nih.gov/articles/PMC11997218/)",
                 "Its emphasis on small objects motivated the separate small-mask evaluation."),
                ("Individual Paper Analysis · ID 3 (row 4), [PolypDINO](https://doi.org/10.1007/978-3-031-98694-9_14)",
                 "Its source-only domain generalization setting motivated making target-data access "
                 "explicit when interpreting related work."),
            ],
        ),
        f"[Literature workbook]({workbook}) · [Saved PolypGen comparison]({polypgen}) · [Saved ETIS comparison]({etis})",
        "",
        "## Interpretation limits", "",
        "This follow-up was motivated by the earlier PolypGen small-mask results and reuses those "
        "evaluation folds. The grouped splits control the recorded duplicate groups. Patient "
        "independence is unverified. ETIS has only positive images, so it cannot estimate empty-frame "
        "false positives. Probability margins are used as ranking scores. Calibration and "
        "generalization to new centers would require separate evaluation.", "",
    ])
    temporary = path.with_suffix(".tmp")
    temporary.write_text("\n".join(lines), encoding="utf-8")
    temporary.replace(path)
