"""Update the project results with matched higher-Dice pilot comparisons."""

import argparse
import json
import os
from pathlib import Path

import pandas as pd

from scripts.run_dice_extensions import E, METHODS, OUT, ROOT
from scripts.summarize_resolution_aware import markdown_table, paired_interval


REPORT = ROOT / "outputs/16_confidence_agreement/RESULTS.md"
BASE = ROOT / "outputs/16_confidence_agreement/per_image.csv"
MARKER = "<!-- dice-extensions -->"
KEY = ["site", "seed", "fold", "filename"]
SITES = (*E.SITES, "ETIS")
REFERENCE = ["source_448", "uniform", "agree_448_448"]
METHOD_LABELS = {
    "source_448": "448 source-only",
    "uniform": "448 uniform",
    "agree_448_448": "Two-decoder agreement",
    **METHODS,
}


def percent(value):
    return f"{value:.2%}" if pd.notna(value) else "—"


def dice(rows):
    return rows.groupby(["site", "seed"]).dice.mean().groupby("site").mean().mean()


def pilot_metrics(rows, refs, method):
    paired = rows.merge(refs[KEY + ["dice", "group"]], on=KEY, how="left",
                        validate="one_to_one", suffixes=("", "_ref"))
    if paired.dice_ref.isna().any():
        raise ValueError(f"{method} scored images outside the locked reference folds")
    complete = refs.merge(rows[KEY], on=KEY, how="inner", validate="one_to_one")
    expected = refs.merge(rows[["site", "seed"]].drop_duplicates(), on=["site", "seed"])
    if len(complete) != len(expected):
        raise ValueError(f"{method} has an incomplete center or seed")
    pos = paired[paired.is_pos]
    small = pos[pos.gt_area_fraction < 0.01]
    empty = paired[~paired.is_pos]
    kvasir = paired.groupby(["site", "seed", "fold"]).kvasir_dice.mean().mean() if "kvasir_dice" in paired else None
    interval = "—"
    if pos.seed.nunique() > 1:
        base = pos.assign(dice=pos.dice_ref, variant="agree_448_448")
        low, high = paired_interval(pd.concat((pos, base)), method, "agree_448_448")
        interval = f"[{low:+.2%}, {high:+.2%}]"
    return (
        percent(dice(pos)), percent(dice(pos.assign(dice=pos.dice_ref))),
        interval,
        percent(dice(small)), f"{int((small.tp == 0).sum())}/{len(small)}" if len(small) else "—",
        f"{int((small.tp + small.fp == 0).sum())}/{len(small)}" if len(small) else "—",
        f"{int(empty.fp_on_empty.sum())}/{len(empty)}" if len(empty) else "—", percent(kvasir),
    )


def update(report, output):
    refs = pd.read_csv(BASE, dtype={"filename": str})
    core = refs[refs.variant.isin(REFERENCE)]
    data = {}
    for method in METHODS:
        frames = [pd.read_csv(path, dtype={"filename": str})
                  for path in sorted((output / method).glob("seed*/*.csv"))]
        if frames:
            data[method] = pd.concat(frames, ignore_index=True)
    detail = []
    for dataset in ("PolypGen", "ETIS"):
        for method, name in METHODS.items():
            if method not in data:
                continue
            frame = data[method]
            candidate = frame[frame.site.eq("ETIS") == (dataset == "ETIS")]
            if candidate.empty:
                continue
            coverage = candidate.groupby("seed").site.agg(lambda values: tuple(sorted(set(values))))
            widest = max(coverage, key=len)
            completed = coverage.index[coverage.map(lambda sites: sites == widest)]
            candidate = candidate[candidate.seed.isin(completed)]
            sites = ", ".join(site for site in SITES if site in set(candidate.site))
            seeds = ", ".join(map(str, sorted(candidate.seed.unique())))
            pair = core[core.variant == "agree_448_448"]
            detail.append((dataset, name, sites, seeds, *pilot_metrics(candidate, pair, method)))

    first_seed = core[(core.seed == 42) & core.is_pos]
    scores = {}
    five_seed_scores = {}
    for method in (*REFERENCE, *METHODS):
        frame = first_seed[first_seed.variant == method] if method in REFERENCE else data.get(method)
        if frame is None:
            continue
        scores[method] = frame[(frame.seed == 42) & frame.is_pos].groupby("site").dice.mean()
        complete = core[core.variant == method] if method in REFERENCE else frame
        by_site = complete[complete.is_pos].groupby(["site", "seed"]).dice.mean().unstack()
        by_site = by_site.reindex(columns=E.ablation.SEEDS).dropna()
        if not by_site.empty:
            five_seed_scores[method] = by_site.mean(axis=1)
    site_rows = [(METHOD_LABELS[method], *(percent(by_site.get(site)) for site in SITES))
                 for method, by_site in scores.items()]
    five_seed_rows = [(METHOD_LABELS[method], *(percent(by_site.get(site)) for site in SITES))
                      for method, by_site in five_seed_scores.items()]

    details_path = output / "comparison_notes.json"
    note_rows = json.loads(details_path.read_text()) if details_path.is_file() else {}
    findings = note_rows.pop("findings", [])
    relative = os.path.relpath(output, report.parent)
    lines = [
        MARKER, "",
        "## Higher-Dice experiments", "",
        "These follow-ups use the original grouped folds and the original-resolution Dice scorer. "
        "Each adaptation uses unlabeled images from the other two folds. The 50-step adaptation "
        "budget is shared, and target masks are read for scoring. The 672 repair threshold is "
        "chosen once using Kvasir validation. Positive Dice averages centers equally. "
        "For rows covering a subset of centers, the reference uses the same images and seeds. "
        "Multi-seed intervals are paired 95% bootstraps over image groups within each center. "
        "Interval values are absolute Dice differences on the percentage scale.", "",
        "**BiomedParse data exposure.** Microsoft's public dataset inventory includes PolypGen. "
        "The PolypGen teacher and student pilot scores can reflect that exposure, and individual "
        "frame membership is unverified. The ETIS comparison uses an externally pretrained teacher. "
        "ETIS exposure is unverified. [Microsoft data inventory]"
        "(https://huggingface.co/datasets/microsoft/BiomedParseData)", "",
        *(["### Main findings", "", *[f"- {finding}" for finding in findings], ""] if findings else []),
        *markdown_table(
            ["Dataset", "Method", "Centers", "Seeds", "Positive Dice", "Matched agreement", "95% gain interval",
             "Small-mask Dice", "Small masks with zero overlap", "Empty predictions on small masks",
             "Empty-frame false positives", "Kvasir Dice"],
            detail,
        ),
        "### Five-seed Dice by center", "",
        *markdown_table(["Method", *SITES], five_seed_rows),
        "### Seed 42 by center", "",
        *markdown_table(["Method", *SITES], site_rows),
        "### Variants and literature", "",
        "- **672 and mask repair.** A 672-input source model supplies a second mask. "
        "The repair rule adds missing foreground when the original and horizontally flipped 672 "
        "views agree above the source-calibrated threshold. Both mask replacement arms train the "
        "448 decoder with the original two-decoder disagreement weights. "
        "[High-resolution domain adaptation](https://arxiv.org/abs/2204.13132)",
        "- **LoRA.** Rank-8 adapters in the last four DINOv2 attention blocks and the existing decoder "
        "are trained on Kvasir. The adapted variant checks its pseudo-labels against the saved "
        "independent 448 decoder on the original features. "
        "[PolypDINO](https://doi.org/10.1007/978-3-031-98694-9_14)",
        "- **Appearance consistency.** The student sees both a clean and a brightness/contrast-altered "
        "view with the same pseudo-mask, weights, and 50-step budget. "
        "[PolypMixNet](https://pubmed.ncbi.nlm.nih.gov/38325216/) · "
        "[UniMatch](https://arxiv.org/abs/2208.09910)",
        "- **RPG-SAM.** The authors' predictor uses one fixed labeled Kvasir training image. "
        "Its masks are scored directly and also used as pseudo-labels for the 448 decoder. "
        "[Paper](https://papers.miccai.org/miccai-2026/0907-Paper2529.html) · "
        "[Authors' code](https://github.com/AlwaysHF/RPG-SAM)",
        "- **RPANet port.** The region contrastive objective and current/previous-logit pseudo-label "
        "fusion use the existing binary DINOv2 decoder and the local 50-step protocol. "
        "[RPANet paper](https://arxiv.org/abs/2308.06665)",
        "- **Tell2Adapt-style RGB port.** The local experiment uses the canonical endoscopy prompt, "
        "the 2D BiomedParse v1 teacher, and the existing DINOv2 student. The paper uses an nnU-Net "
        "student and an additional visual plausibility refinement stage. "
        "[Tell2Adapt paper](https://arxiv.org/abs/2603.05012)", "",
        "The 672 and mask-repair experiment addresses G3 (small polyps). The teacher and "
        "perturbation studies address G8 (prediction reliability). The fixed target folds and "
        "one-shot support disclosure address G2 and G10 (target access and reproducibility). "
        "[Literature workbook](../../colorectal_polyp_segmentation_literature_review.xlsx)", "",
    ]
    if note_rows:
        lines.extend(["### Run notes", "", *[f"- {text}" for text in note_rows.values()], ""])
    lines.append(f"[Run outputs and logs]({relative})")
    original = report.read_text().split(MARKER)[0].rstrip()
    temporary = report.with_suffix(".extension.tmp")
    temporary.write_text(original + "\n\n" + "\n".join(lines) + "\n")
    temporary.replace(report)
    print(f"Updated {report} with {len(detail)} dataset comparisons", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=REPORT)
    parser.add_argument("--out-dir", type=Path, default=OUT)
    args = parser.parse_args()
    update(args.results, args.out_dir)


if __name__ == "__main__":
    main()
