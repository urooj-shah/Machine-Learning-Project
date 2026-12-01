"""Write the standalone Markdown report for the current recall study results."""

import itertools
import numpy as np
import pandas as pd

from scripts.make_final_tables import IMAGE, load_scores, read
from scripts.recall_metrics import OUT, from_counts, summarize
from scripts.run_confidence_agreement import write_csv
from scripts.run_final_confirmation import ARMS
from scripts.summarize_recall_study import COHORTS, folders, read_stage


LABELS = {
    "source_448": "448 source-only",
    "uniform": "Uniform self-training",
    "agree_448_448": "Two-decoder agreement",
    "confidence": "Confidence weights",
    "resolution_average": "448 + 672 probability average",
    "stable_repair": "Stable foreground addition",
    "lora_agreement": "LoRA + agreement",
    "target_supervised": "Supervised target diagnostic",
    "repair_add": "Addition only",
    "repair_remove": "Removal only",
    "repair_bidir": "Bidirectional repair",
    "repair_asymmetric": "Asymmetric repair",
    "repair_feature": "Addition with patch-feature check",
    "repair_asymmetric_tv3_l2sp_0.01": "Asymmetric repair + Tversky (0.3/0.7) + L2SP (0.01)",
    "coverage_confidence_adaptive": "Adaptive confidence quota",
    "coverage_confidence_equal_budget": "Fixed confidence quota, same pixel count",
    "agree_directional_boundary": "Agreement + directional boundary loss",
    "agree_reliable_boundary": "Agreement + reliable boundary loss",
    "repair_reliable_boundary": "Stable repair + reliable boundary loss",
    "archived_checkpoint": "Archived source checkpoint",
    "source_continuation_dice": "Continued with BCE + Dice",
    "source_continuation_boundary": "Continued with BCE + Dice + boundary loss",
}
DATASETS = tuple(COHORTS)
PILOTS = ("C4", "C5", "ETIS")


def label(name):
    if name in LABELS:
        return LABELS[name]
    base, delimiter, alpha = name.rpartition("_tv")
    if delimiter and alpha in {"2", "3", "4", "5"}:
        fp = int(alpha) / 10
        return f"{label(base)} + Tversky ({fp:.1f}/{1-fp:.1f})"
    if name.startswith("coverage_"):
        _, rank, fraction = name.split("_")
        return f"{rank.capitalize()}, {fraction}%"
    if name.startswith("agree_l2sp_"):
        return f"Agreement + L2SP ({name.removeprefix('agree_l2sp_')})"
    return name.replace("_", " ")


def percent(value):
    return "—" if pd.isna(value) else f"{100*value:.2f}%"


def points(value):
    return "—" if pd.isna(value) else f"{100*value:+.2f}"


def table(columns, rows):
    return "\n".join(["| " + " | ".join(columns) + " |", "| " + " | ".join(["---"] * len(columns)) + " |",
                      *["| " + " | ".join(map(str, row)) + " |" for row in rows]])


def section(lines, title, *paragraphs):
    lines.extend((f"## {title}", *paragraphs))


def optional(path):
    return read(path) if path.is_file() else pd.DataFrame()


def core_ap(archive):
    scored = [frame[frame.seed.eq(42) & frame.variant.isin(ARMS)] for stage in ("frozen", "replay")
              if (frame := read_stage(stage)) is not None]
    matched = pd.concat(scored, ignore_index=True)
    original = archive[archive.seed.eq(42)]
    keys = ["dataset", "site", "seed", "filename", "fold", "variant"]
    check = matched.merge(original[keys + ["dice", "tp", "fp", "fn"]], on=keys, validate="one_to_one",
                          suffixes=("", "_archive"))
    if len(check) != len(matched):
        raise ValueError("AP replay contains images outside the original evaluation")
    check["replay_dice_delta"] = check.dice - check.dice_archive
    check["abs_replay_delta"] = check.replay_dice_delta.abs()
    check["counts_match"] = ((check.tp == check.tp_archive) & (check.fp == check.fp_archive) & (check.fn == check.fn_archive))
    summary = summarize(check, False)
    verifications = check.groupby(["dataset", "variant"]).agg(
        replay_max_abs_image_dice_delta=("abs_replay_delta", "max"),
        replay_mean_abs_image_dice_delta=("abs_replay_delta", "mean"),
        replay_image_count_exact_confusion_fraction=("counts_match", "mean"),
        replay_centers=("site", "nunique")).reset_index()
    summary = summary.merge(verifications, on=["dataset", "variant"], validate="one_to_one")
    summary["complete_centers"] = summary.replay_centers.eq(summary.dataset.map(COHORTS))
    write_csv(summary, OUT/"core_seed42_ap.csv")
    return summary[summary.complete_centers].set_index(["dataset", "variant"])


def archived_summary(lines, archive):
    ap = core_ap(archive)
    core = read(OUT/"archived_summary.csv").set_index(["dataset", "variant"])
    small = read(OUT/"archived_by_size.csv")
    metrics = ("dice", "iou", "precision", "recall", "f2", "sensitivity", "specificity", "zero_overlap", "localized_iou10")
    section(lines, "Results on the four target datasets",
            "Thresholded scores below come from five archived seeds. AP is reported for seed 42 on the 256 × 256 grid. "
            "The average of original-resolution image Dice remains the original primary endpoint. All new endpoints and runs are exploratory.")
    for dataset in DATASETS:
        items = []
        for arm in ARMS:
            record = core.loc[(dataset, arm)]
            replay = ap.loc[(dataset, arm)] if (dataset, arm) in ap.index else None
            value = replay.ap_native if replay is not None else np.nan
            items.append([label(arm), *(percent(record[m]) for m in metrics), percent(value)])
        lines.extend((f"### {dataset}", table(
            ["Method", "Dice", "IoU", "Precision", "Recall", "F2", "Sensitivity", "Specificity", "Zero overlap",
             "IoU ≥ 0.10", "AP (42)"], items)))
    lines.append("The prior corrected confidence-versus-agreement comparison missed its criterion on PolypGen, ETIS and ClinicDB. "
                 "The ETIS repair comparison had adjusted p = 0.07095, and the ClinicDB LoRA comparison had adjusted p = 0.1885. "
                 "The original PolypGen comparisons are retrospective, and the ColonDB analysis is exploratory. "
                 "[Original comparison outcomes](../18_final/FINAL_RESULTS.md)")
    lines.append("### Small polyps")
    items = []
    for dataset, arm in itertools.product(DATASETS, ARMS):
        s = small[(small.dataset == dataset) & (small.variant == arm) & (small.mask_size == "<1%")].iloc[0]
        items.append([dataset, label(arm), s.n_images, *(percent(s[m]) for m in ("dice", "precision", "recall", "f2", "zero_overlap"))])
    lines.append(table(["Dataset", "Method", "Images", "Dice", "Precision", "Recall", "F2", "Zero overlap"], items))
    lines.append("[All-image Dice, metric counts and seed coverage](archived_summary.csv) · "
                 "[Per-center scores](archived_per_center.csv) · [Size strata](archived_by_size.csv) · "
                 "[Center by size](archived_center_by_size.csv) · [AP replay verification](core_seed42_ap.csv)")


def diagnosis(lines, archive):
    audit = read(OUT/"decoder_audit_summary.csv")
    core = archive[archive.dataset.eq("PolypGen") & archive.is_pos]
    narrow = core[core.gt_area_fraction.lt(.01)]
    cases = matched_transition_summary(archive)
    source, lora = (core[core.variant.eq(arm)] for arm in ("source_448", "lora_agreement"))
    small_misses = narrow.groupby(["variant", "site", "filename"]).zero_overlap.min().groupby("variant").sum()
    section(lines, "Why agreement misses small polyps",
            f"With equal weight per positive PolypGen image, source-only and LoRA + agreement sensitivity is "
            f"{percent(source.sensitivity.mean())} and {percent(lora.sensitivity.mean())}. The results tables use equal-center "
            "weighting, which gives a small center the same influence as a large one. On the same 123 small-polyp images, "
            f"the source decoder missed {int(small_misses.source_448)} images in all five seeds, and LoRA + agreement missed "
            f"{int(small_misses.lora_agreement)}. A miss here means zero overlap.")
    audits = audit[audit.site.isna()]
    lines.append(table(["Dataset", "Seed count", "Both wrong on FG", "If independent", "FG error φ", "BG error φ",
                        "Assigned FG high weight", "True share of added FG"], (
        [r.dataset, r.seeds, percent(r.fg_both_wrong_rate), percent(r.fg_both_wrong_independent_rate),
         f"{r.fg_error_phi:.2f}", f"{r.bg_error_phi:.2f}", percent(r.high_weight_foreground_fraction),
         percent(r.repair_added_precision)] for r in audits[audits["size"].eq("all")].itertuples())))
    lines.append("The pixel audit pools native-grid pixels over image–seed evaluations. Foreground (FG) errors are false negatives and "
                 "background (BG) errors are false positives. φ is Pearson correlation between the two binary error indicators, "
                 "conditioned on foreground or background. Shared errors can reflect common features, common training data and correlated "
                 "image difficulty. Two correlated decoders often give high weight to the same error.")
    lines.append(table(["Dataset", "Small anchor misses", "Small misses by both", "Small anchor misses localized by 672",
                        "True share of additions on small-polyp images"], (
        [r.dataset, r.anchor_zero_overlap, r.both_zero_overlap, r.missed_by_448_localized_by_672,
         percent(r.repair_added_precision)] for r in audits[audits["size"].eq("<1%")].itertuples())))
    lines.append("Counts in the preceding table are image–seed evaluations. The full-resolution 672 source model can find some "
                 "polyps missed by 448. Stable additions can also contribute many incorrect pixels, particularly in small-polyp images.")
    pg = cases[cases.dataset.eq("PolypGen") & cases["size"].eq("all positive")].set_index("variant")
    lines.append(table(["PolypGen comparison vs source", "Dice gain from previously localized", "Recovered",
                        "Lost", "Total Dice change (pp)"], (
        [label(arm), *(points(pg.loc[arm, col]) for col in ("localized_by_both", "recovered", "lost", "total"))]
        for arm in ARMS if arm != "source_448")))
    lines.append("These contributions divide the Dice change by all positive images in each center. "
                 "Segmentation of images both methods already localized can raise aggregate Dice while missed cases persist.")
    ranking = read(OUT/"archived_precision_recall_coverage.csv")
    pg_rank = ranking[(ranking.dataset == "PolypGen") & ranking["size"].eq("all") & ranking.budget.isin((10, 90)) &
                      ranking.variant.isin(("confidence", "agreement", "uniform"))]
    lines.append(table(["PolypGen ranking", "Quota", "Retained precision", "Retained recall"], (
        [r.variant, f"{r.budget}%", percent(r.precision), percent(r.recall)] for r in pg_rank.itertuples())))
    lines.append("Low coverage makes trusted pixels more reliable, but it also leaves most annotated foreground outside the high-weight set. "
                 "The trust fraction applies within the already-predicted foreground, so none of these rankings add a missed region.")
    lines.append("[Decoder reliability and correlated errors by center](decoder_audit_summary.csv) · "
                 "[Miss and recovery contributions](dice_transition_contributions.csv) · "
                 "[Ranking precision, recall and coverage](archived_precision_recall_coverage.csv)")


def matched_transition_summary(archive):
    keys = ["dataset", "site", "filename", "seed", "fold"]
    positive = archive[archive.is_pos]
    source = positive[positive.variant.eq("source_448")]
    joined = positive.merge(source[keys + ["tp", "dice"]], on=keys, validate="many_to_one", suffixes=("", "_src"))
    cases = []
    for size, rows in (("all positive", joined), ("<1%", joined[joined.gt_area_fraction.lt(.01)])):
        lowmiss = rows.tp_src.eq(0)
        newmiss = rows.tp.eq(0)
        delta = rows.dice - rows.dice_src
        participants = rows.assign(localized_by_both=delta.where(~lowmiss & ~newmiss, 0),
                                   recovered=delta.where(lowmiss & ~newmiss, 0),
                                   lost=delta.where(~lowmiss & newmiss, 0), total=delta)
        metrics = ["localized_by_both", "recovered", "lost", "total"]
        by_center = participants.groupby(["dataset", "variant", "site"])[metrics].mean()
        cases.append(by_center.groupby(["dataset", "variant"])[metrics].mean().reset_index().assign(size=size))
    result = pd.concat(cases, ignore_index=True)
    write_csv(result, OUT/"dice_transition_contributions.csv")
    return result


def diagnostic(lines, archive, intervals):
    result = optional(OUT/"diagnostic/summary.csv")
    if result.empty:
        return
    scores = read_stage("diagnostic")
    small = summarize(scores, False, True)
    original = summarize(archive[archive.seed.eq(42) & archive.variant.eq("source_448")], False, True)
    rows = []
    for dataset in DATASETS:
        a = original[original.dataset.eq(dataset) & original.mask_size.eq("<1%")].iloc[0]
        b = small[small.dataset.eq(dataset) & small.mask_size.eq("<1%")].iloc[0]
        ci = intervals[(intervals.stage == "diagnostic") & (intervals.dataset == dataset)
                       & (intervals.metric == "dice") & (intervals["size"] == "<1%")].iloc[0]
        rows.append([dataset, int(b.n_images), percent(a.dice), percent(b.dice), points(ci.delta),
                     f"[{points(ci.ci_low)}, {points(ci.ci_high)}]",
                     f"{percent(a.zero_overlap)} → {percent(b.zero_overlap)}"])
    section(lines, "Diagnostic with labeled fitting masks",
            "The diagnostic fine-tunes the same 448 decoder with full masks on two adaptation folds and evaluates on the third. "
            "The original frozen DINOv2 features and 50-update budget are the same. A large gap shows that the features allow "
            "substantially better predictions with better supervision. The diagnostic also changes label access, so it is unsuitable "
            "as an unsupervised deployment method.",
            table(["Dataset", "Small images", "Source Dice", "Supervised Dice", "Δ Dice (pp)", "95% CI (pp)", "Zero overlap"], rows),
            "[All diagnostic metrics](diagnostic/summary.csv) · [Size strata](diagnostic/by_size.csv)")


def pilots(lines, stage, title, explanation):
    result = optional(OUT/stage/"per_center.csv")
    section(lines, title, explanation)
    if result.empty:
        lines.append("No completed site was available when this report was generated.")
        return
    if stage == "coverage":
        metrics = ("dice", "recall", "f2")
    elif stage == "boundary":
        metrics = ("dice", "recall", "f2", "boundary_f1_native")
    else:
        metrics = ("dice", "precision", "recall", "f2", "localized_iou10")
    headings = {"dice": "Dice", "precision": "Precision", "recall": "Recall", "f2": "F2",
                "localized_iou10": "IoU ≥ 0.10", "boundary_f1_native": "Boundary F1", "kvasir_dice": "Kvasir Dice"}
    only = result[result.site.isin(PILOTS)]
    for site in PILOTS:
        status = only[only.site.eq(site)]
        if status.empty:
            continue
        if stage in ("retention", "retention_repair"):
            fields = (*metrics, "kvasir_dice")
        else:
            fields = metrics
        lines.extend((f"### {site}", table(["Method", *[headings[m] for m in fields]],
            ([label(r["variant"]), *(percent(r[m]) for m in fields)] for r in status.to_dict("records")))))
    links = [f"[Per-center metrics]({stage}/per_center.csv)", f"[Small-polyps and other strata]({stage}/by_size.csv)"]
    if (OUT/stage/"kvasir_retention_by_seed.csv").exists():
        links.append(f"[Seed-matched Kvasir changes]({stage}/kvasir_retention_by_seed.csv)")
    if (OUT/stage/"pseudo_label_summary.csv").exists():
        links.append(f"[Pseudo-label precision, recall and coverage]({stage}/pseudo_label_summary.csv)")
    lines.append(" · ".join(links))


def repeat_results(lines, intervals):
    result = optional(OUT/"repeat/summary.csv")
    section(lines, "Five-seed repeat and computational costs",
            "The named representative settings are fixed in the plan. Only complete dataset × method combinations belong in the repeat table. "
            "The repeat uses the previously examined cohorts and constitutes an internal robustness check.")
    if not result.empty:
        comparison = intervals[intervals.stage.eq("repeat")].set_index(["dataset", "variant", "size", "metric"])
        kept = result[(result.centers_evaluated == result.dataset_centers) & result.seeds.eq("42,43,44,45,46") &
                      (result.image_seed_evals == 5*result.n_images)]
        items, tiny = [], []
        small = read(OUT/"repeat/by_size.csv")
        small = small[small.mask_size.eq("<1%")].set_index(["dataset", "variant"])
        for r in kept.itertuples():
            d = comparison.loc[(r.dataset, r.variant, "all positive", "dice")]
            recall = comparison.loc[(r.dataset, r.variant, "all positive", "recall")]
            items.append([r.dataset, label(r.variant), percent(r.dice), percent(r.recall), percent(r.f2),
                          label(d.reference), f"{points(d.delta)} [{points(d.ci_low)}, {points(d.ci_high)}]",
                          f"{points(recall.delta)} [{points(recall.ci_low)}, {points(recall.ci_high)}]"])
            local = small.loc[(r.dataset, r.variant)]
            delta = comparison.loc[(r.dataset, r.variant, "<1%", "recall")]
            tiny.append([r.dataset, label(r.variant), int(local.n_images), percent(local.dice), percent(local.recall),
                         percent(local.f2), percent(local.zero_overlap), label(delta.reference),
                         f"{points(delta.delta)} [{points(delta.ci_low)}, {points(delta.ci_high)}]"])
        if items:
            lines.append(table(["Dataset", "Method", "Dice", "Recall", "F2", "Reference",
                                "Δ Dice and 95% CI (pp)", "Δ Recall and 95% CI (pp)"], items))
            lines.extend(("### Five-seed small-polyp outcomes",
                          table(["Dataset", "Method", "Images", "Dice", "Recall", "F2", "Zero overlap", "Reference",
                                 "Δ Recall and 95% CI (pp)"], tiny)))
            lines.append("[Scores per center and seed](repeat/per_center_seed.csv) · [Repeat small-polyps and other strata](repeat/by_size.csv) · "
                         "[Repeat Kvasir retention](repeat/kvasir_retention_by_seed.csv)")
    if (OUT/"costs_by_fold.csv").exists():
        data = read(OUT/"costs_by_fold.csv")
        data["cached_ms_per_image"] = data.decoder_eval_seconds / data.eval_images * 1000
        data["peak_mib"] = data.peak_cuda_allocated_bytes / 2**20
        data["reused"] = data.reused_from.notna() if "reused_from" in data else False
        result = data.groupby("stage").agg(runs=("seed", "size"), reused=("reused", "sum"), seconds=("train_seconds", "median"),
                                           peak=("peak_mib", "median"), params=("trainable_decoder_parameters", "median"),
                                           ms=("cached_ms_per_image", "median"))
        lines.append(table(["Stage", "New fits", "Reused fits", "Median fit seconds", "Median allocated MiB", "Trainable decoder params",
                            "Cached decoder ms/image"], ([r.Index, r.runs-r.reused, r.reused, f"{r.seconds:.2f}", f"{r.peak:.0f}", f"{r.params:,.0f}",
                                                           f"{r.ms:.2f}"] for r in result.itertuples())))
        lines.append("Decoder timing on cached features covers the decoder batch forward and transfer. Historical end-to-end 448 "
                     "timing includes DINOv2 feature extraction. The repair, coverage and L2SP experiments still deploy the same "
                     "448 backbone and convolutional decoder. Higher-resolution or peer passes affect adaptation-time costs. "
                     "[Fold costs](costs_by_fold.csv) · [Previous end-to-end L4 profiles](../18_final/cost_profiles.csv)")


def related_summary(lines, archive):
    local_names = {
        "adabn": "AdaBN",
        "offline_tent": "Offline Tent-style",
        "rpanet_port": "RPANet loss port",
        "rpg_sam": "RPG-SAM, one labeled Kvasir support image",
        "rpg_sam_adapt": "Decoder fit on RPG-SAM masks",
        "tell2adapt_rgb_port": "Tell2Adapt-style RGB port",
        "biomedparse_rgb": "BiomedParse directly on RGB",
    }
    data = load_scores()
    data = data[data.variant.isin(local_names)]
    data = data.merge(archive.drop_duplicates(IMAGE)[IMAGE + ["pixels"]], on=IMAGE, validate="many_to_one")
    summary = summarize(from_counts(data), False)
    coverage = data.groupby(["dataset", "variant"]).site.apply(lambda s: ", ".join(sorted(s.unique())))
    summary = summary.merge(coverage.rename("sites"), on=["dataset", "variant"], validate="one_to_one")
    write_csv(summary, OUT/"related_local_baselines.csv")
    section(lines, "Previously evaluated related baselines",
            "The saved local baselines use the archived evaluation protocol on the listed sites. The table labels ports and external supervision. "
            "The core table above includes the directly matched source-free controls.",
            table(["Dataset", "Sites", "Method", "Seeds", "Dice", "Recall", "F2"], (
                [r.dataset, r.sites, local_names[r.variant], r.seeds, percent(r.dice), percent(r.recall), percent(r.f2)]
                for r in summary.itertuples())),
            "[Local baseline metrics](related_local_baselines.csv) · [Previous comparison inventory](../18_final/comparison_inventory.csv)")


def main():
    lines = ["# Recall and small-polyps study", (OUT/"VERDICT.md").read_text().strip() if (OUT/"VERDICT.md").exists() else
             "This report consolidates the archived metrics and the completed recall-study experiments."]
    archive = read(OUT/"archived_per_image.csv")
    intervals = read(OUT/"paired_comparisons.csv")
    archived_summary(lines, archive)
    diagnosis(lines, archive)
    diagnostic(lines, archive, intervals)
    for stage, name, explanation in (
        ("tversky", "Tversky loss and false negative penalties",
         "Each four-arm comparison keeps weighted BCE fixed. α and β penalize false positives and false negatives in the "
         "soft overlap term. The tv5 control uses the exact old weighted Dice loss. tv4, tv3 and tv2 use α of 0.4, 0.3 and 0.2."),
        ("lora_tversky", "Targeted LoRA loss check",
         "This seed-42 check applies the same 0.3/0.7 loss to the LoRA source features. The LoRA encoder remains frozen while the decoder adapts."),
        ("repair", "Cross-resolution mask repair",
         "Stable 672 original and flip predictions propose added pixels. Removal uses the maximum high-resolution score to "
         "require that both views reject the pixel. Asymmetric removal and the feature-similarity gate are calibrated on Kvasir. "
         "The cosine gate compares patch features to image-specific foreground and background prototypes."),
        ("coverage", "Matched and adaptive foreground coverage",
         "Coverage sets the fraction of the anchor's predicted foreground that receives weight 1. Remaining predicted foreground "
         "receives 0.1, background receives 1, and weights are divided by their batch mean. Confidence, agreement and random "
         "choices have identical quotas. The adaptive policy sets image quotas of 25%, 50% or 75% using Kvasir-calibrated "
         "confidence and agreement cutoffs. Its global confidence control keeps exactly the same number of pixels."),
        ("retention", "Source-weight regularization",
         "L2SP adds λ times the squared change in trainable decoder parameters. The target fits need the source checkpoint "
         "for the penalty. Kvasir validation is scored for reporting. The earlier retention limit is a 0.50-point Dice drop."),
        ("retention_repair", "Repair and source-retention penalty together",
         "The joint pilot uses the 0.01 penalty, which preserved the most Kvasir Dice at every pilot site and met the retention margin on C5. "
         "It keeps the Kvasir-calibrated repair unchanged and compares against the same asymmetric 0.3/0.7 arm without L2SP."),
        ("boundary", "Boundary supervision",
         "The lightweight decoder supplies binary logits to a local directional loss inspired by Active Boundary Loss (ABL). "
         "The reliable version gates locations whose nearest pseudo-label boundary has a stable surrounding neighborhood. "
         "Boundary F1 uses a two-pixel tolerance on the 256 grid. A positive image with empty prediction receives zero."),
    ):
        pilots(lines, stage, name, explanation)
    repeat_results(lines, intervals)
    if (OUT/"source_boundary/seed42/per_image.csv").exists():
        vals = read(OUT/"source_boundary/seed42/per_image.csv")
        summary = summarize(vals, False)
        lines.append("### Matched Kvasir source continuation")
        lines.append(table(["Objective", "Dice", "Recall", "F2", "Boundary F1"], (
            [label(r.variant), *(percent(getattr(r, m)) for m in ("dice", "recall", "f2", "boundary_f1_native"))]
            for r in summary.itertuples())))
        lines.append("Both continuation arms start at the same archived source checkpoint and receive 50 labeled Kvasir "
                     "training updates. [Kvasir per-image scores](source_boundary/seed42/per_image.csv) · "
                     "[Source-only transfer on C4, C5 and ETIS](source_boundary/seed42/target_by_center.csv)")
    related_summary(lines, archive)
    lines.append((OUT/"METHODS.md").read_text().strip())
    lines.append("## Figures\n\n" + "\n".join(f"- [{name}]({path.relative_to(OUT)})" for name, path in (
        ("Precision–recall curves", OUT/"figures/precision_recall.png"),
        ("Dice and pixel recall", OUT/"figures/dice_recall.png"),
        ("Small-polyp metrics", OUT/"figures/small_polyps.png"),
        ("Pseudo-label precision and recall versus retained coverage", OUT/"figures/pseudo_label_coverage.png"),
        ("Target Dice and Kvasir retention", OUT/"figures/target_source_retention.png"),
        ("Preselected qualitative examples", OUT/"figures/qualitative.png"),
    ) if path.exists()))
    lines.append("## Run coverage\n\n" + table(["Stage", "Completed site–seed runs"], (
        (stage, len(folders(stage))) for stage in ("frozen", "diagnostic", "tversky", "repair", "coverage",
                                                   "retention", "retention_repair", "boundary", "replay", "repeat", "lora_tversky"))))
    lines.append("[Plan](PLAN.md) · [Machine-readable settings](settings.json) · [Logs and commands](RUN_LOG.md) · "
                 "[Paired exploratory intervals](paired_comparisons.csv) · [Original results](../18_final/FINAL_RESULTS.md)")
    (OUT/"RESULTS.md").write_text("\n\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
