"""Build recall study tables, paired intervals and plots from completed runs."""

import argparse
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageOps

from scripts.make_final_tables import IMAGE, KEY, image_bootstrap, read
from scripts.recall_metrics import OUT, BINS, histogram_pr, ratio, summarize
from scripts.run_confidence_agreement import write_csv


DISPLAY = {
    "source_448": "448 source",
    "uniform": "Uniform",
    "agree_448_448": "Agreement",
    "confidence": "Confidence",
    "resolution_average": "448 + 672 average",
    "stable_repair": "Stable addition",
    "lora_agreement": "LoRA + agreement",
    "agree_448_448_tv3": "Agreement + Tversky",
    "stable_repair_tv3": "Stable addition + Tversky",
    "repair_asymmetric_tv3": "Asymmetric repair + Tversky",
}


PAIR_METRICS = ("dice", "precision", "recall", "f2", "sensitivity", "localized_iou10")
STAGES = ("frozen", "diagnostic", "tversky", "repair", "coverage", "retention", "retention_repair", "repeat", "replay", "boundary", "lora_tversky")
COHORTS = {"PolypGen": 6, "ETIS": 1, "CVC-ClinicDB": 1, "CVC-ColonDB": 1}
ARCHIVE = OUT / "archived_per_image.csv"
FIGURES = OUT / "figures"


def folders(stage):
    return sorted(p.parent for p in (OUT/stage).glob("*/seed*/complete.json"))


def read_stage(stage, filename="per_image.csv"):
    entries = [read(p/filename) for p in folders(stage) if (p/filename).is_file()]
    if entries:
        return pd.concat(entries, ignore_index=True)


def summaries(stage, scores):
    for label, args in {"summary": (False,), "per_center": (True,),
                        "by_size": (False, True), "center_by_size": (True, True)}.items():
        result = summarize(scores, *args)
        centers = scores.groupby(["dataset", "variant"]).site.nunique().rename("centers_evaluated")
        result = result.merge(centers, on=["dataset", "variant"], validate="many_to_one")
        result["dataset_centers"] = result.dataset.map(COHORTS)
        write_csv(result, OUT/stage/f"{label}.csv")
    seeds = [summarize(rows, True).assign(seed=seed) for seed, rows in scores.groupby("seed")]
    write_csv(pd.concat(seeds, ignore_index=True), OUT/stage/"per_center_seed.csv")
    if "kvasir_source_dice" in scores and scores.kvasir_source_dice.notna().any():
        key = ["dataset", "site", "seed", "variant", "fold"]
        outcomes = scores.drop_duplicates(key)[key + ["kvasir_dice", "kvasir_source_dice"]].copy()
        outcomes["kvasir_delta"] = outcomes.kvasir_dice - outcomes.kvasir_source_dice
        outcomes = outcomes.groupby(key[:-1], as_index=False)[["kvasir_dice", "kvasir_source_dice", "kvasir_delta"]].mean()
        outcomes["retention_margin_met"] = outcomes.kvasir_delta >= -.005
        write_csv(outcomes, OUT/stage/"kvasir_retention_by_seed.csv")


def frozen_diagnosis(audit):
    sizes = pd.cut(audit.gt_area_fraction, [0, .01, .03, np.nextafter(.1, np.inf), np.inf],
                   right=False, labels=["<1%", "1–<3%", "3–10%", ">10%"])
    audit = audit.assign(mask_size=sizes.astype(object).where(audit.is_pos, "negative"))
    results = []
    for strata in (["dataset"], ["dataset", "site"]):
        for keys, subset in audit.groupby(strata, sort=True):
            if isinstance(keys, str):
                keys = (keys,)
            for size, frame in [("all", subset), *list(subset.groupby("mask_size"))]:
                if frame.empty:
                    continue
                row = dict(zip(strata, keys), size=size, image_seed_evals=len(frame),
                           n_images=len(frame.drop_duplicates(IMAGE)), seeds=frame.seed.nunique())
                solo = frame.is_pos & frame.anchor_tp_orig.eq(0)
                row.update(anchor_zero_overlap=int(solo.sum()),
                           both_zero_overlap=int((solo & frame.peer_tp_orig.eq(0)).sum()),
                           missed_by_448_localized_by_672=int((solo & frame.high_tp_orig.gt(0)).sum()))
                for label in ("fg", "bg"):
                    columns = [f"{label}_{group}" for group in ("both_correct", "both_wrong",
                                                                 "anchor_wrong_only", "peer_wrong_only")]
                    correct, wrong, anchor_only, peer_only = frame[columns].sum().astype(float)
                    total = correct + wrong + anchor_only + peer_only
                    product = (wrong + anchor_only) * (wrong + peer_only) / max(total, 1)
                    normalization = np.sqrt((wrong + anchor_only)*(wrong + peer_only)
                                            *(correct + anchor_only)*(correct + peer_only))
                    for col, value in zip(columns, (correct, wrong, anchor_only, peer_only)):
                        row[col] = value
                        row[f"{col}_rate"] = float(ratio(value, total, np.nan))
                    row[f"{label}_both_wrong_independent_rate"] = float(ratio(product, total, np.nan))
                    row[f"{label}_error_phi"] = (wrong*correct - anchor_only*peer_only)/normalization if normalization else np.nan
                a = frame[["added_tp", "added_fp", "native_gt_fg", "native_pseudo_fg",
                           "native_trusted_fg", "native_trusted_tp"]].sum()
                row.update(a.to_dict())
                row["repair_added_precision"] = float(ratio(a.added_tp, a.added_tp + a.added_fp, np.nan))
                row["high_weight_foreground_fraction"] = float(ratio(a.native_trusted_fg, a.native_pseudo_fg, np.nan))
                results.append(row)
    return pd.DataFrame(results)


def legacy_coverage(audit):
    inputs = sorted((OUT.parent/"18_final/precision_cases").glob("*.csv"))
    lookup = audit[["site", "filename", "seed", "native_gt_fg", "is_pos", "gt_area_fraction"]]
    merged = pd.concat([read(path) for path in inputs], ignore_index=True).merge(
        lookup, on=["site", "filename", "seed"], validate="many_to_one")
    records = []
    for strata in (["site", "variant", "budget"], ["dataset", "variant", "budget"]):
        for size, block in (("all", merged), ("<1%", merged[merged.is_pos & merged.gt_area_fraction.lt(.01)])):
            block = block.assign(dataset=np.where(block.site.eq("ETIS"), "ETIS", "PolypGen"))
            for keys, rows in block.groupby(strata):
                g = rows[["retained", "true", "available", "native_gt_fg"]].sum()
                records.append(dict(zip(strata, keys), size=size, n_images=len(rows.drop_duplicates(IMAGE)),
                                    seed_count=rows.seed.nunique(),
                                    precision=float(ratio(g.true, g.retained, np.nan)),
                                    recall=float(ratio(g.true, g.native_gt_fg, np.nan)),
                                    coverage=float(ratio(g.retained, g.available, np.nan))))
    return pd.DataFrame(records)


def pseudo_summary(stage, pseudo, sizes):
    data = pseudo.merge(sizes, on=IMAGE, validate="many_to_one")
    cols = ["pseudo_fg", "pseudo_tp", "retained_pseudo_fg", "retained_tp", "native_gt_fg",
            "added_true", "added_false", "removed_true", "removed_false"]
    summaries = []
    for frame, size in ((data, "all"), (data[data.gt_area_fraction.between(0, .01, inclusive="neither")], "<1%")):
        for keys, subset in frame.groupby(["dataset", "site", "variant"]):
            group = subset[cols].sum()
            sums = dict(zip(["dataset", "site", "variant"], keys), **group.to_dict(), size=size)
            sums["retained_precision"] = float(ratio(group.retained_tp, group.retained_pseudo_fg, np.nan))
            sums["retained_recall"] = float(ratio(group.retained_tp, group.native_gt_fg, np.nan))
            sums["retained_coverage"] = float(ratio(group.retained_pseudo_fg, group.pseudo_fg, np.nan))
            sums["repair_added_precision"] = float(ratio(group.added_true, group.added_true+group.added_false, np.nan))
            sums["repair_removal_correctness"] = float(ratio(group.removed_false, group.removed_true+group.removed_false, np.nan))
            summaries.append(sums)
    write_csv(pd.DataFrame(summaries), OUT/stage/"pseudo_label_summary.csv")


def control_for(stage, method):
    if stage in ("tversky", "lora_tversky"):
        return method.rsplit("_tv", 1)[0] + "_tv5"
    if stage == "repeat":
        return "stable_repair" if method in ("repair_asymmetric_tv3", "stable_repair_tv3") else "agree_448_448"
    if stage == "repair":
        return "repair_add"
    if stage == "retention_repair":
        return "repair_asymmetric_tv3"
    if stage == "coverage":
        if method == "coverage_confidence_adaptive":
            return "coverage_confidence_equal_budget"
        if method.startswith("coverage_random"):
            return "agree_448_448"
        return "coverage_random_" + method.rsplit("_", 1)[-1] if method.rsplit("_", 1)[-1].isdigit() else "agree_448_448"
    if stage == "boundary" and method.startswith("repair"):
        return "stable_repair"
    return "source_448" if stage in ("diagnostic", "archived") else "agree_448_448"


def paired(stage, scores, archive, draws):
    out = []
    for (dataset, name), candidate in scores.groupby(["dataset", "variant"]):
        reference = control_for(stage, name)
        if name == reference:
            continue
        local = scores[(scores.dataset == dataset) & (scores.variant == reference)]
        other = local if len(local) else archive[(archive.dataset == dataset) & (archive.variant == reference)]
        joined = candidate.merge(other[KEY + list(PAIR_METRICS) + ["is_pos"]], on=KEY,
                                 validate="one_to_one", suffixes=("", "_ref"))
        if joined.empty:
            continue
        if len(joined) != len(candidate) or (joined.is_pos != joined.is_pos_ref).any():
            raise ValueError(f"Mismatch in paired cases for {stage}/{dataset}/{name}")
        for size, part in (("all positive", joined[joined.is_pos]), ("<1%", joined[joined.is_pos & joined.gt_area_fraction.lt(.01)])):
            for metric in PAIR_METRICS:
                deltas = part.assign(delta=part[metric] - part[f"{metric}_ref"]).dropna(subset=["delta"])
                if deltas.empty:
                    continue
                # Each original image contributes once after seed averaging. Crop/sequence groups are fixed within each seed.
                group = deltas.groupby(IMAGE).agg(delta=("delta", "mean"), group=("group", "first")).reset_index()
                use_group = group.group.notna().all()
                point, low, high, p = image_bootstrap(group, "delta", grouped=use_group, draws=draws)
                out.append((stage, dataset, name, reference, size, metric, len(group), group.site.nunique(),
                            deltas.seed.nunique(), use_group, point, low, high, p))
    return pd.DataFrame(out, columns=("stage", "dataset", "variant", "reference", "size", "metric", "n_images",
                                      "n_centers", "n_seeds", "grouped", "delta", "ci_low", "ci_high", "p_unadjusted"))


def pr_curves():
    rows = []
    hr = []
    for stage in STAGES:
        for folder in folders(stage):
            seed = int(folder.name[4:])
            site = folder.parent.name
            if seed != 42 or stage not in ("frozen", "replay", "diagnostic"):
                continue
            dataset = site if site not in tuple(f"C{i}" for i in range(1, 7)) else "PolypGen"
            with np.load(folder/"pr_histograms.npz") as hist:
                for name in hist.files:
                    dataset_site = (dataset, site, stage, name, hist[name])
                    hr.append(dataset_site)
    groups = {}
    for dataset, site, stage, name, values in hr:
        for scope in (site, "pooled"):
            key = dataset, scope, stage, name
            groups[key] = groups.get(key, 0) + values
    for (dataset, scope, stage, name), values in groups.items():
        precision, recall, ap = histogram_pr(values)
        for i in range(BINS):
            rows.append((dataset, scope, stage, name, (BINS-1-i)/BINS, precision[i], recall[i], ap))
    result = pd.DataFrame(rows, columns=("dataset", "scope", "stage", "variant", "threshold", "precision", "recall", "pooled_ap"))
    if result.empty:
        return
    write_csv(result, OUT/"pr_curves_seed42.csv")
    plt.style.use("seaborn-v0_8-whitegrid")
    figure, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True, sharey=True, layout="constrained")
    for (dataset, ax) in zip(COHORTS, axes.flat):
        block = result[(result.dataset == dataset) & (result.scope == "pooled")]
        for name, table in block.groupby("variant"):
            if name in DISPLAY:
                ax.plot(table.recall, table.precision, label=DISPLAY[name], lw=1.6)
        ax.set(title=dataset, xlim=(0, 1), ylim=(0, 1.02), xlabel="Pixel recall", ylabel="Pixel precision")
    axes.flat[0].legend(fontsize=7)
    figure.suptitle("Seed 42 · native-grid precision–recall, pixels pooled within each dataset")
    figure.savefig(FIGURES/"precision_recall.png", dpi=160)
    plt.close(figure)


def simple_figures(archive, stages):
    plt.style.use("seaborn-v0_8-whitegrid")
    base = summarize(archive, False)
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), layout="constrained")
    for dataset, ax in zip(COHORTS, axes.flat):
        source = base[base.dataset.eq(dataset)]
        if "repeat" in stages:
            extra = summarize(stages["repeat"], False)
            extra = extra[extra.dataset.eq(dataset) & extra.seeds.eq("42,43,44,45,46")]
            if len(extra) and stages["repeat"].loc[stages["repeat"].dataset.eq(dataset), "site"].nunique() == COHORTS[dataset]:
                source = pd.concat([source, extra])
        for row in source.itertuples():
            ax.scatter(row.recall*100, row.dice*100, label=DISPLAY.get(row.variant, row.variant))
        ax.set(title=dataset, xlabel="Pixel recall (%)", ylabel="Dice (%)")
    axes.flat[0].legend(fontsize=7)
    fig.savefig(FIGURES/"dice_recall.png", dpi=165)
    plt.close(fig)
    small = summarize(archive, False, True)
    small = small[small.mask_size.eq("<1%")]
    if "repeat" in stages:
        extra = summarize(stages["repeat"], False, True)
        extra = extra[extra.mask_size.eq("<1%") & extra.seeds.eq("42,43,44,45,46")]
        completed_sites = stages["repeat"].groupby(["dataset", "seed"]).site.nunique()
        complete = [dataset for dataset, target in COHORTS.items()
                    if dataset in completed_sites.index.get_level_values("dataset")
                    and (completed_sites.loc[dataset] == target).sum() == 5]
        small = pd.concat([small, extra[extra.dataset.isin(complete)]], ignore_index=True)
    show = ["source_448", "agree_448_448", "stable_repair", "stable_repair_tv3", "repair_asymmetric_tv3"]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
    for dataset, ax in zip(COHORTS, axes.flat):
        group = small[small.dataset.eq(dataset) & small.variant.isin(show)]
        use = group.set_index("variant")[["dice", "recall", "f2"]].mul(100)
        use = use.reindex([name for name in show if name in use.index]).rename(index=DISPLAY)
        use.rename(columns={"dice": "Dice", "recall": "Recall", "f2": "F2"}).plot.barh(ax=ax, width=.76, legend=False)
        ax.set(title=f"{dataset} · {group.n_images.max()} small images", xlabel="Mean score (%)", ylabel="")
    axes.flat[0].legend(fontsize=8, loc="best")
    fig.suptitle("Small-polyps · ground truth occupies <1% of the original frame")
    fig.savefig(FIGURES/"small_polyps.png", dpi=165)
    plt.close(fig)
    if "retention" not in stages:
        return
    rows = stages["retention"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), layout="constrained", sharex=True)
    for (site, block), ax in zip(rows.groupby("site"), axes):
        estimates = summarize(block, True)
        for r in estimates.itertuples():
            strength = r.variant.removeprefix("agree_l2sp_").replace("agree_448_448", "0")
            ax.scatter(r.kvasir_dice*100, r.dice*100, label=f"λ = {strength}")
        baseline = source_retention(archive)
        if baseline is not None:
            ax.axvline((baseline - .005)*100, color="gray", linestyle="--", label="Retention margin")
        ax.set(title=site, xlabel="Kvasir Dice (%)", ylabel="Target Dice (%)")
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="outside lower center", ncols=5, fontsize=8)
    fig.savefig(FIGURES/"target_source_retention.png", dpi=165)
    plt.close(fig)


def source_retention(archive):
    value = archive[archive.variant.eq("source_448") & archive.seed.eq(42)].kvasir_dice.mean()
    if pd.isna(value):
        return None
    return value


def coverage_figure(archive_coverage):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    use = archive_coverage[(archive_coverage.dataset == "PolypGen") & archive_coverage["size"].eq("all")]
    for method, block in use.groupby("variant"):
        block = block.sort_values("coverage")
        for metric, ax in zip(("precision", "recall"), axes):
            ax.plot(block.coverage*100, block[metric]*100, marker="o", ms=3, label=method)
            ax.set(xlabel="Anchor foreground kept (%)", ylabel=f"Retained foreground {metric} (%)")
    axes[0].legend(fontsize=8)
    fig.suptitle("PolypGen · audit of frozen pseudo-label ranking")
    fig.savefig(FIGURES/"pseudo_label_coverage.png", dpi=165)
    plt.close(fig)


def qualitative_figure():
    from scripts.cache_extension_features import read_config
    from scripts.run_dice_extensions import E
    from scripts.recall_training import A
    context = read_config()
    cases = sorted((OUT/"qualitative").glob("*/*"))
    wanted = ["source_448", "highres_source", "stable_repair", "stable_repair_tv3", "repair_asymmetric_tv3", "target_supervised"]
    if not cases:
        return
    fig, axes = plt.subplots(len(cases), len(wanted)+2, figsize=(12, 1.8*len(cases)), squeeze=False, layout="constrained")
    for path, panels in zip(cases, axes):
        site, name = path.parent.name, path.name
        dataset = "etis" if site == "ETIS" else f"polypgen_{site}"
        image = E.dataset_files(context, dataset, [name], "images")[0]
        truth = E.dataset_files(context, dataset, [name], "masks")[0]
        with Image.open(image) as img:
            rgb = ImageOps.contain(img.convert("RGB"), (400, 240))
        for title, ax in zip(["Image", "Annotation", *wanted], panels):
            ax.imshow(rgb)
            if title != "Image":
                candidate = truth if title == "Annotation" else path/f"{title}.png"
                if not candidate.exists():
                    ax.set_title(f"{title.replace('_', ' ')} · absent", fontsize=7)
                    ax.axis("off")
                    continue
                mask = np.asarray(Image.fromarray(A.load_gt_mask(candidate)).resize(rgb.size, Image.Resampling.NEAREST))
                overlay = np.ma.masked_where(mask == 0, mask)
                ax.imshow(overlay, cmap="autumn", alpha=.52, vmin=0, vmax=1)
            ax.axis("off")
            ax.set_title(site if title == "Image" else title.replace("_", " "), fontsize=7)
    fig.savefig(FIGURES/"qualitative.png", dpi=145)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--draws", type=int, default=20000)
    args = parser.parse_args()
    FIGURES.mkdir(exist_ok=True)
    archive = read(ARCHIVE)
    scores = {}
    costs = []
    comparisons = [paired("archived", archive, archive, args.draws)]
    sizes = archive.drop_duplicates(IMAGE)[IMAGE + ["gt_area_fraction"]]
    for stage in STAGES:
        frame = read_stage(stage)
        if frame is None:
            continue
        scores[stage] = frame
        summaries(stage, frame)
        if stage not in ("frozen", "replay"):
            comparisons.append(paired(stage, frame, archive, args.draws))
        cost = read_stage(stage, "cost.csv")
        if cost is not None:
            costs.append(cost.assign(stage=stage))
        labels = read_stage(stage, "pseudo_label_metrics.csv")
        if labels is not None:
            pseudo_summary(stage, labels, sizes)
    write_csv(pd.concat(comparisons, ignore_index=True), OUT/"paired_comparisons.csv")
    if costs:
        write_csv(pd.concat(costs, ignore_index=True), OUT/"costs_by_fold.csv")
    audit = read_stage("frozen", "decoder_audit.csv")
    if audit is not None:
        write_csv(frozen_diagnosis(audit), OUT/"decoder_audit_summary.csv")
        history = legacy_coverage(audit)
        write_csv(history, OUT/"archived_precision_recall_coverage.csv")
        coverage_figure(history)
    pr_curves()
    simple_figures(archive, scores)
    qualitative_figure()


if __name__ == "__main__":
    main()
