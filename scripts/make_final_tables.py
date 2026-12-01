"""Regenerate matched tables, primary tests, and figure inputs from saved results."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.audit_final_validity import A, E, OUT, ROOT, SEEDS
from scripts.run_confidence_agreement import CORE, FOLLOWUP, write_csv
from scripts.run_dice_extensions import METHODS as EXT_METHODS, OUT as EXT
from scripts.run_final_confirmation import ADAPTED as CONFIRM_ADAPTED
from scripts.summarize_resolution_aware import markdown_table


KEY = ["site", "filename", "seed", "fold"]
IMAGE = ["site", "filename"]
DRAWS = 20_000
BOOT_SEED = 42
NAMES = {
    "source_448": "448 source-only",
    "uniform": "Uniform self-training",
    "agree_448_448": "Two-decoder agreement",
    "symmetric_trio": "Symmetric trio",
    "resolution_aware": "Resolution-aware trio",
    "confidence": "Confidence ranking at matched quota",
    "confidence_agreement": "Confidence plus agreement",
    "adabn": "AdaBN",
    "offline_tent": "Offline Tent-style",
    **EXT_METHODS,
}
REFERENCES = {
    "confidence": "agree_448_448", "confidence_agreement": "agree_448_448",
    "lora_agreement": "lora_source", "average_adapt": "resolution_average",
    "stable_repair": "average_adapt",
}
SIZES = ("<1%", "1–<3%", "3–10%", ">10%")
SIZE_ARMS = ("source_448", "uniform", "agree_448_448", "resolution_average", "stable_repair", "lora_agreement")
ADAPTED = ("uniform", "agree_448_448", "symmetric_trio", "resolution_aware", "confidence",
           "confidence_agreement", "adabn", "offline_tent", "average_adapt", "stable_repair",
           "lora_agreement", "appearance_consistency", "rpanet_port", "rpg_sam_adapt", "tell2adapt_rgb_port")
ELIGIBLE = tuple(m for m in ADAPTED if m not in
                 ("appearance_consistency", "rpanet_port", "rpg_sam_adapt", "tell2adapt_rgb_port"))


def read(path):
    return pd.read_csv(path, dtype={"filename": str, "group": str})


def concatenate(paths):
    return pd.concat([read(path) for path in sorted(paths)], ignore_index=True)


def load_scores():
    baseline = read(ROOT / "outputs/16_confidence_agreement/per_image.csv")
    lookup = baseline[["dataset", *KEY, "group"]].drop_duplicates()
    more = []
    for dataset, folder in (("PolypGen", CORE), ("ETIS", FOLLOWUP/"etis")):
        extra = concatenate(folder.glob("seed*/per_image.csv"))
        more.append(extra[extra.variant.isin(["symmetric_trio", "resolution_aware"])].assign(dataset=dataset))
    for dataset in ("PolypGen", "ETIS"):
        extra = concatenate((FOLLOWUP/dataset.lower()).glob("seed*/per_image.csv"))
        more.append(extra[extra.variant.isin(["adabn", "offline_tent"])].assign(dataset=dataset))
    extension = concatenate(EXT.glob("*/seed*/*.csv"))
    extension["dataset"] = np.where(extension.site.eq("ETIS"), "ETIS", "PolypGen")
    more.append(extension)
    extra = pd.concat(more, ignore_index=True).merge(lookup, on=["dataset", *KEY], validate="many_to_one")
    if len(extra) != sum(len(frame) for frame in more):
        raise ValueError("Unmatched evaluation rows")
    scores = [baseline, extra]
    confirmation = OUT / "confirmation"
    for site in ("CVC-ClinicDB", "CVC-ColonDB"):
        paths = sorted((confirmation/site).glob("seed*/per_image.csv"))
        if paths:
            scores.append(concatenate(paths).assign(dataset=site))
    result = pd.concat(scores, ignore_index=True)
    if result.duplicated(["dataset", *KEY, "variant"]).any():
        raise ValueError("Repeated method/image/seed results")
    return result


def image_sizes():
    frames = []
    for site in (*E.SITES, "ETIS"):
        names, size = E.feature_data(448, "etis" if site == "ETIS" else f"polypgen_{site}",
                                     "filenames", "orig_sizes")
        frames.append(pd.DataFrame({"site": site, "filename": names, "pixels": np.prod(size, axis=1)}))
    path = OUT / "confirmation/folds.csv"
    if path.exists():
        frame = read(path)
        frames.append(frame.assign(pixels=frame.width * frame.height)[[*IMAGE, "pixels"]])
    return pd.concat(frames, ignore_index=True)


def image_bootstrap(frame, column, *, grouped=False, draws=DRAWS):
    """Bootstrap center means after reducing to one observation per image."""
    point = float(frame.groupby("site")[column].mean().mean())
    rng = np.random.default_rng(BOOT_SEED)
    boot = np.zeros(draws, dtype=np.float64)
    for _, center in frame.groupby("site", sort=True):
        if grouped:
            units = center.groupby("group")[column].agg(["sum", "count"]).to_numpy()
        else:
            units = np.column_stack([center[column].to_numpy(), np.ones(len(center))])
        if len(units) < 2:
            return point, np.nan, np.nan, np.nan
        for start in range(0, draws, 1000):
            size = min(draws - start, 1000)
            sample = rng.integers(len(units), size=(size, len(units)))
            responses = units[sample].sum(axis=1)
            boot[start:start+size] += responses[:, 0] / responses[:, 1]
    boot /= frame.site.nunique()
    low, high = np.quantile(boot, [.025, .975])
    p = (1 + (np.abs(boot - point) >= abs(point)).sum()) / (draws+1)
    return point, float(low), float(high), float(p)


def pair_frame(candidate, reference):
    joined = candidate.merge(reference[KEY + ["dice", "is_pos"]], on=KEY,
                             validate="one_to_one", suffixes=("", "_ref"))
    if joined.empty or (joined.is_pos != joined.is_pos_ref).any():
        raise ValueError("Empty or inconsistent named reference pairs")
    return joined


def paired(candidate, reference, *, grouped=False):
    pairs = pair_frame(candidate, reference)
    positive = pairs[pairs.is_pos].assign(delta=lambda rows: rows.dice - rows.dice_ref)
    images = positive.groupby([*IMAGE, "group"], as_index=False).delta.mean()
    return (*image_bootstrap(images, "delta", grouped=grouped), len(images), len(positive))


def holm(p_values):
    values = np.asarray(p_values, dtype=float)
    order = np.argsort(values)
    corrected = np.empty(len(values))
    corrected[order] = np.minimum(1, np.maximum.accumulate(values[order] * np.arange(len(values), 0, -1)))
    return corrected


def mean_center(frame, column):
    return frame.groupby(IMAGE)[column].mean().groupby("site").mean().mean()


def fully_covered(frame, baseline):
    return len(frame) == len(baseline) and set(frame.seed) == set(SEEDS)


def primary_tests(scores, datasets, eligible, family):
    entries = []
    for dataset in datasets:
        frame = scores[scores.dataset == dataset]
        baseline = frame[frame.variant == "source_448"]
        if baseline.empty or set(baseline.seed) != set(SEEDS):
            continue
        grouped = dataset.startswith("CVC-")
        terms = {method: frame[frame.variant == method] for method in eligible}
        candidates = {method: value for method, value in terms.items() if fully_covered(value, baseline)}
        if set(candidates) != set(eligible):
            raise ValueError(f"{dataset} is missing eligible primary arms")
        selected = max(candidates, key=lambda method: mean_center(candidates[method][candidates[method].is_pos], "dice"))
        for label, method, reference, multiplicity in (
            ("A", "confidence", "agree_448_448", 1),
            ("B", selected, "source_448", len(eligible)),
        ):
            delta, low, high, raw, n, trials = paired(candidates[method], frame[frame.variant == reference],
                                                    grouped=grouped)
            entries.append((family, label, dataset, method, reference, n, trials, delta, low, high,
                            raw, multiplicity, min(1., raw * multiplicity)))
    cols = ["family", "primary", "dataset", "variant", "reference", "n_positive_images",
            "paired_image_seeds", "delta", "ci_low", "ci_high", "p_raw", "candidate_count", "p_for_holm"]
    output = pd.DataFrame(entries, columns=cols)
    if len(output):
        output["p_holm"] = holm(output.p_for_holm)
        output["success"] = (output.delta > 0) & (output.p_holm < .05)
    return output


def high_dice(scores):
    values = []
    for (dataset, method), frame in scores.groupby(["dataset", "variant"], sort=False):
        source = scores[(scores.dataset == dataset) & scores.variant.eq("source_448")]
        complete_seeds = source.seed.nunique() == len(SEEDS)
        if dataset.startswith("CVC-") and not complete_seeds:
            continue
        ref_name = REFERENCES.get(method, "source_448")
        if method != "source_448" and ref_name not in set(scores.loc[scores.dataset == dataset, "variant"]):
            ref_name = "source_448"
        ref = scores[(scores.dataset == dataset) & scores.variant.eq(ref_name)]
        n = frame[IMAGE].drop_duplicates().shape[0]
        pos, neg = frame[frame.is_pos], frame[~frame.is_pos]
        small = pos[pos.gt_area_fraction < .01]
        p = mean_center(pos, "dice")
        all_dice = mean_center(frame, "dice")
        sensitivity = float(pos.detected.mean()) if len(pos) else np.nan
        specificity = float(1 - neg.detected.mean()) if len(neg) else np.nan
        matched = pair_frame(frame, ref)
        if len(matched) != len(frame):
            raise ValueError(f"{dataset} {method} has unmatched reference rows")
        result = paired(frame, ref, grouped=dataset.startswith("CVC-")) if method != ref_name else (0, 0, 0, 1, 0, 0)
        values.append((dataset, method, ref_name, ", ".join(sorted(frame.site.unique())),
                       ", ".join(map(str, sorted(frame.seed.unique()))), n, len(frame),
                       pos[IMAGE].drop_duplicates().shape[0], neg[IMAGE].drop_duplicates().shape[0],
                       p, all_dice, sensitivity, specificity, int(pos.detected.sum()), len(pos),
                       int((~neg.detected).sum()), len(neg), mean_center(small, "dice"),
                       result[0], result[1], result[2]))
    return pd.DataFrame(values, columns=[
        "dataset", "variant", "reference", "sites", "seeds", "n_images", "image_seeds", "n_positive_images",
        "n_empty_images", "positive_dice", "all_dice", "sensitivity", "specificity", "detected_image_seeds",
        "positive_image_seeds", "true_negative_image_seeds", "empty_image_seeds", "small_dice",
        "delta_positive_dice", "ci_low", "ci_high",
    ])


def retention(scores):
    run = read(ROOT / "outputs/16_confidence_agreement/run_metrics.csv")
    run = run[["dataset", "site", "seed", "fold", "variant", "source_val_dice"]]
    more = []
    for dataset in ("PolypGen", "ETIS"):
        extra = concatenate((FOLLOWUP/dataset.lower()).glob("seed*/run_metrics.csv"))
        more.append(extra[extra.variant.isin(["adabn", "offline_tent"])].assign(dataset=dataset))
        folder = CORE if dataset == "PolypGen" else FOLLOWUP/"etis"
        core = concatenate(folder.glob("seed*/run_metrics.csv"))
        more.append(core[core.variant.isin(["symmetric_trio", "resolution_aware"])].assign(dataset=dataset))
    simple = scores.dropna(subset=["kvasir_dice"])
    simple = simple[simple.variant.isin(ADAPTED)]
    simple = simple[["dataset", "site", "seed", "fold", "variant", "kvasir_dice"]].drop_duplicates()
    values = pd.concat([run, *more, simple.rename(columns={"kvasir_dice": "source_val_dice"})],
                       ignore_index=True)
    keys = ["site", "seed", "fold"]
    one_source = run[run.variant.eq("source_448")].groupby("seed").source_val_dice.mean()
    out = []
    for (dataset, variant), rows in values[values.variant.isin(ADAPTED)].groupby(["dataset", "variant"]):
        before = rows.seed.map(one_source).mean()
        after = rows.source_val_dice.mean()
        out.append((dataset, variant, "source_448", len(rows), before, after, after-before,
                    "Met" if after-before >= -.005 else "Not met"))
    return pd.DataFrame(out, columns=["dataset", "variant", "reference", "fold_seed_runs", "reference_kvasir_dice",
                                     "adapted_kvasir_dice", "delta", "margin_status"])


def size_results(scores):
    p = scores[scores.is_pos & scores.variant.isin(SIZE_ARMS)].copy()
    p["bin"] = np.select([p.gt_area_fraction.lt(.01), p.gt_area_fraction.lt(.03),
                          p.gt_area_fraction.le(.10)], SIZES[:-1], default=SIZES[-1])
    result = []
    for (dataset, arm, size), rows in p.groupby(["dataset", "variant", "bin"]):
        unique = rows.assign(zero=rows.tp == 0).groupby([*IMAGE, "group"]).agg(
            dice=("dice", "mean"), any_zero=("zero", "any"), all_zero=("zero", "all"),
            evaluations=("zero", "size"), zero_evaluations=("zero", "sum")).reset_index()
        grouped = dataset.startswith("CVC-")
        point, low, high, _ = image_bootstrap(unique, "dice", grouped=grouped, draws=5000)
        result.append((dataset, arm, size, point, low, high, len(unique), int(unique.any_zero.sum()),
                       int(unique.all_zero.sum()), int(unique.zero_evaluations.sum()),
                       int(unique.evaluations.sum()), ",".join(map(str, sorted(rows.seed.unique())))))
    return pd.DataFrame(result, columns=["dataset", "variant", "bin", "dice", "ci_low", "ci_high", "n_images",
                                         "zero_any_seed_images", "zero_all_seeds_images", "zero_image_seeds",
                                         "image_seeds", "seeds"])


def center_results(scores):
    result = []
    for (dataset, site, arm), rows in scores[scores.is_pos].groupby(["dataset", "site", "variant"]):
        images = rows.groupby([*IMAGE, "group"], as_index=False).dice.mean()
        point, low, high, _ = image_bootstrap(images, "dice", grouped=dataset.startswith("CVC-"), draws=5000)
        result.append((dataset, site, arm, point, low, high, len(images),
                       ",".join(map(str, sorted(rows.seed.unique())))))
    return pd.DataFrame(result, columns=["dataset", "site", "variant", "dice", "ci_low", "ci_high",
                                         "n_images", "seeds"])


def precision_results(out):
    files = list((out/"precision_cases").glob("*.csv"))
    if len(files) != 7:
        return pd.DataFrame()
    raw = concatenate(files)
    raw["dataset"] = np.where(raw.site.eq("ETIS"), "ETIS", "PolypGen")
    result = []
    columns = ["true", "retained", "available"]
    for (dataset, method, budget), rows in raw.groupby(["dataset", "variant", "budget"]):
        per_image = rows.groupby(IMAGE)[columns].mean()
        values = per_image.sum()
        precision, coverage = values["true"]/values.retained, values.retained/values.available
        samples = np.zeros((5000, 3))
        rng = np.random.default_rng(BOOT_SEED)
        for _, center in per_image.groupby("site"):
            array = center.to_numpy()
            for start in range(0, len(samples), 500):
                indices = rng.integers(len(array), size=(500, len(array)))
                samples[start:start+500] += array[indices].sum(axis=1)
        low, high = np.quantile(samples[:,0]/samples[:,1], [.025,.975])
        result.append((dataset, method, budget, precision, coverage, low, high, len(per_image),
                       (per_image.available > 0).sum()))
    return pd.DataFrame(result, columns=["dataset", "variant", "budget_percent", "foreground_precision",
                                         "foreground_coverage", "ci_low", "ci_high", "n_images",
                                         "images_with_proposed_foreground"])


def comparison_inventory(scores, primary):
    ref_map = primary.groupby(["dataset", "variant"]).primary.apply(lambda v: ",".join(v)).to_dict()
    entries = []
    for (dataset, method), rows in scores.groupby(["dataset", "variant"]):
        tag = ref_map.get((dataset, method), "exploratory")
        entries.append((dataset, method, "", ",".join(sorted(rows.site.unique())),
                        "archived grouped fold scores", tag, "see retention table or inapplicable"))
    historical = ROOT / "outputs"
    for path in sorted(historical.glob("*/*.csv")):
        number = path.parent.name[:2]
        if not number.isdecimal() or int(number) >= 12:
            continue
        frame = pd.read_csv(path)
        parameters = ["model", "head", "method", "variant", "cond", "shift", "condition",
                      "stat_source", "k", "n_labels", "n_unlabeled", "threshold", "t", "bin", "resolution"]
        columns = [key for key in parameters if key in frame.columns]
        if not columns and path.name not in ("ctrl_multires_consistency.csv", "ctrl_fewlabel_pseudo.csv"):
            continue
        if "site" not in frame:
            frame["site"] = "Kvasir validation" if path.name == "fewlabel_ablation.csv" else "synthetic/Kvasir"
        frame["dataset"] = frame.site.map(
            lambda s: "PolypGen" if str(s).startswith(("C", "polypgen")) else "Kvasir/control")
        wide = {
            "ctrl_multires_consistency.csv": ("src_224", "src_448", "plain_pl", "consistency"),
            "ctrl_fewlabel_pseudo.csv": ("pseudo-label updates by count",),
        }.get(path.name, ())
        group_keys = ["dataset", *columns]
        for _, variant in frame.groupby(group_keys, dropna=False):
            row = variant.iloc[0]
            variables = [f"{key}={row[key]}" for key in columns]
            for method in wide or (str(row.get("variant", row.get("method", row.get("cond", path.stem)))),):
                entries.append((row.dataset, method, ", ".join(variables),
                                ",".join(sorted(map(str, variant.site.unique()))),
                                str(path.relative_to(ROOT)), "exploratory",
                                "TODO(verify) where no matched Kvasir scores were saved"))
    archived = (
        ("PolypGen", "Original TENT", "224; held-out separation unavailable; seed 42",
         "C1–C6", "PROJECT_SUMMARY.md v3 §2.1 · scripts/poc_tent.py", "exploratory"),
        ("Kvasir/control", "Original TENT", "20 recorded setting combinations on Kvasir",
         "Kvasir validation", "PROJECT_SUMMARY.md v3 §2.1 · scripts/poc_tent.py", "exploratory"),
        ("PolypGen", "DINOv2 CLS attention overlap", "attention localization", "C1–C6",
         "PROJECT_SUMMARY.md v3 §2.3 · scripts/poc_attention_quality.py", "exploratory"),
        ("Kvasir/control", "Attention-weighted pseudo-labels", "single seed", "Kvasir validation",
         "PROJECT_SUMMARY.md v3 §2.3 · scripts/poc_attention_quality.py", "exploratory"),
        ("ETIS", "BiomedParse v2 grayscale smoke", "eight unlabeled frames", "ETIS",
         "outputs/15_tell2adapt/biomedparse_v2_smoke.csv", "exploratory · failed as evaluation"),
    )
    for row in archived:
        entries.append((*row, "TODO(verify) if applicable"))
    for settings_path in sorted(CORE.parent.glob("*/settings.json")):
        scores_path = settings_path.parent / "per_image.csv"
        if not scores_path.is_file():
            continue
        for method, rows in read(scores_path).groupby("variant"):
            entries.append(("PolypGen", method, settings_path.parent.name,
                            ",".join(sorted(rows.site.unique())), str(scores_path.relative_to(ROOT)),
                            "exploratory · pilot", "pilot run_metrics.csv"))
    return pd.DataFrame(entries, columns=["dataset", "variant", "settings", "sites", "evidence",
                                          "role", "historical_retention"])


def f(value):
    return f"{value:.4f}" if pd.notna(value) else "—"


def limit(low, high):
    return f"[{f(low)}, {f(high)}]" if pd.notna(low) else "—"


def pvalue(value):
    return f"{value:.4g}" if pd.notna(value) else "—"


def tables(scores, high, primary, confirmation, retention_data, sizes, curves, out, cutoff):
    source = scores[scores.variant.eq("source_448")]
    n = source.drop_duplicates(IMAGE).groupby(["dataset", "site"]).is_pos.agg(["size", "sum"])
    lines = [
        "# Final evaluation tables", "",
        "| Inputs | Reference |",
        "| --- | --- |",
        "| Original held-out run | ../13_resolution_aware/full_sweep |",
        "| Published baseline and ETIS run | ../14_followup |",
        "| Matched quota study | ../16_confidence_agreement |",
        "| Higher-Dice follow-up | ../17_dice_extensions |",
        "| Prospective CVC confirmation | confirmation/ |", "",
        "## T1. Evaluation units", "",
        "Caption · Unique images and image–seed evaluations at original resolution. Reference is the "
        "448 source-only arm. Completed seed coverage is listed per center. CI method is inapplicable.", "",
        *markdown_table(["Dataset", "Center", "Images", "Positive", "Empty", "Seeds", "Image–seed evaluations"],
                        [(dataset, site, row["size"], row["sum"], row["size"]-row["sum"],
                          source.loc[source.site == site, "seed"].nunique(),
                          int((source.site == site).sum())) for (dataset, site), row in n.iterrows()]),
    ]
    for title, tests, file in (("T2. Primary family", primary, "primary_comparisons.csv"),
                               ("T3. Prospective confirmation", confirmation, "confirmation_comparisons.csv")):
        lines.extend([
            f"## {title}", "",
            "Caption · Paired positive-image Dice difference vs the named reference at original resolution. "
            "Five seeds are averaged within each image. PolypGen uses equal center weights. The primary CI "
            "resamples images within center. CVC intervals resample recorded video or similarity groups. "
            "Intervals are unadjusted 95% percentile intervals. Max-score selection and Holm apply to p-values.", "",
            *markdown_table(["Dataset", "Family", "ID", "Method", "Reference", "Images", "Image–seed pairs", "Δ Dice",
                             "95% CI", "Family-adjusted p", "Positive success"],
                            [(row.dataset, row.family, row.primary, NAMES[row.variant], NAMES[row.reference],
                              row.n_positive_images, row.paired_image_seeds, f(row.delta),
                              limit(row.ci_low, row.ci_high), pvalue(row.p_holm),
                              "Yes" if row.success else "No") for row in tests.itertuples()]),
            f"[CSV]({file})", "",
        ])
    lines.extend([
        "## T4. Held-out segmentation and detection", "",
        "Caption · Original-resolution positive and all-image Dice, sensitivity, specificity, and paired Δ "
        "positive Dice vs the named reference. Backbone resolutions appear in the method names or method key. "
        "Seeds, images, and image–seed evaluations are shown per row. Δ CIs use the paired 95% image bootstrap "
        "within center or grouped CVC bootstrap. Detection uses foreground fraction strictly above "
        f"{cutoff:.2%}, fixed on Kvasir validation. Kvasir validation has zero empty masks. "
        "Detection counts pool image–seed observations. Specificity requires empty target masks.", "",
        *markdown_table(["Dataset / centers", "Method", "Reference for Δ", "Seeds", "Unique images",
                         "Positive / empty images", "Image–seed evaluations", "Positive Dice", "All Dice",
                         "Sensitivity (detected / positive)", "Specificity (TN / empty)", "Δ positive Dice", "95% CI"],
                        [(f"{row.dataset} / {row.sites}", NAMES[row.variant], NAMES[row.reference],
                          row.seeds, row.n_images, f"{row.n_positive_images} / {row.n_empty_images}",
                          row.image_seeds, f(row.positive_dice), f(row.all_dice),
                          f"{f(row.sensitivity)} ({row.detected_image_seeds}/{row.positive_image_seeds})",
                          f"{f(row.specificity)} ({row.true_negative_image_seeds}/{row.empty_image_seeds})",
                          f(row.delta_positive_dice), limit(row.ci_low, row.ci_high))
                         for row in high.itertuples()]),
        "Method key · Most methods use 448 for deployment. The resolution average uses 448 and 672. "
        "Symmetric and resolution-aware trios use two 448 decoders plus a 224 peer for pseudo-labels. "
        "Repaired masks use a 672 original and flipped image during adaptation and 448 for deployment. "
        "RPG-SAM uses a 560 DINOv2 view and 1024 SAM2 view. BiomedParse RGB uses a 1024 view. "
        "The two teacher-trained students deploy at 448.", "",
        "[CSV](high_dice.csv) · [Detection calibration](detection_threshold.json)", "",
        "## T5. Kvasir retention", "",
        "Caption · Mean Kvasir validation original-resolution Dice across matched target fold and seed runs. "
        "Reference is the 448 source-only decoder from the same seed, with 200 unique Kvasir images. "
        "Resolution and seed coverage follow T4. The prespecified maximum drop is 0.005 Dice. "
        "This check uses point estimates. Older configurations with unavailable retention are marked in the inventory.", "",
        *markdown_table(["Dataset", "Method", "Reference", "Fold–seed runs", "Reference Dice", "Adapted Dice",
                         "Δ Dice", "0.005 margin"],
                        [(row.dataset, NAMES[row.variant], NAMES[row.reference], row.fold_seed_runs,
                          f(row.reference_kvasir_dice), f(row.adapted_kvasir_dice), f(row.delta), row.margin_status)
                         for row in retention_data.itertuples()]),
        "[CSV](kvasir_retention.csv)", "",
        "## T6. Size-stratified evaluation", "",
        "Caption · Positive-image Dice and zero-overlap on original-resolution masks. Reference for visual "
        "comparisons is 448 source-only. Resolution follows the T4 method key. Seeds and unique images are listed "
        "per row. Dice CIs use 5,000 bootstrap samples of seed-averaged images within center or CVC groups. "
        "Image–seed counts use repeated predictions. Any-seed and all-seed counts each count an image at most once.", "",
        *markdown_table(["Dataset", "Method", "Polyp area", "Seeds", "Images", "Dice", "95% CI",
                         "Zero overlap at any seed", "Zero overlap at all seeds", "Zero overlap / image–seed"],
                        [(row.dataset, NAMES[row.variant], row.bin, row.seeds, row.n_images, f(row.dice),
                          limit(row.ci_low, row.ci_high), row.zero_any_seed_images, row.zero_all_seeds_images,
                          f"{row.zero_image_seeds}/{row.image_seeds}") for row in sizes.itertuples()]),
        "[CSV](size_stratified.csv)", "",
        "## T7. Frozen foreground precision and coverage", "",
        "Caption · Precision and realized coverage retained within frozen anchor foreground on the 256 mask grid "
        "from 448 inputs. Uniform random ranking is the reference. The five seeds are averaged within each image. "
        "Unique image counts and nonempty proposals are shown. 95% intervals bootstrap images within center "
        "5,000 times. Budgets use ceiling rounding per image and seed. Ranking ties use a fixed seed.", "",
        *markdown_table(["Dataset", "Ranking", "Budget %", "Images", "Images with proposed foreground",
                         "Precision", "Coverage", "95% CI"],
                        [(r.dataset, r.variant, r.budget_percent, r.n_images, r.images_with_proposed_foreground,
                          f(r.foreground_precision), f(r.foreground_coverage), limit(r.ci_low, r.ci_high))
                         for r in curves.itertuples()]),
        "[CSV](precision_coverage.csv)", "",
        "## T8. Deployment and adaptation costs", "",
        "Caption · Measured feature time, deployment latency and peak GPU memory, source training and fold adaptation "
        "timings, and parameter counts. The 448 source-only decoder is the reference. Resolutions, seed, "
        "timed images and GPU are recorded alongside each measurement. Timing summaries use observed repeats. "
        "DINOv2 deployment timing starts from a decoded RGB image. External teacher timings use their native "
        "inference interfaces, including file decode. Adaptation timers measure the fit with prepared "
        "pseudo-labels and cached features. LoRA's target backbone pass is timed separately. "
        "Source time sums the required measured training components. CI method is inapplicable.", "",
    ])
    cost = out / "cost_profiles.csv"
    if cost.exists():
        frame = read(cost)
        numeric = lambda value: f"{value:.2f}" if pd.notna(value) else "—"
        lines += markdown_table(
            ["Variant", "Resolution", "Seed / images", "Feature ms by resolution",
             "Feature peak MiB by resolution", "Deploy ms", "Deploy peak MiB", "Deployed params",
             "Source train s", "Source params updated", "Adapt s", "LoRA extra pass s",
             "Adapted params", "GPU"],
            [(NAMES[row.variant], row.input_resolution, f"{row.seed} / {row.n_images}",
              row.feature_ms_each_resolution if pd.notna(row.feature_ms_each_resolution) else "—",
              row.feature_peak_mib_each_resolution if pd.notna(row.feature_peak_mib_each_resolution) else "—",
              numeric(row.deploy_ms_median), numeric(row.peak_allocated_mib),
              f"{int(row.deployed_parameters):,}",
              f"{numeric(row.source_training_seconds_components)} ({row.source_training_component_count})",
              f"{int(row.source_training_peak_trainable_parameters):,}",
              numeric(row.median_decoder_adapt_s_across_profiled_centers),
              numeric(row.median_lora_backbone_feature_pass_s),
              f"{int(row.adaptation_trainable_parameters):,}", row.gpu)
             for row in frame.itertuples()],
        )
        lines.extend(["[Profiling CSV](cost_profiles.csv) · [Fold adaptation measurements](adaptation_costs.csv) · "
                      "[Feature pass measurements](feature_costs.csv) · [Training component measurements](source_training_costs.csv)", ""])
    else:
        lines.extend(["| Status |", "| --- |", "| TODO(verify) |", ""])
    (out / "tables.md").write_text("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=OUT)
    args = parser.parse_args()
    output = args.out_dir
    output.mkdir(parents=True, exist_ok=True)
    scores = load_scores()
    for site in ("CVC-ClinicDB", "CVC-ColonDB"):
        if scores.loc[scores.dataset == site, "seed"].nunique() < len(SEEDS):
            scores = scores[scores.dataset != site]
    threshold = json.loads((output / "detection_threshold.json").read_text())["area_threshold"]
    scores = scores.merge(image_sizes(), on=IMAGE, how="left", validate="many_to_one")
    if scores.pixels.isna().any():
        raise ValueError("Missing original dimensions for detection")
    scores["detected"] = (scores.tp + scores.fp) / scores.pixels > threshold
    primary = primary_tests(scores, ("PolypGen", "ETIS"), ELIGIBLE, "Retrospective primary")
    confirmations = [
        primary_tests(scores, (site,), CONFIRM_ADAPTED, label)
        for site, label in (("CVC-ClinicDB", "Prospective primary"),
                            ("CVC-ColonDB", "Exploratory replication"))
    ]
    confirm = pd.concat([f for f in confirmations if len(f)], ignore_index=True) if any(
        len(f) for f in confirmations) else confirmations[0]
    high, retention_data, size, center, curves = (
        high_dice(scores), retention(scores), size_results(scores),
        center_results(scores), precision_results(output),
    )
    inventory = comparison_inventory(scores, pd.concat([primary, confirm], ignore_index=True)
                                     if len(confirm) else primary)
    for name, frame in (("primary_comparisons", primary), ("confirmation_comparisons", confirm),
                        ("high_dice", high), ("kvasir_retention", retention_data),
                        ("size_stratified", size), ("center_dice", center),
                        ("precision_coverage", curves), ("comparison_inventory", inventory)):
        write_csv(frame, output / f"{name}.csv")
    tables(scores, high, primary, confirm, retention_data, size, curves, output, threshold)
    print(f"Wrote final tables from {len(scores):,} scored rows", flush=True)


if __name__ == "__main__":
    main()
