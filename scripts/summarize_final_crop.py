"""Summarize held-out frame and sequence metrics with paired group uncertainty."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.make_final_tables import holm, read
from scripts.recall_metrics import METRICS, summarize
from scripts.run_confidence_agreement import write_csv
from scripts.run_final_crop_validation import ARMS, METHOD, OUT, SEEDS, SOURCE, STABLE, manifest


DRAWS = 20_000
PAIR_KEYS = ["filename", "fold", "group", "sequence", "seed", "release_type", "is_pos"]


def bootstrap(frame):
    point = frame.delta.mean()
    rng = np.random.default_rng(20261125)
    sums, counts = np.zeros(DRAWS), np.zeros(DRAWS)
    for _, stratum in frame.groupby("stratum", sort=True):
        units = stratum.groupby("group").delta.agg(["sum", "count"]).to_numpy()
        for start in range(0, DRAWS, 1_000):
            size = min(1_000, DRAWS-start)
            selected = rng.integers(0, len(units), (size, len(units)))
            block = units[selected].sum(axis=1)
            sums[start:start+size] += block[:, 0]
            counts[start:start+size] += block[:, 1]
    deltas = sums / counts
    low, high = np.quantile(deltas, [.025, .975])
    p = (1 + np.count_nonzero(np.abs(deltas-point) >= abs(point))) / (DRAWS+1)
    return point, low, high, p


def paired(scores):
    chosen = scores[scores.variant.eq(METHOD)]
    strata = scores.groupby("group").release_type.agg(lambda x: "+".join(sorted(set(x))))
    comparisons = []
    for reference in ARMS:
        if reference == METHOD:
            continue
        endpoints = ["dice", "iou", "recall", "f2", "precision", "zero_overlap",
                     "specificity", "false_area", "any_false_fg"]
        controls = scores[scores.variant.eq(reference)]
        joined = chosen.merge(controls[PAIR_KEYS+endpoints], on=PAIR_KEYS,
                              suffixes=("", "_ref"), validate="one_to_one")
        if len(joined) != len(chosen):
            raise ValueError(f"Incomplete pairs against {reference}")
        joined["stratum"] = joined.group.map(strata)
        group_keys = ["filename", "group", "stratum"]
        for population, data, metrics in (
            ("positive", joined[joined.is_pos], endpoints[:6]),
            ("small", joined[joined.is_pos & joined.gt_area_fraction.lt(.01)], endpoints[:6]),
            ("empty", joined[~joined.is_pos], endpoints[6:]),
            ("all", joined, ["dice"]),
        ):
            for metric in metrics:
                image = data.assign(delta=data[metric] - data[f"{metric}_ref"])
                image = image.groupby(group_keys, as_index=False).delta.mean()
                if not image.empty:
                    comparisons.append((reference, population, metric, len(image), image.group.nunique(),
                                        *bootstrap(image)))
    result = pd.DataFrame(comparisons, columns=["reference", "population", "metric", "frames", "groups",
                                                 "delta", "ci_low", "ci_high", "p_raw"])
    primary = (result.population.eq("positive") & result.metric.eq("dice")
               & result.reference.isin([SOURCE, STABLE]))
    result.loc[primary, "p_holm"] = holm(result.loc[primary, "p_raw"])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=OUT, help="same directory as fit and score")
    out = parser.parse_args().out_dir
    scores = read(out / "per_image.csv")
    rows = manifest()
    expected = len(rows) * len(SEEDS)
    if len(scores) != expected * len(ARMS) or scores.groupby("variant").size().ne(expected).any():
        raise ValueError("Cannot summarize incomplete validation results")
    empty = ~scores.is_pos
    scores = scores.assign(false_area=np.where(empty, scores.fp/scores.pixels, np.nan),
                           any_false_fg=np.where(empty, scores.fp.gt(0), np.nan))
    summary = summarize(scores, False)
    negatives = (scores[empty].groupby(["variant", "filename"])[["false_area", "any_false_fg"]]
                 .mean().groupby("variant").mean())
    costs = pd.concat([read(out / f"seed{seed}" / "cost.csv") for seed in SEEDS], ignore_index=True)
    costs["kvasir_delta"] = costs.kvasir_dice - costs.kvasir_source_dice
    mean_source = costs.groupby("variant").agg(kvasir_dice=("kvasir_dice", "mean"),
                                              kvasir_delta=("kvasir_delta", "mean"),
                                              median_fit_seconds=("train_seconds", "median"))
    summary = summary.join(negatives, on="variant").join(mean_source, on="variant")
    write_csv(summary, out / "summary.csv")
    write_csv(summarize(scores, False, True), out / "by_size.csv")
    write_csv(costs, out / "cost_and_source_retention.csv")
    write_csv(paired(scores), out / "paired.csv")
    overlap = read(OUT / "overlap_audit.csv")
    affected = overlap.loc[overlap.action.eq("excluded_development_overlap"), "filename"].str.split("/").str[0]
    excluded_groups = rows.loc[rows.sequence.isin(affected), "group"]
    screened = scores[~scores.group.isin(excluded_groups)]
    write_csv(summarize(screened, False), out / "screened_groups_summary.csv")
    effects = paired(screened).drop(columns="p_holm")
    write_csv(effects, out / "screened_groups_paired.csv")

    measures = ["dice", *[k for k in METRICS if k != "dice" and k in scores], "false_area", "any_false_fg"]
    by_sequence = []
    for cohort, frame in (("positive", scores[scores.is_pos]),
                          ("small", scores[scores.is_pos & scores.gt_area_fraction.lt(.01)]),
                          ("empty", scores[empty]), ("all", scores)):
        image = frame.groupby(["sequence", "variant", "filename"])[measures].mean().reset_index()
        table = image.groupby(["sequence", "variant"])[measures].mean()
        by_sequence.append(table.assign(population=cohort).reset_index())
    by_sequence = pd.concat(by_sequence, ignore_index=True)
    write_csv(by_sequence, out / "by_sequence.csv")
    write_csv(by_sequence.groupby(["variant", "population"])[measures].mean().reset_index(),
              out / "equal_sequence_weight.csv")


if __name__ == "__main__":
    main()
