"""Foreground, localization and ranking metrics for the recall study."""

import argparse
import json

import numpy as np
import pandas as pd

from scripts.make_final_tables import IMAGE, ROOT, image_sizes, load_scores
from scripts.run_final_confirmation import ARMS
from scripts.run_confidence_agreement import write_csv


OUT = ROOT / "outputs/19_recall"
DETECT_AREA = json.loads((ROOT / "outputs/18_final/detection_threshold.json").read_text())["area_threshold"]
LOCALIZATION_IOU = 0.10
BINS = 256
METRICS = ("dice", "iou", "precision", "recall", "f2", "ap_native", "sensitivity", "specificity",
           "zero_overlap", "localized_any", "localized_iou10", "boundary_f1_native")


def ratio(numerator, denominator, zero=0.):
    num, den = np.broadcast_arrays(np.asarray(numerator, dtype=float), np.asarray(denominator, dtype=float))
    return np.divide(num, den, out=np.full_like(num, zero), where=den != 0)


def from_counts(frame):
    t, p, n = (frame[c].to_numpy() for c in ("tp", "fp", "fn"))
    is_pos = t + n > 0
    if not np.array_equal(is_pos, frame.is_pos.to_numpy()):
        raise ValueError("Foreground counts and image labels disagree")
    iou = ratio(t, t + p + n)
    detection = (t + p) / frame.pixels.to_numpy() > DETECT_AREA
    positive = {
        "iou": iou,
        "precision": ratio(t, t + p),
        "recall": ratio(t, t + n),
        "f2": ratio(5*t, 5*t + p + 4*n),
        "zero_overlap": t == 0,
        "localized_any": t > 0,
        "localized_iou10": iou >= LOCALIZATION_IOU,
        "sensitivity": detection,
    }
    return frame.assign(**{key: np.where(is_pos, value, np.nan) for key, value in positive.items()},
                        dice=ratio(2*t, 2*t+p+n, zero=1.),
                        specificity=np.where(is_pos, np.nan, ~detection))


def probability_histogram(probability, foreground):
    """Quantize to floor(256*p), clip the upper endpoint and preserve score ties."""
    binned = np.minimum((np.clip(probability, 0, 1)*BINS).astype(np.int32), BINS - 1)
    indexed = binned + foreground.astype(np.int32)*BINS
    return np.bincount(indexed.ravel(), minlength=2*BINS).reshape(2, BINS)


def histogram_pr(hist):
    negative, positive = hist[:, ::-1].cumsum(axis=1)
    precision = ratio(positive, positive + negative, zero=1.)
    recall = ratio(positive, positive[-1], zero=np.nan)
    ap = float((np.diff(np.r_[0, recall])*precision).sum()) if positive[-1] else np.nan
    return precision, recall, ap


def summarize(frame, by_site, by_size=False):
    """Center-macro across image-macro estimates, averaging repeated seeds first."""
    table = frame.copy()
    if by_size:
        table = table[table.is_pos].copy()
        table["mask_size"] = pd.cut(table.gt_area_fraction, [-1, .01, .03, np.nextafter(.1, np.inf), np.inf],
                                    right=False, labels=["<1%", "1–<3%", "3–10%", ">10%"])
    names = ["dataset", "variant"] + (["site"] if by_site else []) + (["mask_size"] if by_size else [])
    records = []
    for values, rows in table.groupby(names, sort=True, observed=True):
        record = dict(zip(names, values))
        record["image_seed_evals"] = len(rows)
        unique = rows.drop_duplicates(IMAGE)
        record["n_images"] = len(unique)
        record["n_positive_images"] = int(unique.is_pos.sum())
        record["n_empty_images"] = int((~unique.is_pos).sum())
        record["seeds"] = ",".join(map(str, sorted(rows.seed.unique())))
        for metric in METRICS:
            if metric not in rows:
                continue
            valid = rows.is_pos if metric in ("dice", "ap_native", "boundary_f1_native") else np.ones(len(rows), bool)
            seed_means = rows.loc[valid].groupby(IMAGE)[metric].mean()
            record[metric] = seed_means.groupby("site").mean().mean()
            if metric == "ap_native":
                record["ap_positive_images"] = int(seed_means.notna().sum())
                record["ap_image_seed_evals"] = int(rows.loc[valid, metric].notna().sum())
        record["dice_all"] = rows.groupby(IMAGE).dice.mean().groupby("site").mean().mean()
        if "kvasir_dice" in rows:
            record["kvasir_dice"] = rows.drop_duplicates(["site", "seed", "fold"]).kvasir_dice.mean()
        records.append(record)
    return pd.DataFrame(records)


def archived_metrics():
    scores = load_scores()
    selected = scores[scores.variant.isin(ARMS)].merge(image_sizes(), on=IMAGE, validate="many_to_one")
    measured = from_counts(selected)
    if not np.allclose(selected.dice, measured.dice, atol=1e-12):
        raise ValueError("Archived Dice does not match the recomputed TP/FP/FN")
    OUT.mkdir(exist_ok=True)
    for filename, rows in (
        ("archived_per_image", measured), ("archived_per_center", summarize(measured, True)),
        ("archived_summary", summarize(measured, False)), ("archived_by_size", summarize(measured, False, True)),
        ("archived_center_by_size", summarize(measured, True, True)),
    ):
        write_csv(rows, OUT / f"{filename}.csv")
    return measured


def miss_transitions(frame):
    baseline = frame[frame.variant.eq("source_448") & frame.is_pos]
    keys = ["dataset", "site", "filename", "fold", "seed"]
    columns = keys + ["dice", "tp"]
    out = frame[frame.is_pos].merge(baseline[columns], on=keys, suffixes=("", "_source"),
                                   validate="many_to_one")
    out["small"] = out.gt_area_fraction.lt(.01)
    out["localization"] = np.select(
        [(out.tp_source == 0) & (out.tp > 0), (out.tp_source > 0) & (out.tp == 0), out.tp_source > 0],
        ["recovered", "lost", "localized_by_both"], default="missed_by_both",
    )
    out["dice_delta_vs_source"] = out.dice - out.dice_source
    rows = []
    for keys, group in out.groupby(["dataset", "site", "variant", "small", "localization"]):
        rows.append((*keys, len(group), group[IMAGE].drop_duplicates().shape[0],
                     group.dice_delta_vs_source.sum(), group.dice_delta_vs_source.mean()))
    return pd.DataFrame(rows, columns=["dataset", "site", "variant", "small", "localization",
                                        "image_seed_evals", "unique_images", "sum_dice_delta", "mean_dice_delta"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    measured = archived_metrics()
    write_csv(miss_transitions(measured), OUT/"archive_miss_transitions.csv")
    print(f"Verified and extended {len(measured):,} archived image–seed evaluations", flush=True)


if __name__ == "__main__":
    main()
