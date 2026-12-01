"""Audit fold alignment and report matched novelty benchmark comparisons."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.global_local_training import CONTROL
from scripts.make_final_tables import IMAGE, KEY, holm, image_bootstrap, read
from scripts.recall_metrics import summarize
from scripts.report_global_local import add_retention, archive_scores
from scripts.run_global_local import OUT as CROP_ARCHIVE
from scripts.run_novelty_benchmarks import OUT, write_csv
from scripts.run_recall_study import SEEDS, SITES


UNION = "whole_frame_crop_union"
CONTROLS = ("whole_frame_only", "local_crops_only")


def completed(root, pattern, filename="per_image.csv"):
    frames = [read(marker.with_name(filename)) for marker in sorted(root.glob(pattern))
              if marker.with_name(filename).is_file()]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def align(candidate, reference):
    columns = ["dice", "f2", "zero_overlap", "is_pos", "group"]
    joined = candidate.merge(reference[KEY + columns], on=KEY, suffixes=("", "_ref"), validate="one_to_one")
    if len(joined) != len(candidate) or not joined.is_pos.eq(joined.is_pos_ref).all():
        raise ValueError("Paired case membership or labels differ")
    if not joined.group.eq(joined.group_ref).all():
        raise ValueError("Paired resampling group IDs differ")
    return joined


def paired(candidate, reference, draws):
    rows = []
    for dataset, observed in candidate.groupby("dataset"):
        joined = align(observed, reference[reference.dataset.eq(dataset)])
        positives = joined[joined.is_pos]
        for population, frame in (("positive", positives), ("small", positives[positives.gt_area_fraction.lt(.01)])):
            for metric in ("dice", "f2", "zero_overlap"):
                image = frame.assign(delta=frame[metric] - frame[f"{metric}_ref"])
                image = image.groupby(IMAGE + ["group"], as_index=False).delta.mean()
                if image.empty:
                    continue
                point, low, high, p = image_bootstrap(image, "delta", grouped=True, draws=draws)
                rows.append((dataset, observed.variant.iloc[0], reference.variant.iloc[0], population,
                             metric, len(image), frame.seed.nunique(), point, low, high, p))
    return rows


def additions(teachers):
    union = teachers[teachers.variant.eq(UNION)]
    records = []
    for reference in CONTROLS:
        baseline = teachers[teachers.variant.eq(reference)]
        joined = union.merge(baseline[KEY + ["tp", "fp"]], on=KEY, suffixes=("", "_ref"), validate="one_to_one")
        if len(joined) != len(union):
            raise ValueError("Teacher addition comparison has missing cases")
        true_added = joined.tp - joined.tp_ref
        false_added = joined.fp - joined.fp_ref
        if (true_added.lt(0) | false_added.lt(0)).any():
            raise ValueError("Resized hard union should contain both resized branch masks")
        joined = joined.assign(true_added=true_added, false_added=false_added)
        for subgroup, selected in (
            ("positive", joined[joined.is_pos]),
            ("small", joined[joined.is_pos & joined.gt_area_fraction.lt(.01)]),
            ("empty", joined[~joined.is_pos]),
        ):
            counts = selected.groupby(["dataset", "site"])[["true_added", "false_added"]].sum().reset_index()
            total = counts.true_added + counts.false_added
            counts["added_precision"] = counts.true_added / total.where(total.ne(0))
            records.append(counts.assign(reference=reference, population=subgroup))
    return pd.concat(records, ignore_index=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=OUT, help="same directory as the benchmark runner")
    out = parser.parse_args().out_dir
    controls = completed(out / "crop-controls", "*/seed*/complete.json")
    if controls.empty:
        parser.error(f"No completed crop-control runs under {out}")
    union = controls[controls.variant.eq(UNION)]
    archive = completed(CROP_ARCHIVE / "repeat", "*/seed*/complete.json")
    archive = archive[archive.variant.eq(CONTROL)]
    checked = align(union, archive).assign(delta=lambda row: row.dice - row.dice_ref)
    coverage = checked[["site", "seed"]].drop_duplicates()
    if set(coverage.itertuples(index=False, name=None)) != {(s, seed) for s in SITES for seed in SEEDS}:
        raise ValueError("Run the crop controls with all five seeds at each site before building the final tables")
    integrity = checked.groupby(["site", "seed"]).delta.agg(
        images="size", mean_difference="mean", max_abs_difference=lambda x: x.abs().max())
    write_csv(integrity.reset_index(), out / "union_archive_audit.csv")

    losses = completed(out / "rpanet-port", "*/seed*/complete.json")
    rpg = completed(out / "rpg-sam", "*/seed*/complete.json")
    keys = completed(out / "keyvitseg-source", "seed*/complete.json")
    crop_teachers = completed(out / "crop-controls", "*/seed*/complete.json", "teacher_per_image.csv")
    rpg_teachers = completed(out / "rpg-sam", "*/seed*/complete.json", "teacher_per_image.csv")
    write_csv(additions(crop_teachers), out / "teacher_added_pixels.csv")
    for filename, frame in (
        ("students", pd.concat([controls, losses, rpg, keys], ignore_index=True)),
        ("teachers", pd.concat([crop_teachers, rpg_teachers], ignore_index=True)),
    ):
        write_csv(add_retention(frame, summarize(frame, False)), out / f"{filename}.csv")
        write_csv(summarize(frame, True), out / f"{filename}_by_center.csv")
        write_csv(summarize(frame, False, True), out / f"{filename}_by_size.csv")

    old = archive_scores()
    refs = [controls[controls.variant.eq(name)] for name in CONTROLS]
    refs += [old[old.variant.eq(name)] for name in ("source_448", "stable_repair_tv3")]
    if not losses.empty:
        refs.append(losses)
    records = []
    for other in refs:
        available = other[KEY].drop_duplicates()
        records.extend(paired(union.merge(available, on=KEY, validate="one_to_one"), other, 20_000))
    local = controls[controls.variant.eq("local_crops_only")]
    for reference in ("source_448", "stable_repair_tv3"):
        records.extend(paired(local, old[old.variant.eq(reference)], 20_000))
    result = pd.DataFrame(records, columns=("dataset", "candidate", "reference", "population", "metric",
                                            "n_images", "seeds", "delta", "ci_low", "ci_high", "p_raw"))
    family = (result.candidate.eq(UNION) & result.reference.isin(CONTROLS)
              & result.metric.eq("dice") & result.population.eq("positive")
              & np.isfinite(result.p_raw))
    result.loc[family, "p_holm_eight_crop_contrasts"] = holm(result.loc[family, "p_raw"])
    write_csv(result, out / "paired.csv")


if __name__ == "__main__":
    main()
