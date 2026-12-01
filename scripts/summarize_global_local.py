"""Summarize teacher feasibility and check the prespecified crop gate."""

import argparse
import json

import numpy as np
import pandas as pd

from scripts.make_final_tables import read
from scripts.recall_metrics import ratio
from scripts.run_confidence_agreement import write_csv
from scripts.run_global_local import OUT, PILOT, SOURCE_VAL


def pop(frame, size):
    if size == "small":
        return frame[frame.is_pos & frame.gt_area_fraction.lt(.01)]
    return frame


def read_feasibility(teacher, site):
    path = OUT / "feasibility" / teacher / site / "seed42"
    if not (path/"complete.json").exists():
        raise FileNotFoundError(path/"complete.json")
    return read(path/"per_image.csv"), read(path/"additions.csv")


def phi(frame, label):
    a, b, c, d = (frame[f"{label}_{key}"].sum() for key in
                  ("shared_error", "global_only", "local_only", "shared_correct"))
    den = np.sqrt(float(a+b)*(a+c)*(b+d)*(c+d))
    return (float(a)*d-float(b)*c)/den if den else np.nan


def additions_stats(method, scores, additions, site):
    base = scores[scores.variant.eq("global448")].set_index("filename")
    if method == "whole_frame_repair":
        refined_name = "whole_frame_repair_mask"
    else:
        refined_name = f"{method}_union"
    local = scores[scores.variant.eq(method)].set_index("filename")
    repaired = scores[scores.variant.eq(refined_name)].set_index("filename")
    reference = scores[scores.variant.eq("whole_frame_repair_mask")].set_index("filename")
    inputs = additions[additions.variant.eq(method)].set_index("filename")
    if not (inputs.index.equals(base.index) and repaired.index.equals(base.index)):
        raise ValueError("Mismatched local teacher conditions")
    rows = []
    for size in ("all", "small"):
        rows_i = pop(inputs, size)
        indices = rows_i.index
        anchor_misses = base.loc[indices].tp.eq(0) & base.loc[indices].is_pos
        anchor_unlocalized = base.loc[indices].localized_iou10.eq(0)
        refined = repaired.loc[indices]
        n_total = rows_i.true_added.sum() + rows_i.false_added.sum()
        out = {"site": site, "variant": method, "size": size, "n_images": len(indices),
               "anchor_misses": int(anchor_misses.sum()), "true_added": int(rows_i.true_added.sum()),
               "false_added": int(rows_i.false_added.sum()),
               "added_precision": rows_i.true_added.sum()/n_total if n_total else np.nan,
               "added_gt_recall": rows_i.true_added.sum()/rows_i.gt_fg.sum(),
               "recalled_missing_fg": float(ratio(rows_i.true_added.sum(), rows_i.missed_fg.sum(), np.nan)),
               "recovered_any": int((anchor_misses & refined.tp.gt(0)).sum()),
               "recovered_iou10": int((anchor_misses & refined.localized_iou10.eq(1)).sum()),
               "new_localizations": int((anchor_unlocalized & refined.localized_iou10.eq(1)).sum()),
               "union_dice": refined.loc[refined.is_pos].dice.mean(),
               "union_f2": refined.f2.mean(),
               "union_recall": refined.recall.mean(),
               "union_specificity": refined.specificity.mean(),
               "negative_images_with_additions": int((~rows_i.is_pos & rows_i.false_added.gt(0)).sum()),
               "union_zero_overlap": refined.zero_overlap.mean(),
               "fg_error_phi": phi(rows_i, "fg"), "bg_error_phi": phi(rows_i, "bg")}
        if len(reference):
            out["recoveries_exclusive_to_local"] = int((anchor_misses & refined.localized_iou10.eq(1)
                                                       & reference.loc[indices].localized_iou10.eq(0)).sum())
        if len(local):
            observed = local.loc[indices]
            out["local_recovered_iou10"] = int((anchor_misses & observed.localized_iou10.eq(1)).sum())
            out["local_dice"] = observed.loc[observed.is_pos].dice.mean()
            out["local_f2"] = observed.f2.mean()
        rows.append(out)
    return rows


def summarize(teacher, sites):
    source_s, source_p = read_feasibility(teacher, SOURCE_VAL)
    source_rows = [row for method in source_p.variant.unique()
                   for row in additions_stats(method, source_s, source_p, SOURCE_VAL)]
    choice = max((row for row in source_rows if row["size"]=="all"),
                 key=lambda row: (row["union_f2"], row["added_precision"]))
    geometry, aggregation = choice["variant"].split("_")
    target_rows = []
    for site in sites:
        scores, additions = read_feasibility(teacher, site)
        target_rows.extend(row for method in additions.variant.unique()
                           for row in additions_stats(method, scores, additions, site))
    table = pd.DataFrame([*source_rows, *target_rows])
    write_csv(table, OUT/f"feasibility_additions_{teacher}.csv")
    evidence = []
    available = table[table["size"].eq("small")].set_index(["site", "variant"])
    for site in sites:
        candidate = available.loc[(site, choice["variant"])]
        old = available.loc[(site, "whole_frame_repair")]
        gain = candidate.added_precision > old.added_precision and candidate.true_added >= old.true_added
        rescued = int(candidate.recovered_iou10)
        exclusive = int(candidate.recoveries_exclusive_to_local)
        evidence.append({"site": site, "positive": bool(rescued and (exclusive or gain)),
                         "recovered_iou10": rescued, "exclusive_to_crop": exclusive,
                         "added_precision": float(candidate.added_precision),
                         "whole_frame_added_precision": float(old.added_precision)})
    gate = sum(row["positive"] for row in evidence) >= 2
    settings = {"teacher": teacher, "geometry": geometry, "aggregation": aggregation,
                "kvasir_union_f2": float(choice["union_f2"]), "gate_passed": gate, "evidence": evidence}
    path = OUT/f"feasibility_decision_{teacher}.json"
    path.write_text(json.dumps(settings, indent=2) + "\n")
    print(json.dumps(settings, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher", choices=("original", "crop_aware"), default="original")
    args = parser.parse_args()
    summarize(args.teacher, PILOT)


if __name__ == "__main__":
    main()
