"""Summarize pilot gates, matched intervals, and the crop extension report."""

import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from scripts.global_local_training import CONTROL
from scripts.make_final_tables import IMAGE, KEY, holm, image_bootstrap, read
from scripts.recall_metrics import summarize
from scripts.report_global_local import pct, pp, table
from scripts.run_crop_extension import ARCHIVE, CROP_HEADS, HEADS, LIGHT, MIDPOINTS, OUT, PILOTS, SEEDS, SITES, write_csv


COHORTS = {"PolypGen":6,"ETIS":1,"CVC-ClinicDB":1,"CVC-ColonDB":1}
METRICS = ("dice","iou","precision","recall","f2","zero_overlap","localized_iou10","specificity")
FIELDS = ("Dice","IoU","Precision","Recall","F2","Zero overlap","IoU ≥ 0.10","Specificity")
LABELS = {
    CONTROL:"Archived hard crop student",
    "all_midpoint":"Full-state midpoint", "parameter_midpoint":"Parameter-only midpoint",
    "batchnorm_midpoint":"BatchNorm-statistics-only midpoint",
    LIGHT:"75% adapted parameters, target BatchNorm statistics",
    "original_global":"Original always-global", "continued_global":"Full-image continuation, whole frame",
    "original_local":"Original local crops", "original_union":"Original hard union",
    "full_continuation_union":"Full-image continuation, hard union",
    "uniform_tiles_union":"Uniform crop teacher, hard union",
    "stratified_tiles_union":"Stratified crop teacher, hard union",
    "uniform_tiles_student":"Uniform crop teacher student",
    "stratified_tiles_student":"Stratified crop teacher student",
    "full_continuation_student":"Full-image continuation teacher student",
    "original_student":"Recalibrated original-teacher student",
    "original_calibrated_union":"Recalibrated original hard union",
}


def display(method):
    return LABELS.get(method,method.replace("_"," "))


def collect(stage, name="per_image.csv"):
    folders = [p.parent for p in sorted((OUT/stage).glob("*/*/complete.json"))]
    return pd.concat([read(p/name) for p in folders if (p/name).exists()],ignore_index=True) if folders else pd.DataFrame()


def archived():
    rows = [read(p) for p in sorted((ARCHIVE/"repeat").glob("*/*/per_image.csv"))]
    frame = pd.concat(rows,ignore_index=True)
    return frame[frame.variant.eq(CONTROL)]


def metrics(frame, sites, small=False):
    return summarize(frame,sites,small)


def metric_for(frame,site,method,metric):
    return float(frame.loc[(frame.site==site)&(frame.variant==method),metric].iloc[0])


def source_val_delta(frame, by_site):
    if "kvasir_source_dice" not in frame:
        return pd.DataFrame()
    key = ["dataset","site","variant"] if by_site else ["dataset","variant"]
    records = frame.drop_duplicates(["dataset","site","variant","seed","fold"])
    records = records.assign(kvasir_delta=records.kvasir_dice-records.kvasir_source_dice)
    per_site = records.groupby(["dataset","site","variant"],as_index=False).kvasir_delta.mean()
    return per_site.groupby(key,as_index=False).kvasir_delta.mean()


def matched_archive(frame, before):
    cohorts=frame[["dataset","site","seed"]].drop_duplicates()
    return before.merge(cohorts,on=["dataset","site","seed"],validate="many_to_one")


def decisions(phase, data, baseline):
    if not len(data):
        return None
    if not set(PILOTS).issubset(data.site.unique()):
        return None
    primary=metrics(data,True)
    small=metrics(data,True,True).query("mask_size == '<1%'")
    results=[]
    if phase.startswith("teacher"):
        refs=primary
        small_refs=small
        reference="original_union"
        candidates=[h+"_union" for h in HEADS]
    else:
        refs=metrics(matched_archive(data,baseline),True)
        small_refs=metrics(matched_archive(data,baseline),True,True).query("mask_size == '<1%'")
        reference=CONTROL
        candidates=list(MIDPOINTS) if phase=="retention_pilot" else sorted(data.variant.unique())
    for name in candidates:
        rows=[]
        for site in PILOTS:
            overall=metric_for(primary,site,name,"dice")-metric_for(refs,site,reference,"dice")
            f2=metric_for(small,site,name,"f2")-metric_for(small_refs,site,reference,"f2")
            row={"site":site,"dice_change":overall,"small_f2_change":f2}
            if phase.startswith("retention_"):
                row["kvasir_dice_change"]=metric_for(source_val_delta(data,True),site,name,"kvasir_delta")
            rows.append(row)
        mean_dice=float(np.mean([r["dice_change"] for r in rows]))
        mean_f2=float(np.mean([r["small_f2_change"] for r in rows]))
        if phase.startswith("retention_"):
            retained=sum(r["kvasir_dice_change"] >= -.005 for r in rows)
            passed=retained>=2 and mean_dice>=-.005 and mean_f2>=-.015
        else:
            passed=(sum(r["dice_change"]>=.0025 for r in rows)>=2 or
                    sum(r["small_f2_change"]>=.01 for r in rows)>=2) and mean_dice>=-.01
        results.append({"method":name,"passes":passed,"mean_dice_change":mean_dice,
                        "mean_small_f2_change":mean_f2,"sites":rows})
    eligible=[r["method"] for r in results if r["passes"]]
    if phase.startswith("retention_"):
        payload={"expand":eligible[:1],"variants":results}
    elif phase.startswith("teacher"):
        crop_trial=any(name in eligible for name in (h+"_union" for h in CROP_HEADS))
        candidate_trial=list(CROP_HEADS) if crop_trial else []
        if "full_continuation_union" in eligible:
            candidate_trial.insert(0,"full_continuation")
        payload={"student_pilot":candidate_trial,"variants":results}
    else:
        order=sorted((r for r in results if r["passes"]),key=lambda r:r["mean_dice_change"],reverse=True)
        payload={"expand":[r["method"].removesuffix("_student") for r in order[:1]],"variants":results}
    (OUT/f"{phase}_decision.json").write_text(json.dumps(payload,indent=2)+"\n")
    return payload


def compare(new, baseline, draws):
    out=[]
    for (dataset,method), data in new.groupby(["dataset","variant"]):
        control=baseline[baseline.dataset.eq(dataset)]
        names=["dice","recall","f2","zero_overlap","localized_iou10","is_pos"]
        linked=data.merge(control[KEY+names],on=KEY,suffixes=("","_baseline"),validate="one_to_one")
        if len(linked)!=len(data) or (linked.is_pos!=linked.is_pos_baseline).any():
            raise ValueError(f"Paired data differ for {dataset}/{method}")
        for pop, sub in (("all_positive",linked[linked.is_pos]),
                         ("small",linked[linked.is_pos & linked.gt_area_fraction.lt(.01)])):
            for metric in names[:-1]:
                pairs=(sub.assign(delta=sub[metric]-sub[f"{metric}_baseline"]).groupby(IMAGE)
                       .agg(delta=("delta","mean"),group=("group","first")).reset_index())
                if pairs.empty:
                    continue
                point, low, high, p = image_bootstrap(pairs,"delta",grouped=True,draws=draws)
                out.append((dataset,method,pop,metric,len(pairs),pairs.site.nunique(),sub.seed.nunique(),
                            point,low,high,p))
    result=pd.DataFrame(out,columns=("dataset","variant","population","metric","images","sites","seeds",
                                     "delta","ci_low","ci_high","p_raw"))
    for _, block in result.groupby("variant"):
        rows=block[(block.metric=="dice")&(block.population=="all_positive")&(block.seeds==5)&
                   block.sites.eq(block.dataset.map(COHORTS))]
        if len(rows)==4:
            result.loc[rows.index,"p_holm_dice_family"]=holm(rows.p_raw.to_numpy())
    return result


def from_values(block, columns):
    return ([r.site,display(r.variant),*(pct(getattr(r,m)) for m in columns)] for r in block.itertuples())


def display_teacher(lines, stage, phase):
    scores=collect(stage)
    if scores.empty:
        return
    ordinary=metrics(scores,True)
    small=metrics(scores,True,True)
    write_csv(ordinary,OUT/f"{stage}_metrics.csv")
    write_csv(small,OUT/f"{stage}_by_size.csv")
    added=collect(stage,"additions.csv")
    rows=[]
    for population, part in (("all",added),("small",added[added.is_pos & added.gt_area_fraction.lt(.01)])):
        for (site,method), subset in part.groupby(["site","variant"]):
            sums=subset[["good_added","bad_added","gt_pixels","anchor_missed","new_localization","new_any_overlap"]].sum()
            precision = sums.good_added/(sums.good_added+sums.bad_added) if sums.good_added+sums.bad_added else np.nan
            e = subset[~subset.is_pos]
            rows.append({"site":site,"method":method,"population":population,"images":len(subset),
                         **sums.to_dict(),"added_precision":precision,"negative_images":len(e),
                         "negative_additions":int(e.bad_added.gt(0).sum()),"negative_pixels_added":int(e.bad_added.sum())})
    audit=pd.DataFrame(rows)
    write_csv(audit,OUT/f"{stage}_addition_audit.csv")
    retain=ordinary[ordinary.variant.str.endswith("_union")|ordinary.variant.isin(("original_global","continued_global"))]
    title = "Teacher feasibility at 0.5" if stage == "teacher" else "Teacher feasibility with source-calibrated thresholds"
    lines.extend((f"## {title}",
                  "The global and local teachers use the same original backbone. Here source-only means the head is fixed before it sees target images. "
                  "The crop mosaics and hard unions in this table require extra inference passes and serve as teacher diagnostics.",
                  table(["Site","Frozen teacher",*FIELDS],from_values(retain,METRICS))))
    detail=audit[audit.population.eq("small")]
    lines.append(table(["Site","Local teacher","Small images","New foreground precision","True pixels added","False pixels added",
                        "Previously missed images localized"],(
        [r.site,display(r.method),r.images,pct(r.added_precision),int(r.good_added),int(r.bad_added),int(r.new_localization)]
        for r in detail.itertuples())))
    lines.append(f"[Teacher scores]({stage}_metrics.csv) · [All sizes]({stage}_by_size.csv) · "
                 f"[Added-pixel counts and negative-frame audit]({stage}_addition_audit.csv)")
    if phase:
        methods=phase["student_pilot"]
        verdict = ("The teacher gate supports a broader pilot for " + ", ".join(display(m) for m in methods)
                   if methods else "All continuations fell short of the broader teacher gate")
        lines.append(verdict + f". [Gate values]({stage}_decision.json)")


def display_student(lines, phase, base, draws, title):
    current=collect(phase)
    if not len(current):
        return None
    joined=pd.concat([matched_archive(current,base),current],ignore_index=True)
    by_site=phase!="retention_repeat" and current.seed.nunique()==1
    summary=metrics(joined,by_site)
    small=metrics(joined,by_site,True)
    key=["dataset","site","variant"] if by_site else ["dataset","variant"]
    k=source_val_delta(joined,by_site)
    if len(k):
        summary=summary.merge(k,on=key,how="left",validate="one_to_one")
    write_csv(summary,OUT/f"{phase}_metrics.csv")
    write_csv(small,OUT/f"{phase}_by_size.csv")
    write_csv(metrics(joined,True),OUT/f"{phase}_centers.csv")
    paired=compare(current,base,draws)
    write_csv(paired,OUT/f"{phase}_paired.csv")
    if phase=="crop_students":
        calibration_ref=current[current.variant.eq("original_student")]
        if len(calibration_ref):
            calibration_pairs=compare(current[~current.variant.eq("original_student")],calibration_ref,draws)
            write_csv(calibration_pairs,OUT/"c2_against_recalibrated_original.csv")
    lines.extend((f"## {title}",
                  "Crop training uses 50 updates of the existing decoder. Midpoint variants reuse already adapted checkpoints and need zero additional gradient updates. "
                  "All comparisons share the original held-out folds. Kvasir is scored after the settings are fixed."))
    rows=[]
    for r in summary.itertuples():
        name=r.site if by_site else r.dataset
        selected=small[(small.variant==r.variant)&small.mask_size.eq("<1%")&
                       (small["site"]==name if by_site else small.dataset.eq(name))]
        size=selected.iloc[0] if len(selected) else None
        row=[name,display(r.variant),*(pct(getattr(r,m)) for m in METRICS),
             pct(size.dice) if size is not None else "—",pct(size.f2) if size is not None else "—",
             pp(getattr(r,"kvasir_delta",np.nan))]
        rows.append(row)
    lines.append(table(["Site or cohort","Method",*FIELDS,"Small Dice","Small F2","Kvasir Dice Δ (pp)"],rows))
    lines.append(f"[Per-center scores]({phase}_centers.csv) · [Size strata]({phase}_by_size.csv) · [Paired estimates]({phase}_paired.csv)")
    return summary


def retention_figure(pilot, lighter):
    if not pilot:
        return
    entries = pilot["variants"] + (lighter["variants"] if lighter else [])
    fig, axes = plt.subplots(1,3,figsize=(12,4.4),layout="constrained",sharex=True,sharey=True)
    for ax, site in zip(axes,PILOTS):
        for variant in entries:
            row = next(r for r in variant["sites"] if r["site"]==site)
            ax.scatter(100*row["kvasir_dice_change"],100*row["small_f2_change"],label=display(variant["method"]))
        ax.axvline(-.50,color="#475569",linestyle="--")
        ax.axhline(0,color="#64748b",linewidth=.8)
        ax.set(title=site,xlabel="Kvasir Dice change vs source (pp)")
    axes[0].set_ylabel("Small-polyp F2 change vs hard crop student (pp)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,ncol=2,loc="outside lower center",fontsize=8)
    fig.savefig(OUT/"retention_tradeoff.png",dpi=150)
    plt.close(fig)


def sampling_summary(lines):
    source = OUT/"source_tiles/sampling_manifest.csv"
    if not source.is_file():
        return
    frame=read(source)
    counts=frame.groupby("category").agg(tiles=("crop_id","size"),source_images=("filename","nunique")).reset_index()
    for method in CROP_HEADS:
        file=OUT/"heads"/f"{method}_seed42.json"
        weights=json.loads(file.read_text())["training_tile_counts"]
        counts[method+"_draws"]=counts.category.map(weights)
    write_csv(counts,OUT/"source_crop_sampling.csv")
    lines.extend(("## Crop sampling and training controls",
                  "All continuations start from the frozen 448 source model and use the same 200 decoder updates. "
                  "The uniform and stratified crop teachers receive the same 7,200 available crops. "
                  "Repeated draws from a rare category do not add independent examples.",
                  table(["Category","Available tiles","Unique source images","Uniform draws","Stratified draws"],
                        counts.itertuples(index=False,name=None)),
                  "[Sampling counts](source_crop_sampling.csv) · [Aligned tile manifest](source_tiles/sampling_manifest.csv)"))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gates",action="store_true")
    parser.add_argument("--draws",type=int,default=20000)
    args=parser.parse_args()
    baseline=archived()
    gates={}
    for phase in ("teacher","teacher_calibrated","retention_pilot","retention_light","crop_students"):
        data=collect(phase)
        if phase.startswith("teacher"):
            if data.empty:
                continue
            # Exclude Kvasir from the exploratory target feasibility gate.
            data=data[data.site.isin(PILOTS)]
        gates[phase]=decisions(phase,data,baseline)
    if args.gates:
        print(json.dumps(gates,indent=2),flush=True)
        return
    lines=["# Crop-aware teachers and source-retaining students",
           (OUT/"VERDICT.md").read_text().strip() if (OUT/"VERDICT.md").is_file() else "Completed experiment evidence.",
           "[Protocol and related work](PROTOCOL.md) · [Run log](RUN_LOG.md)"]
    sampling_summary(lines)
    for stage in ("teacher","teacher_calibrated"):
        display_teacher(lines,stage,gates.get(stage))
    if (OUT/"source_thresholds.json").is_file():
        lines.append("[Kvasir-only threshold settings](source_thresholds.json) · [Threshold trade-off table](source_threshold_curve.csv)")
    if display_student(lines,"crop_students",baseline,args.draws,"C2 teacher-to-student transfer diagnostic") is not None:
        path=OUT/"c2_against_recalibrated_original.csv"
        if path.is_file():
            lines.append("[C2 paired contrasts against the recalibrated original teacher](c2_against_recalibrated_original.csv)")
    display_student(lines,"retention_pilot",baseline,args.draws,"Source retention and BatchNorm ablation")
    display_student(lines,"retention_light",baseline,args.draws,"Lighter parameter interpolation")
    display_student(lines,"retention_repeat",baseline,args.draws,"Five-seed retention")
    if gates.get("retention_pilot"):
        retention_figure(gates["retention_pilot"],gates.get("retention_light"))
        lines.append("[Retention and small-polyp trade-off figure](retention_tradeoff.png) · "
                     "[Midpoint gate](retention_pilot_decision.json) · [Lighter blend gate](retention_light_decision.json)")
    support=[p for p in (OUT/"heads").glob("*seed42.json")]
    if support:
        heads=pd.DataFrame([json.loads(p.read_text()) for p in support])
        write_csv(heads,OUT/"source_training_cost.csv")
        lines.append("## Efficiency and reproducibility")
        lines.append("The student architecture and its single-pass deployment cost are the same as the saved crop baseline. "
                     "Local teacher training can reuse DINOv2 features and adds one source-stage continuation. "
                     "Midpoint construction combines two decoder states once. "
                     "[Head fit costs](source_training_cost.csv) · [Archived deployment profile](../18_final/profiles/deploy_448.csv)")
    (OUT/"RESULTS.md").write_text("\n\n".join(lines)+"\n")


if __name__=="__main__":
    main()
