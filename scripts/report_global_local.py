"""Build the global-local experiment report from completed artifacts."""

import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageOps

from scripts.global_local_training import CONTROL, EXTENSION, MILD, PRIMARY, UNVERIFIED_SOFT
from scripts.make_final_tables import IMAGE, KEY, holm, image_bootstrap, read
from scripts.recall_metrics import summarize
from scripts.run_global_local import CACHE, OUT, ROOT, PILOT, SEEDS, get_site, teacher_path
from scripts.cache_extension_features import read_config
from scripts.global_local_views import AGGREGATORS
from scripts.run_confidence_agreement import write_csv


COHORTS = {"PolypGen": 6, "ETIS": 1, "CVC-ClinicDB": 1, "CVC-ColonDB": 1}
BASELINES = ("source_448", "uniform", "agree_448_448", "confidence", "resolution_average",
             "stable_repair", "stable_repair_tv3", "lora_agreement")
FIELDS = ("dice", "iou", "precision", "recall", "f2", "zero_overlap", "localized_iou10", "specificity")
NAMES = {
    "source_448":"448 source-only", "uniform":"Uniform self-training", "agree_448_448":"Two-decoder agreement",
    "confidence":"Confidence matching", "resolution_average":"448 + 672 average", "stable_repair":"Stable 672 repair",
    "stable_repair_tv3":"Stable 672 repair + Tversky", "lora_agreement":"LoRA + agreement",
    CONTROL:"Unverified hard crop addition + Dice", PRIMARY:"Verified soft weighted crops + Tversky",
    UNVERIFIED_SOFT:"Unverified soft weighted crops + Tversky",
    "crop_probability_average":"Global–local probability average",
    "crop_verified_hard":"Verified hard crops + Dice", "crop_verified_soft":"Verified soft crops + Dice",
    "crop_verified_soft_weighted":"Verified soft weighted crops + Dice",
    "crop_verified_soft_tv":"Verified soft crops + Tversky",
    "crop_verified_hard_weighted_tv":"Verified hard weighted crops + Tversky",
    "crop_prototype_soft_weighted_tv":"Prototype-filtered soft weighted crops + Tversky",
    MILD:"Hard crop addition + bounded reliability", EXTENSION:"Hard crop addition + extension-only weights",
    "rpanet_port":"RPANet loss port", "adabn":"AdaBN", "offline_tent":"Offline Tent-style",
    "rpg_sam":"RPG-SAM (source support)", "rpg_sam_adapt":"Adaptation on RPG-SAM masks",
    "tell2adapt_rgb_port":"Tell2Adapt-style port", "biomedparse_rgb":"BiomedParse",
}


def name(value):
    return NAMES.get(value, value.replace("_", " "))


def pct(value):
    return "—" if pd.isna(value) else f"{100*value:.2f}%"


def pp(value):
    return "—" if pd.isna(value) else f"{100*value:+.2f}"


def table(header, rows):
    def render(items):
        return "| " + " | ".join(map(str, items)) + " |"
    return "\n".join([render(header), render(["---"]*len(header)), *(render(row) for row in rows)])


def collect(stage, filename="per_image.csv"):
    roots = [path.parent for path in sorted((OUT/stage).glob("*/seed*/complete.json"))]
    frames = [read(p/filename) for p in roots if (p/filename).is_file()]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def archive_scores():
    recall = ROOT/"outputs/19_recall"
    primary = read(recall/"archived_per_image.csv")
    repeat = pd.concat([read(p) for p in sorted((recall/"repeat").glob("*/seed*/per_image.csv"))], ignore_index=True)
    return pd.concat([primary, repeat[repeat.variant.eq("stable_repair_tv3")]], ignore_index=True)


def add_retention(frame, summary):
    if not {"kvasir_source_dice","kvasir_dice"}.issubset(frame.columns):
        return summary
    records = frame.drop_duplicates(["dataset","site","variant","seed","fold"])
    drift = (records.assign(kvasir_delta=records.kvasir_dice - records.kvasir_source_dice)
             .groupby(["dataset","variant","site"], as_index=False).kvasir_delta.mean()
             .groupby(["dataset","variant"], as_index=False).kvasir_delta.mean())
    return summary.merge(drift, on=["dataset","variant"], how="left", validate="one_to_one")


def export_summary(frame, prefix):
    if frame.empty:
        return frame
    for suffix, args in (("by_center",(True,)), ("small_and_other_sizes",(False,True)),
                         ("center_and_size",(True,True)), ("summary",(False,))):
        summary = summarize(frame, *args)
        if suffix == "summary":
            summary = add_retention(frame,summary)
        write_csv(summary, OUT/f"{prefix}_{suffix}.csv")
    return summary


def paired(new, reference, draws):
    rows = []
    contrasts = ((PRIMARY, CONTROL), (PRIMARY, UNVERIFIED_SOFT),
                 (PRIMARY, "source_448"), (PRIMARY, "stable_repair_tv3"),
                 (CONTROL, "source_448"), (CONTROL, "stable_repair_tv3"))
    for dataset, subset in new.groupby("dataset"):
        for candidate, other_name in contrasts:
            main = subset[subset.variant.eq(candidate)]
            other = subset[subset.variant.eq(other_name)]
            if other.empty:
                other = reference[(reference.dataset==dataset) & (reference.variant==other_name)]
            cols = ["dice","recall","f2","localized_iou10","is_pos"]
            delta = main.merge(other[KEY+cols], on=KEY, suffixes=("","_ref"), validate="one_to_one")
            if len(delta) != len(main) or (delta.is_pos!=delta.is_pos_ref).any():
                raise ValueError(f"Paired image membership differs: {dataset}/{candidate}/{other_name}")
            for pop, cohort in (("positive",delta[delta.is_pos]),("small",delta[delta.is_pos & delta.gt_area_fraction.lt(.01)])):
                for metric in cols[:-1]:
                    sample = (cohort.assign(change=cohort[metric]-cohort[f"{metric}_ref"])
                              .groupby(IMAGE).agg(change=("change","mean"), group=("group","first")).reset_index())
                    if sample.empty:
                        continue
                    point, low, high, p = image_bootstrap(sample,"change",grouped=True,draws=draws)
                    rows.append((dataset,candidate,other_name,pop,metric,len(sample),sample.site.nunique(),
                                 cohort.seed.nunique(),point,low,high,p))
    result = pd.DataFrame(rows, columns=("dataset","candidate","reference","population","metric","n_images","centers",
                                         "n_seeds","delta","ci_low","ci_high","p_raw"))
    interest = ((result.candidate==PRIMARY) & (result.reference==UNVERIFIED_SOFT) |
                (result.candidate==CONTROL) & (result.reference=="stable_repair_tv3"))
    mask = ((result.population=="positive")&(result.metric=="dice")&interest &
            result.centers.eq(result.dataset.map(COHORTS)) & result.n_seeds.eq(len(SEEDS)))
    if mask.sum()==2*len(COHORTS):
        result.loc[mask,"p_holm_dice_family"] = holm(result.loc[mask,"p_raw"].to_numpy())
    return result


def export_both_class_iou(frame):
    t,p,n,pixels = (frame[column].to_numpy() for column in ("tp","fp","fn","pixels"))
    fg = np.divide(t,t+p+n,out=np.ones(len(t)),where=t+p+n>0)
    tn = pixels-t-p-n
    bg = np.divide(tn,tn+p+n,out=np.ones(len(tn)),where=tn+p+n>0)
    frame = frame.assign(fg=fg,mean_class_iou=(fg+bg)/2)
    agg = (frame.groupby(["dataset","variant","site","filename"])[["fg","mean_class_iou"]].mean()
           .groupby(["dataset","variant","site"]).mean().groupby(["dataset","variant"]).mean())
    write_csv(agg.reset_index(), OUT/"both_class_iou.csv")


def plot_differences(rows):
    cases = ((CONTROL,"stable_repair_tv3"), (PRIMARY,UNVERIFIED_SOFT))
    fig, axes=plt.subplots(1,2,figsize=(11,4),layout="constrained")
    for (candidate,reference),ax in zip(cases,axes):
        sample = rows[(rows.candidate==candidate)&(rows.reference==reference)&
                      (rows.population=="positive")&(rows.metric=="dice")]
        sample=sample.sort_values("dataset")
        if sample.empty:
            continue
        ax.hlines(sample.dataset,sample.ci_low*100,sample.ci_high*100,color="#02676a")
        ax.scatter(sample.delta*100,sample.dataset,color="#02676a")
        ax.axvline(0,color="#4b5563",linestyle="--",lw=1)
        ax.set(title="Hard crop union vs stable 672 repair + Tversky" if candidate==CONTROL
                     else "Hard verifier effect with soft Tversky fixed",
               xlabel="Paired Dice change (percentage points)")
    fig.savefig(OUT/"paired_dice.png",dpi=150)
    plt.close(fig)


def score_rows(block, metrics):
    return ([name(row.variant), *(pct(getattr(row,m)) for m in metrics)] for row in block.itertuples())


def feasibility(lines, choice):
    original = read(OUT/"feasibility_additions_original.csv")
    selected = f"{choice['geometry']}_{choice['aggregation']}"
    lines.extend(("## Frozen teacher feasibility",
        "Each crop sees less surrounding anatomy and more pixels for the same part of the frame. "
        "The source-selected stitching rule preserves any strong crop response. This gives it the opportunity to recover small "
        "polyps and exposes it to false positives from folds and reflections. No student training entered this comparison."))
    headings = ["Site","Small images","Original misses","672 repair new localizations from misses","Crop new localizations from misses",
                "Exclusive to crops","672 addition precision","Crop addition precision"]
    units = []
    for site in PILOT:
        local, old = [original[(original.site==site) & original["size"].eq("small") & original.variant.eq(v)].iloc[0]
                      for v in (selected,"whole_frame_repair")]
        units.append([site,local.n_images,local.anchor_misses,old.recovered_iou10,local.recovered_iou10,
                      local.recoveries_exclusive_to_local,pct(old.added_precision),pct(local.added_precision)])
    lines.append(table(headings,units))
    lines.append("An exclusive recovery started with zero overlap using 448, reached IoU ≥ 0.10 with crop additions, "
                 "and stayed below IoU 0.10 with the 672 repair. Added-pixel precision is measured on the stitched native grid.")
    frames = [read(p) for p in sorted((OUT/"feasibility/original").glob("*/seed42/summary.csv"))]
    scores = pd.concat(frames,ignore_index=True)
    high_native = []
    for site in scores.site.unique():
        archived = ROOT/"outputs/19_recall/frozen"/site/"seed42/per_image.csv"
        if archived.is_file():
            data = read(archived)
            high_native.append(data[data.variant.eq("highres_source")])
    if high_native:
        scores = pd.concat([scores,summarize(pd.concat(high_native),True)],ignore_index=True)
    write_csv(scores,OUT/"feasibility_teacher_metrics.csv")
    main = scores[scores.variant.isin(("global448","highres_source","whole_frame_repair_mask",selected,selected+"_union"))]
    lines.append(table(["Site","Teacher or mask","Dice","IoU","Precision","Recall","F2","Zero overlap","IoU ≥ 0.10","Specificity"],
                       ([r.site,name(r.variant),*(pct(getattr(r,m)) for m in FIELDS)] for r in main.itertuples())))
    lines.append("[All crop metrics](feasibility_teacher_metrics.csv) · "
                 "[All aggregation rules, pixel errors, recoveries and additions](feasibility_additions_original.csv)")


def verifier(lines):
    proto = json.loads((OUT/"use_prototypes.json").read_text())
    parts, shapes = [], []
    for path in sorted((OUT/"verification_prototype").glob("*/seed42/additions.csv")):
        site = path.parents[1].name
        data = read(path)
        image = read(path.parent/"per_image.csv")
        sizes = image[image.variant.eq("global448")][["filename","gt_area_fraction","is_pos"]]
        joined = data.merge(sizes,on="filename",validate="many_to_one")
        proposals = read(path.parent/"regions.csv").merge(sizes,on="filename",validate="many_to_one")
        policy_cutoff = json.loads((OUT/"calibration_original.json").read_text())["policies"]["joint"]["threshold"]
        proposals = proposals.assign(accepted=proposals.joint >= policy_cutoff)
        for kind, block in proposals.groupby("extension"):
            for key, subset in (("all",block),("small",block[block.is_pos & block.gt_area_fraction.lt(.01)])):
                if subset.empty:
                    continue
                for condition, selected in (("unfiltered",subset),("joint",subset[subset.accepted])):
                    shapes.append({"site":site,"proposal_type":"extension" if kind else "new component",
                                   "population":key,"filter":condition,"proposals":len(selected),
                                   "precision":selected.true.sum()/selected.area.sum() if selected.area.sum() else np.nan,
                                   "true_added":selected.true.sum(),"false_added":(selected.area-selected.true).sum()})
        for key, frame in (("all",joined),("small",joined[joined.is_pos & joined.gt_area_fraction.lt(.01)])):
            rows = frame.groupby("variant",as_index=False)[["true_added","false_added","missing_gt","gt_fg"]].sum()
            rows["added_precision"] = rows.true_added/(rows.true_added+rows.false_added)
            rows["added_gt_recall"] = rows.true_added/rows.gt_fg
            rows["recovered_missing_fraction"] = rows.true_added/rows.missing_gt
            parts.append(rows.assign(site=site,population=key))
    region = pd.concat(parts,ignore_index=True)
    write_csv(region,OUT/"region_verification_summary.csv")
    write_csv(pd.DataFrame(shapes),OUT/"new_components_and_extensions.csv")
    lines.extend(("## Region verification and prototypes",
        "Confidence and support across overlapping views filter entire proposed additions. The Kvasir-calibrated policy "
        "allows small disconnected regions and preserves the global mask. The main verifier uses confidence and crop agreement. "
        f"Adding prototypes gave {pct(proto['source_precision_prototype'])} source added-pixel precision versus "
        f"{pct(proto['source_precision_joint'])} for the simpler verifier at the same minimum true-retention criterion."))
    show = region[region.variant.isin(("unfiltered","confidence","stability","joint","prototype")) & region.population.eq("all")]
    lines.append(table(["Site","Filter","Added precision","Share of global false-negative pixels recovered","True added","False added"],
        ([r.site,r.variant,pct(r.added_precision),pct(r.recovered_missing_fraction),r.true_added,r.false_added] for r in show.itertuples())))
    lines.append("[Verification outcomes by size](region_verification_summary.csv) · [New regions and extensions](new_components_and_extensions.csv) · [Calibrated thresholds](calibration_original.json) · "
                 "[Prototype decision](use_prototypes.json)")


def plot_verifier():
    fig, axes = plt.subplots(2,3,figsize=(13,7.3),layout="constrained",sharey=True)
    for i, site in enumerate(PILOT):
        path = OUT/"verification_prototype"/site/"seed42/curves.csv"
        frame = read(path)
        for j,(metric,axis_label) in enumerate((("retained_true_fraction","True local additions retained"),
                                               ("coverage","All proposed pixels retained"))):
            ax = axes[j,i]
            for method,line in frame.groupby("policy"):
                line = line.sort_values(metric)
                ax.plot(line[metric]*100,line.addition_precision*100,label=method)
            ax.set(title=site if j==0 else "",xlabel=f"{axis_label} (%)",xlim=(0,100),ylim=(0,100))
    for ax in axes[:,0]:
        ax.set_ylabel("Added-pixel precision (%)")
    handles, names = axes[0,0].get_legend_handles_labels()
    fig.legend(handles,names,loc="outside lower center",ncols=4)
    fig.savefig(OUT/"region_precision_recovery.png",dpi=150)
    plt.close(fig)


def plot_examples(choice):
    from scripts.global_local_regions import propose
    from scripts.run_dice_extensions import A
    from scripts.run_recall_study import original_mask

    config = read_config()
    tiles = []
    threshold = json.loads((OUT/"calibration_original.json").read_text())["policies"]["joint"]["threshold"]
    for site_name in PILOT:
        folder = OUT/"verification"/site_name/"seed42"
        summary = read(folder/"per_image.csv")
        global_scores = summary[summary.variant.eq("global448")].set_index("filename")
        open_scores = summary[summary.variant.eq("unfiltered")].set_index("filename")
        misses = global_scores[(global_scores.tp==0) & global_scores.is_pos & global_scores.gt_area_fraction.lt(.01)]
        candidates = open_scores.loc[misses.index].sort_values("dice",ascending=False)
        chosen = list(candidates.head(1).index)
        if site_name == "C4":
            negatives = open_scores[~open_scores.is_pos].sort_values("fp",ascending=False)
            chosen.extend(negatives.head(1).index.tolist())
        site = get_site(config,site_name,42)
        with np.load(teacher_path(site,42,choice["teacher"],choice["geometry"])) as view:
            probabilities=view["predictions"][AGGREGATORS.index(choice["aggregation"])]
            votes, cover = view["votes"], view["coverage"]
        glob = np.load(ROOT/"data/recall"/f"frozen_probs_{site_name}_seed42.npy",mmap_mode="r")[0]
        for exact in chosen:
            i = site.rows.index[site.rows.filename.eq(exact)][0]
            current = propose(glob[i],probabilities[i],votes[i],cover)
            with Image.open(site.images[i]) as image:
                rgb=ImageOps.contain(image.convert("RGB"),(390,220))
            examples = (original_mask(site.masks[i]), glob[i]>=.5,
                        (glob[i]>=.5)|(current.labels>0),
                        (glob[i]>=.5)|current.select("joint",threshold))
            tiles.append((site_name,rgb,examples,exact))
    figure, axes = plt.subplots(len(tiles),5,figsize=(12,2*len(tiles)),layout="constrained",squeeze=False)
    for (site,rgb,examples,_), panels in zip(tiles,axes):
        for j,(label,ax) in enumerate(zip([site,"Annotation","Global 448","Unverified union","Verified union"],panels)):
            ax.imshow(rgb)
            if j:
                bits = np.asarray(Image.fromarray(examples[j-1]).convert("L").resize(rgb.size,Image.Resampling.NEAREST))
                ax.imshow(np.ma.masked_equal(bits,0),alpha=.5,cmap="autumn",vmin=0,vmax=255)
            ax.set_title(label,fontsize=9)
            ax.axis("off")
    figure.savefig(OUT/"crop_examples.png",dpi=140)
    plt.close(figure)
    write_csv(pd.DataFrame({"site":[t[0] for t in tiles],"filename":[t[3] for t in tiles]}),OUT/"crop_example_ids.csv")


def costs(lines):
    parts = [pd.DataFrame([json.loads(p.read_text())]) for p in CACHE.glob("*/features_*.json")]
    transfer = pd.concat([collect(stage,"cost.csv").assign(stage=stage) for stage in ("ablation","gentle","repeat")],
                         ignore_index=True)
    if parts:
        per_site = pd.concat(parts,ignore_index=True)
        per_site["encoder_ms_per_crop"] = per_site.encoder_wall_seconds/per_site.encoder_passes*1000
        write_csv(per_site,OUT/"teacher_encoder_cost.csv")
        prof = per_site.encoder_ms_per_crop.median()
        lines.append(f"Cached crop preparation took a median {prof:.1f} ms per 448 encoder crop on an L4, "
                     "including image loading and crop processing. The selected geometry uses nine additional encoder passes. "
                     "The deployment graph retains one 448 encoder and the original decoder. "
                     "[Teacher cost](teacher_encoder_cost.csv) · [Archived end-to-end deployment profile](../18_final/profiles/deploy_448.csv)")
    if len(transfer):
        transfer["decoder_ms_per_image"] = transfer.decoder_eval_seconds/transfer.test_images*1000
        write_csv(transfer,OUT/"student_fit_cost.csv")
        fresh = transfer[transfer.reused_from.isna()] if "reused_from" in transfer else transfer
        lines.append(f"Median training time was {fresh.train_seconds.median():.2f} seconds per 50-update fit. "
                     f"Median batch-amortized decoder time on already cached features was {fresh.decoder_ms_per_image.median():.2f} ms per frame. "
                     "Original full-frame feature cost applies at deployment. [Fold cost and retention](student_fit_cost.csv)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--draws",type=int,default=20000)
    args = parser.parse_args()
    choice=json.loads((OUT/"feasibility_decision_original.json").read_text())
    lines=["# Reliability-guided global–local polyp segmentation",
           (OUT/"VERDICT.md").read_text().strip() if (OUT/"VERDICT.md").exists() else
           "This report records the completed global–local feasibility, verification and student experiments.",
           "[Protocol and literature](PROTOCOL.md) · [Method and equations](METHOD.md) · [Settings](settings.json) · [Run log](RUN_LOG.md)"]
    feasibility(lines,choice)
    verifier(lines)
    plot_verifier()
    plot_examples(choice)
    archive=archive_scores()
    pilot=collect("ablation")
    if len(pilot):
        export_summary(pilot,"ablation")
        teacher = collect("ablation","teacher_per_image.csv")
        transfer = summarize(pilot,True).merge(summarize(teacher,True),on=["dataset","site","variant"],suffixes=("_student","_teacher"))
        transfer["dice_transfer_delta"] = transfer.dice_student-transfer.dice_teacher
        transfer["recall_transfer_delta"] = transfer.recall_student-transfer.recall_teacher
        transfer["f2_transfer_delta"] = transfer.f2_student-transfer.f2_teacher
        write_csv(transfer,OUT/"teacher_student_transfer.csv")
        lines.extend(("## Matched student ablations",
                      "All pilot student rows use seed 42, the original checkpoint and grouped evaluation. "
                      "The crop-based control uses all additions and ordinary Dice. The soft Tversky no-verification row "
                      "isolates the acceptance filter while holding fusion, reliability weights and loss fixed."))
        for site, group in summarize(pilot,True).groupby("site"):
            lines.extend((f"### {site}",table(["Method","Dice","IoU","Precision","Recall","F2","Zero overlap"],
                                              score_rows(group,FIELDS[:6]))))
        lines.append("### Transfer from crop masks to the deployed student")
        selected = transfer[transfer.variant.isin((CONTROL,PRIMARY))]
        lines.append(table(["Site","Supervision","Teacher Dice","Student Dice","Teacher F2","Student F2"],(
            [r.site,name(r.variant),pct(r.dice_teacher),pct(r.dice_student),pct(r.f2_teacher),pct(r.f2_student)]
            for r in selected.itertuples())))
        lines.append("[Pilot size strata](ablation_small_and_other_sizes.csv) · [Transfer metrics](teacher_student_transfer.csv)")
    gentle=collect("gentle")
    if len(gentle):
        matches=pilot[pilot.variant.eq(CONTROL)]
        gentle_display=pd.concat([gentle,matches],ignore_index=True)
        export_summary(gentle_display,"gentle")
        lines.extend(("## Keeping proposed foreground while weighting reliability",
                       "The pilot persuaded us to keep all crop proposals in a new pair of arms. Both use the hard union and Dice. "
                       "The reliability score softly discounts added regions in one arm and only discounts extensions in the other. "
                       "The second choice preserves disconnected additions at full weight.",
                       table(["Site","Method","Dice","Precision","Recall","F2"],(
                           [row.site,name(row.variant),pct(row.dice),pct(row.precision),pct(row.recall),pct(row.f2)]
                           for row in summarize(gentle_display,True).itertuples())),
                       "[Bounded weight results and retention](gentle_summary.csv) · [Small-polyp metrics](gentle_small_and_other_sizes.csv)"))
    full=collect("repeat")
    if len(full):
        export_summary(full,"study")
        paired_rows=paired(full,archive,args.draws)
        write_csv(paired_rows,OUT/"paired_comparisons.csv")
        matching=full[["dataset","site","seed"]].drop_duplicates()
        matched_archive=archive.merge(matching,on=["dataset","site","seed"],validate="many_to_one")
        comparison=pd.concat([matched_archive,full],ignore_index=True)
        result=export_summary(comparison,"comparisons")
        export_both_class_iou(comparison)
        plot_differences(paired_rows)
        sizes=read(OUT/"comparisons_small_and_other_sizes.csv")
        small=sizes[sizes.mask_size.eq("<1%")]
        lines.extend(("## Comparison across target cohorts",
                      "The new and archived rows below are matched by site and available seed. The prior CVC confirmation and "
                      "its original statistics are preserved. All global–local comparisons are retrospective internal results."))
        for dataset,group in result.groupby("dataset",sort=False):
            cohorts=matching[matching.dataset.eq(dataset)]
            lines.append(f"### {dataset} · {cohorts.site.nunique()} sites · {cohorts.seed.nunique()} seeds")
            baseline=[*BASELINES,CONTROL,UNVERIFIED_SOFT,PRIMARY]
            group=group.set_index("variant").reindex(baseline).reset_index()
            rows=[]
            for r in group.itertuples():
                small_r=small[(small.dataset==dataset)&(small.variant==r.variant)]
                small_values=[pct(small_r.iloc[0][key]) for key in ("dice","recall","f2")] if len(small_r) else ["—"]*3
                rows.append([name(r.variant),*(pct(getattr(r,m)) for m in FIELDS), *small_values, pp(r.kvasir_delta)])
            lines.append(table(["Method","Dice","IoU","Precision","Recall","F2","Zero overlap","IoU ≥ 0.10","Specificity",
                                "Small Dice","Small recall","Small F2","Kvasir Dice Δ (pp)"],rows))
        ci=paired_rows[(paired_rows.population=="positive") & paired_rows.metric.eq("dice")]
        lines.append(table(["Dataset","Candidate","Reference","Dice Δ (pp)","95% paired CI (pp)","Seed count"],(
            [r.dataset,name(r.candidate),name(r.reference),pp(r.delta),f"[{pp(r.ci_low)}, {pp(r.ci_high)}]",r.n_seeds]
            for r in ci.itertuples())))
        lines.append("The paired bootstrap averages seeds per image and resamples recorded groups within each center. "
                     "The CSV includes Holm-adjusted p-values for the eight overall-Dice comparisons covering the verifier effect "
                     "and the hard crop method versus stable 672 repair + Tversky. The dataset history remains exploratory.")
        lines.append("[Per-center comparison](comparisons_by_center.csv) · [Paired tests and intervals](paired_comparisons.csv) · "
                     "[Size-stratified results](comparisons_small_and_other_sizes.csv) · [Both-class mean IoU](both_class_iou.csv) · "
                     "[Paired Dice figure](paired_dice.png)")
    lines.extend(("## External comparisons and interpretation",
        "The same-protocol archive includes AdaBN, offline Tent-style, a local RPANet loss port, an RPG-SAM comparison using a "
        "labeled support image and a Tell2Adapt-style RGB port. The paper protocols have different training inputs, "
        "architectures or target access. BiomedParse reports PolypGen in its corpus. The archive records this exposure explicitly. "
        "[Comparable archived scores](../19_recall/related_local_baselines.csv) · [Original comparison inventory](../18_final/comparison_inventory.csv)",
        "HRDA already combines context and detail crops in joint source/target training. LGDA uses local image-context "
        "correction and online prototype correction. RPANet uses region contrastive learning and fuses different target "
        "predictions to calibrate pseudo-labels. The evaluated contribution is the measured value of full-frame overlapping "
        "crop proposals and reliability gating for a fixed 448 student. "
        "[HRDA](https://www.ecva.net/papers/eccv_2022/papers_ECCV/papers/136900370.pdf) · "
        "[LGDA](https://arxiv.org/abs/2308.14312) · [RPANet](https://arxiv.org/abs/2308.06665)",
        "## Cost and reproduction"))
    costs(lines)
    lines.append("[Qualitative recoveries and a false positive](crop_examples.png) · [Region precision–recovery figure](region_precision_recovery.png) · [Commands and run decisions](RUN_LOG.md)")
    (OUT/"RESULTS.md").write_text("\n\n".join(lines)+"\n")


if __name__=="__main__":
    main()
