"""Controlled crop-teacher continuation and training-free retention experiments."""

import argparse
from copy import deepcopy
import json
from shutil import copy2
import time

import numpy as np
import pandas as pd
from PIL import Image
import torch

from scripts.cache_extension_features import read_config
from scripts.global_local_training import CONTROL, evaluate_holdout, write_stage_scores
from scripts.global_local_views import AGGREGATORS, GEOMETRIES, SIZE, aggregate_crops, crop_boxes, original_box, predict_crops
from scripts.make_final_tables import read
from scripts.recall_training import Arm, cached_source, fit, source_dice
from scripts.run_dice_extensions import predict
from scripts.run_global_local import (
    A, E, LO_GRID, ROOT, SEEDS, SITES, SOURCE_TRAIN, SOURCE_VAL, archive_views, base_models,
    cache_features, count, evaluate, get_site, native_masks, teacher_path, write_csv,
)


OUT = ROOT / "outputs/21_crop_extension"
ARCHIVE = ROOT / "outputs/20_global_local"
PILOTS = ("C2", "C4", "ETIS")
HEADS = ("full_continuation", "uniform_tiles", "stratified_tiles")
CROP_HEADS = HEADS[1:]
BUCKETS = ("background", "partial", "small", "intact")
STRATA_MASS = np.array((.35, .25, .25, .15))
CROP = "grid3"
SOURCE_STEPS = 200
MIDPOINTS = ("all_midpoint", "parameter_midpoint", "batchnorm_midpoint")
LIGHT = "parameter_75pct_adapted"


def visibility_bucket(total, visible, resized_foreground, crop_pixels):
    if resized_foreground == 0:
        return "background"
    if visible < total:
        return "partial"
    return "small" if resized_foreground / crop_pixels <= .04 else "intact"


def aligned_training_crops(source):
    folder = OUT / "source_tiles"
    folder.mkdir(parents=True, exist_ok=True)
    file = folder / "sampling_manifest.csv"
    labels_file = folder / "targets.npy"
    if file.exists() and labels_file.exists():
        known = read(file)
        if known.filename.drop_duplicates().tolist() != source.rows.filename.tolist():
            raise ValueError("Crop label order differs from the feature cache")
        return np.load(labels_file, mmap_mode="r"), known
    boxes = crop_boxes(*GEOMETRIES[CROP])
    masks = np.empty((len(source.rows)*len(boxes), SIZE, SIZE), bool)
    rows = []
    for key, (path, size) in enumerate(zip(source.masks, source.sizes)):
        with Image.open(path) as image:
            mask = image.convert("L")
            if mask.size != tuple(size):
                raise ValueError(f"Source mask and image dimensions differ: {path}")
            total = np.count_nonzero(np.asarray(mask) >= 128)
        for index, box in enumerate(boxes):
            pixel_box = original_box(box, mask.size)
            tile = mask.crop(pixel_box)
            visible = np.count_nonzero(np.asarray(tile) >= 128)
            resized = np.asarray(tile.resize((SIZE, SIZE), Image.Resampling.NEAREST)) >= 128
            foreground = resized.sum()
            row_id = key*len(boxes)+index
            masks[row_id] = resized
            rows.append((source.rows.filename.iloc[key], row_id, index, *pixel_box, total, visible, foreground,
                         visibility_bucket(total, visible, foreground, resized.size)))
    columns = ("filename", "crop_id", "tile_index", "x0", "y0", "x1", "y1", "source_fg", "visible_fg",
               "tile_fg_256", "category")
    np.save(labels_file, masks)
    inventory = pd.DataFrame(rows, columns=columns)
    write_csv(inventory, file)
    return masks, inventory


def draw_indices(categories, n, seed, stratified):
    rng = np.random.default_rng(seed)
    probability = None
    if stratified:
        counts = np.array([(categories == label).sum() for label in BUCKETS])
        if np.any(counts == 0) or counts.sum() != len(categories):
            raise ValueError("Expected nonempty, disjoint crop sampling strata")
        masses = dict(zip(BUCKETS, STRATA_MASS/counts))
        probability = np.array([masses[category] for category in categories])
    return rng.choice(len(categories), size=n, replace=True, p=probability)


def detector_from(path, device):
    metadata = torch.load(path, map_location="cpu", weights_only=True)
    head = A.PatchDecoder().to(device).eval()
    head.load_state_dict(metadata["model"])
    return head, metadata


def save_head(path, head, **settings):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    torch.save({"model": {key:value.detach().cpu() for key,value in head.state_dict().items()},
                "source": "DINOv2 ViT-S/14 448", **settings}, temporary)
    temporary.replace(path)


def head_file(method, seed):
    return OUT / "heads" / f"{method}_seed{seed}.pt"


def train_source_heads(config, seed, methods, device, batch):
    site = get_site(config, SOURCE_TRAIN, seed)
    anchor, _ = base_models(seed, device)
    crop_inputs = None
    n = SOURCE_STEPS*A.FT_BS
    for method in methods:
        path = head_file(method, seed)
        if path.exists():
            continue
        if method == "full_continuation":
            tokens, masks = site.tokens, native_masks(site.masks)
            categories = np.repeat("full_image", len(masks))
        else:
            if crop_inputs is None:
                features = cache_features(site, (CROP,), device, batch)[CROP]
                masks, inventory = aligned_training_crops(site)
                crop_inputs = (features.reshape(-1, LO_GRID**2, 384), masks, inventory.category.to_numpy())
            tokens, masks, categories = crop_inputs
        idx = draw_indices(categories, n, seed, method == "stratified_tiles")
        selected_labels = masks[idx]
        candidate_input = tokens[idx].astype(np.float32, copy=False)
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        started = time.perf_counter()
        updated = fit(anchor, candidate_input, Arm(method, selected_labels, np.ones_like(selected_labels)),
                      seed, device, steps=SOURCE_STEPS)
        torch.cuda.synchronize(device)
        counts = pd.Series(categories[idx]).value_counts()
        settings = {"method": method, "seed": seed, "updates": SOURCE_STEPS, "samples": n, "pool_size": len(masks),
                    "training_tile_counts": {str(key):int(value) for key,value in counts.items()},
                    "fit_seconds": time.perf_counter()-started, "peak_cuda_mib": torch.cuda.max_memory_allocated(device)/2**20}
        save_head(path, updated, **settings)
        E.write_json(path.with_suffix(".json"), settings)
        print(f"Completed {method} seed {seed} with crops {counts.to_dict()}", flush=True)
        del candidate_input, selected_labels


def local_map_path(method, site, seed):
    return OUT / "local_maps" / method / site.name / f"seed{seed}.npy"


def local_maps(method, site, seed, device, batch):
    idx = AGGREGATORS.index("max")
    if method == "original":
        with np.load(teacher_path(site, seed, "original", CROP)) as maps:
            return maps["predictions"][idx]
    path = local_map_path(method, site, seed)
    if not path.exists():
        head, _ = detector_from(head_file(method, seed), device)
        features = cache_features(site,(CROP,),device,batch)[CROP]
        started = time.perf_counter()
        crops = predict_crops(head, features, device)
        aggregate, _, _ = aggregate_crops(crops, CROP)
        seconds = time.perf_counter()-started
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_suffix(".tmp.npy")
        np.save(temp, aggregate[idx])
        temp.replace(path)
        E.write_json(path.with_suffix(".json"), {"decoder_and_stitch_seconds":seconds,
                                                "images":len(site.rows),"device":str(device)})
    return np.load(path, mmap_mode="r")


def calibrate(config, seed, device, batch):
    site = get_site(config,SOURCE_VAL,seed)
    anchor, _ = base_models(seed,device)
    g = archive_views(site,seed,anchor,device)[0]>=.5
    truth = native_masks(site.masks)
    recoverable = truth & ~g
    old = local_maps("original",site,seed,device,batch)
    minimum = .95*np.count_nonzero((old>=.5)&recoverable)
    thresholds = {}
    rows = []
    for method in ("original",*HEADS):
        local = local_maps(method,site,seed,device,batch)
        method_rows = []
        for thresh in (.50,.55,.60,.65,.70,.75,.80,.85,.90,.95):
            add = (local>=thresh)&~g
            score = evaluate(site,seed,method,(g|add).astype(np.float32))
            true = np.count_nonzero(add & truth)
            n = np.count_nonzero(add)
            record = {"method":method,"threshold":thresh,"dice":score.loc[score.is_pos,"dice"].mean(),
                      "true_added":int(true),"added_precision":true/n if n else np.nan,"eligible":bool(true>=minimum)}
            method_rows.append(record)
        possible = [r for r in method_rows if r["eligible"]]
        best = max(possible,key=lambda r:(r["dice"],r["true_added"])) if possible else method_rows[0]
        thresholds[method]=best["threshold"]
        rows.extend(method_rows)
        print(f"Source-calibrated {method}: {best}",flush=True)
    write_csv(pd.DataFrame(rows),OUT/"source_threshold_curve.csv")
    E.write_json(OUT/"source_thresholds.json",{
        "source":"Kvasir validation","calibration_seed":seed,"thresholds":thresholds,
        "minimum_true_addition_pixels":float(minimum),
    })


def thresholds_for(calibrated):
    if not calibrated:
        return {}
    return json.loads((OUT/"source_thresholds.json").read_text())["thresholds"]


def teacher_audit(site, seed, device, batch, methods, calibrated=False):
    folder = OUT/("teacher_calibrated" if calibrated else "teacher")/site.name/f"seed{seed}"
    if (folder/"complete.json").exists():
        return
    folder.mkdir(parents=True, exist_ok=True)
    anchor, _ = base_models(seed, device)
    global_map = archive_views(site,seed,anchor,device)[0]
    truth = native_masks(site.masks)
    g = global_map >= .5
    baseline = evaluate(site,seed,"original_global",global_map)
    scores = [baseline]
    if "full_continuation" in methods:
        full_head, _ = detector_from(head_file("full_continuation",seed),device)
        prediction = predict(full_head,site.tokens,LO_GRID,device)
        scores.append(evaluate(site,seed,"continued_global",prediction))
    rows = []
    cutoffs = thresholds_for(calibrated)
    arms = [("original","original",.5)]
    if calibrated:
        arms.append(("original","original_calibrated",cutoffs["original"]))
    arms.extend((method,method,cutoffs.get(method,.5)) for method in methods)
    for method, label, cutoff in arms:
        local = local_maps(method,site,seed,device,batch)
        scores.append(evaluate(site,seed,f"{label}_local",local))
        mask = local >= cutoff
        union = g | mask
        union_scores = evaluate(site,seed,f"{label}_union",union.astype(np.float32))
        scores.append(union_scores)
        new = mask & ~g
        alternative = pd.DataFrame({
            "good_added": count(new & truth), "bad_added": count(new & ~truth),
            "gt_pixels": count(truth), "anchor_missing_fg": count(~g & truth),
            "anchor_missed": baseline.tp.eq(0) & baseline.is_pos,
            "new_localization": baseline.tp.eq(0) & baseline.is_pos & union_scores.localized_iou10.eq(1),
            "new_any_overlap": baseline.tp.eq(0) & baseline.is_pos & union_scores.tp.gt(0),
            "is_pos":baseline.is_pos, "gt_area_fraction":baseline.gt_area_fraction,
        })
        rows.append(site.annotate(alternative,label,seed,np.arange(len(truth))))
    write_stage_scores(folder,pd.concat(scores,ignore_index=True))
    write_csv(pd.concat(rows,ignore_index=True),folder/"additions.csv")
    E.write_json(folder/"complete.json", {"site":site.name,"seed":seed,"methods":methods})
    print(f"Teacher feasibility completed on {site.name} seed {seed}",flush=True)


def baseline_folder(site, seed):
    folder = ARCHIVE/"repeat"/site/f"seed{seed}"
    marker = json.loads((folder/"complete.json").read_text())
    return ARCHIVE/marker["reused_from"] if "reused_from" in marker else folder


def original_student(site, seed, fold, device):
    model, metadata = detector_from(baseline_folder(site,seed)/f"{CONTROL}_fold{fold}.pt",device)
    if metadata["seed"] != seed or metadata["fold"] != int(fold):
        raise ValueError("Saved hard crop checkpoint differs from requested seed or fold")
    return model


def interpolate(source, adapted, method, fraction=.5):
    if method not in MIDPOINTS or not 0 <= fraction <= 1:
        raise ValueError("Unknown blend method or invalid midpoint fraction")
    start, finish = source.state_dict(), adapted.state_dict()
    names = set(dict(adapted.named_parameters()))
    blended = deepcopy(adapted)
    for name, target in finish.items():
        if method == "parameter_midpoint":
            change = name in names
        elif method == "batchnorm_midpoint":
            change = name.endswith(("running_mean","running_var"))
        else:
            change = True
        if change and target.is_floating_point():
            finish[name] = torch.lerp(start[name],target,fraction)
    blended.load_state_dict(finish)
    return blended.eval()


def endpoints(site, seed, stage):
    folder = OUT/stage/site.name/f"seed{seed}"
    folder.mkdir(parents=True,exist_ok=True)
    finished = (folder/"complete.json").exists()
    return folder, finished


def reuse_retention_pilot(folder, site, seed, method):
    stage = "retention_light" if method == LIGHT else "retention_pilot"
    pilot = OUT/stage/site.name/f"seed{seed}"
    if not (pilot/"complete.json").is_file():
        return False
    scores = read(pilot/"per_image.csv").query("variant == @method")
    costs = read(pilot/"cost.csv").query("variant == @method")
    if scores.empty:
        return False
    for checkpoint in pilot.glob(f"{method}_fold*.pt"):
        copy2(checkpoint,folder/checkpoint.name)
    write_stage_scores(folder,scores)
    write_csv(costs.assign(reused_from=stage),folder/"cost.csv")
    E.write_json(folder/"complete.json",{"site":site.name,"seed":seed,"methods":[method],"reused_from":stage})
    return True


def retention(site, seed, device, stage, blend):
    folder, finished = endpoints(site,seed,stage)
    if finished:
        return
    if stage == "retention_repeat" and reuse_retention_pilot(folder,site,seed,blend):
        return
    anchor, _ = base_models(seed,device)
    val_t, val_masks, val_sizes = cached_source()
    base = source_dice(predict(anchor,val_t,LO_GRID,device),val_masks,val_sizes)
    methods = {"retention_pilot":MIDPOINTS,"retention_light":(LIGHT,),"retention_repeat":(blend,)}[stage]
    rows, cost = [], []
    for fold in E.FOLD_IDS:
        ref = original_student(site.name,seed,fold,device)
        held = np.flatnonzero(site.rows.fold.to_numpy()==fold)
        native = native_masks([site.masks[i] for i in held])
        for method in methods:
            started = time.perf_counter()
            fraction = .75 if method == LIGHT else .5
            mix = "parameter_midpoint" if method == LIGHT else method
            new_model = interpolate(anchor,ref,mix,fraction)
            torch.cuda.synchronize(device)
            combine_s = time.perf_counter()-started
            source = source_dice(predict(new_model,val_t,LO_GRID,device),val_masks,val_sizes)
            preds = predict(new_model,site.tokens[held],LO_GRID,device)
            eval_rows, _ = evaluate_holdout(site,seed,method,held,preds,native)
            rows.append(eval_rows.assign(kvasir_dice=source,kvasir_source_dice=base))
            cost.append((site.name,seed,fold,method,combine_s,source,base))
            save_head(folder/f"{method}_fold{fold}.pt",new_model,fold=int(fold),seed=seed,
                      method=method,adapted_fraction=fraction)
    write_stage_scores(folder,pd.concat(rows,ignore_index=True))
    columns = ("site","seed","fold","variant","combine_seconds","kvasir_dice","kvasir_source_dice")
    write_csv(pd.DataFrame(cost,columns=columns),folder/"cost.csv")
    E.write_json(folder/"complete.json",{"site":site.name,"seed":seed,"methods":methods})
    print(f"Finished {folder.relative_to(OUT)}",flush=True)


def crop_students(site, seed, device, batch, methods, calibrated=False):
    folder, finished = endpoints(site,seed,"crop_students")
    if finished:
        return
    anchor, _ = base_models(seed,device)
    global_map = archive_views(site,seed,anchor,device)[0]
    cutoffs = thresholds_for(calibrated)
    target_masks = {method:(global_map>=.5)|(local_maps(method,site,seed,device,batch)>=cutoffs.get(method,.5))
                    for method in methods}
    val_t, val_masks, val_sizes = cached_source()
    base = source_dice(predict(anchor,val_t,LO_GRID,device),val_masks,val_sizes)
    rows, cost = [], []
    for fold in E.FOLD_IDS:
        held = np.flatnonzero(site.rows.fold.to_numpy()==fold)
        train = np.flatnonzero(site.rows.fold.to_numpy()!=fold)
        fit_tokens = site.tokens[train].astype(np.float32)
        native = native_masks([site.masks[i] for i in held])
        for method, masks in target_masks.items():
            variant = method+"_student"
            labels = masks[train]
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
            started = time.perf_counter()
            model = fit(anchor,fit_tokens,Arm(variant,labels,np.ones_like(labels)),seed,device)
            torch.cuda.synchronize(device)
            fit_seconds = time.perf_counter()-started
            peak = torch.cuda.max_memory_allocated(device)/2**20
            source = source_dice(predict(model,val_t,LO_GRID,device),val_masks,val_sizes)
            probabilities = predict(model,site.tokens[held],LO_GRID,device)
            outcome,_ = evaluate_holdout(site,seed,variant,held,probabilities,native)
            rows.append(outcome.assign(kvasir_dice=source,kvasir_source_dice=base))
            cost.append((site.name,seed,fold,variant,fit_seconds,peak,source,base))
            save_head(folder/f"{variant}_fold{fold}.pt",model,fold=int(fold),seed=seed,method=variant,
                      target_updates=A.FT_STEPS)
    write_stage_scores(folder,pd.concat(rows,ignore_index=True))
    columns = ("site","seed","fold","variant","fit_seconds","peak_cuda_mib","kvasir_dice","kvasir_source_dice")
    write_csv(pd.DataFrame(cost,columns=columns),folder/"cost.csv")
    E.write_json(folder/"complete.json",{"site":site.name,"seed":seed,"methods":methods})
    print(f"Finished {folder.relative_to(OUT)}",flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("train-source","calibrate","teacher","teacher-calibrated","retention-pilot","retention-light","retention-repeat","students"))
    parser.add_argument("--sites",nargs="+",default=PILOTS,choices=(*SITES,SOURCE_VAL))
    parser.add_argument("--seeds",nargs="+",type=int,default=[42],choices=SEEDS)
    parser.add_argument("--methods",nargs="+",default=HEADS,choices=(*HEADS,"original"))
    parser.add_argument("--calibrated",action="store_true")
    parser.add_argument("--blend",default=MIDPOINTS[0],choices=(*MIDPOINTS,LIGHT))
    parser.add_argument("--device",default="cuda:0")
    parser.add_argument("--batch-size",type=int,default=16)
    args = parser.parse_args()
    torch.set_num_threads(2)
    device = torch.device(args.device)
    config = read_config()
    for seed in args.seeds:
        if args.stage == "calibrate":
            calibrate(config,seed,device,args.batch_size)
            continue
        if args.stage == "train-source":
            train_source_heads(config,seed,args.methods,device,args.batch_size)
            continue
        for name in args.sites:
            site = get_site(config,name,seed)
            if args.stage in ("teacher","teacher-calibrated"):
                teacher_audit(site,seed,device,args.batch_size,args.methods,args.stage=="teacher-calibrated")
            elif args.stage == "students":
                crop_students(site,seed,device,args.batch_size,args.methods,args.calibrated)
            else:
                retention(site,seed,device,args.stage.replace("-","_"),args.blend)


if __name__ == "__main__":
    main()
