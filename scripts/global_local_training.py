"""Source-calibrated region verification and matched global-local student fits."""

from dataclasses import replace
import json
import time

import numpy as np
import pandas as pd
from PIL import Image
import torch

from scripts.global_local_regions import (
    POLICIES, fit_prototypes, propose, prototype_map, refine, region_counts, sufficient_threshold,
)
from scripts.global_local_views import AGGREGATORS, GEOMETRIES, SIZE, crop_boxes, original_box
from scripts.recall_metrics import histogram_pr, probability_histogram, summarize
from scripts.recall_training import Arm, cached_source, fit, source_dice
from scripts.run_global_local import (
    A, E, LO_GRID, OUT, SOURCE_TRAIN, SOURCE_VAL, archive_views, base_models, cache_features,
    count, evaluate, get_site, native_masks, predictions_for, teacher_path, write_csv,
)
from scripts.run_dice_extensions import predict


PRIMARY = "crop_verified_soft_weighted_tv"
CONTROL = "crop_hard_unverified"
UNVERIFIED_SOFT = "crop_unverified_soft_weighted_tv"
MILD = "crop_hard_mild_weights"
EXTENSION = "crop_hard_extension_weights"
REPEAT_ARMS = (CONTROL, PRIMARY, UNVERIFIED_SOFT)
CHECKPOINTS = OUT / "checkpoints"


def checkpoint_path(seed):
    return CHECKPOINTS/f"crop_teacher_seed{seed}.pt"


def load_crop_teacher(seed, device):
    head = A.PatchDecoder().to(device).eval()
    head.load_state_dict(torch.load(checkpoint_path(seed), map_location="cpu", weights_only=True)["model"])
    return head


def crop_training_labels(site, geometry):
    boxes = crop_boxes(*GEOMETRIES[geometry])
    masks = []
    for path, size in zip(site.masks, site.sizes):
        with Image.open(path) as img:
            mask = img.convert("L")
            if mask.size != tuple(size):
                raise ValueError(f"Crop mask coordinates disagree with source image: {path}")
            crops = [mask.crop(original_box(box, mask.size)).resize((SIZE,SIZE), Image.Resampling.NEAREST) for box in boxes]
            masks.extend(np.asarray(crop) >= 128 for crop in crops)
    return np.stack(masks)


def fit_crop_teacher(config, seed, geometry, device, batch_size):
    path = checkpoint_path(seed)
    if path.is_file():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    source = get_site(config, SOURCE_TRAIN, seed)
    tokens = cache_features(source, (geometry,), device, batch_size)[geometry].reshape(-1, LO_GRID**2, 384)
    masks = crop_training_labels(source, geometry)
    anchor, _ = base_models(seed, device)
    started = time.perf_counter()
    model = fit(anchor, tokens.astype(np.float32), Arm("crop_teacher", masks, np.ones_like(masks)), seed,
                device, steps=200)
    torch.cuda.synchronize(device)
    settings = {"seed": seed, "geometry": geometry, "source_training_crops": len(masks),
                "negative_crops": int((count(masks)==0).sum()), "training_steps": 200,
                "train_wall_seconds": time.perf_counter()-started}
    torch.save({"model": {name:p.cpu() for name,p in model.state_dict().items()}, **settings}, path)
    E.write_json(path.with_suffix(".json"), settings)
    print(settings, flush=True)


def calibration_path(teacher, use_prototypes):
    return OUT/f"calibration_{teacher}{'_prototype' if use_prototypes else ''}.json"


def get_choice():
    for teacher in ("original", "crop_aware"):
        path = OUT/f"feasibility_decision_{teacher}.json"
        if path.is_file():
            choice = json.loads(path.read_text())
            if choice["gate_passed"]:
                return choice
    raise RuntimeError("Use the Kvasir-selected crop teacher only after its feasibility gate passes")


def make_prototypes(config, seed):
    path = CHECKPOINTS/f"prototypes_seed{seed}.npy"
    if not path.is_file():
        path.parent.mkdir(exist_ok=True)
        site = get_site(config, SOURCE_TRAIN, seed)
        source_masks = native_masks(site.masks)
        vectors = fit_prototypes(site.tokens, source_masks, seed)
        np.save(path, vectors)
        print(f"Created 8 foreground and 8 background prototypes on {len(source_masks)} Kvasir training images")
    return np.load(path)


def selected_maps(site, choice, seed, anchor, device, batch_size):
    geometry, teacher = choice["geometry"], choice["teacher"]
    costs = []
    path = teacher_path(site, seed, teacher, geometry)
    if not path.is_file():
        features = cache_features(site, (geometry,), device, batch_size)
        local_model = anchor if teacher == "original" else load_crop_teacher(seed, device)
        costs = predictions_for(site, seed, teacher, features, local_model, device)
    with np.load(path) as view:
        index = AGGREGATORS.index(choice["aggregation"])
        local = view["predictions"][index]
        votes, cover = view["votes"], view["coverage"]
    full = archive_views(site, seed, anchor, device)[0]
    return full, local, votes, cover, costs


def region_rows(site, seed, obj, index, actual, anchor):
    if not len(obj.area):
        return pd.DataFrame()
    positive = actual.any()
    phi = site.rows.iloc[index]
    captured = region_counts(obj, actual)
    return pd.DataFrame({
        "site": site.name, "seed": seed, "filename": phi.filename, "fold": phi.fold, "group": phi.group,
        "component": np.arange(1, len(obj.area)+1), "area": obj.area, "true": captured,
        "extension": obj.extension, "native_has_gt": bool(positive),
        "global_has_overlap": bool(((anchor >= .5) & actual).any()), **obj.scores,
    })


def curves(frame):
    area = frame.area.to_numpy()
    correct = frame.true.to_numpy()
    rows = []
    for p in POLICIES:
        if p not in frame:
            continue
        score = frame[p].to_numpy()
        for threshold in np.unique(np.quantile(score, np.linspace(0,1,101))):
            chosen = score >= threshold
            n = int(area[chosen].sum())
            t = int(correct[chosen].sum())
            rows.append((p, threshold, t/n, n/area.sum(), t/correct.sum() if correct.sum() else np.nan))
    return pd.DataFrame(rows, columns=("policy","threshold","addition_precision","coverage","retained_true_fraction"))


def write_stage_scores(folder, result):
    write_csv(result, folder/"per_image.csv")
    write_csv(summarize(result, True), folder/"summary.csv")
    write_csv(summarize(result, True, True), folder/"by_size.csv")


def verification(config, site, seed, choice, full, local, votes, cover, use_prototypes):
    folder = OUT / ("verification_prototype" if use_prototypes else "verification") / site.name / f"seed{seed}"
    folder.mkdir(parents=True, exist_ok=True)
    if (folder/"complete.json").exists():
        return
    calibration_file = calibration_path(choice["teacher"], use_prototypes)
    source = site.name == SOURCE_VAL
    protos = make_prototypes(config, 42) if use_prototypes else None
    truth = native_masks(site.masks)
    proposals = []
    regions = []
    for i, (g, l, v, y) in enumerate(zip(full, local, votes, truth)):
        margin = prototype_map(site.tokens[i], protos) if protos is not None else None
        obj = propose(g, l, v, cover, margin)
        regions.append(obj)
        proposals.append(region_rows(site, seed, obj, i, y, g))
    data = pd.concat(proposals, ignore_index=True)
    available = [p for p in POLICIES if p in data]
    if source:
        calib = {p: sufficient_threshold(data[p], data.area, data.true) for p in available}
        E.write_json(calibration_file, {"source": "Kvasir validation seed 42", "teacher": choice, "policies": calib})
        if use_prototypes:
            prototype_precision = calib["prototype"]["precision"]
            joint_precision = calib["joint"]["precision"]
            include = (prototype_precision is not None and joint_precision is not None and
                       prototype_precision - joint_precision >= .02)
            E.write_json(OUT/"use_prototypes.json", {
                "include": include, "source_precision_prototype": prototype_precision,
                "source_precision_joint": joint_precision,
                "rule": "At least +0.02 absolute Kvasir precision at ≥50% retained true added pixels",
            })
    else:
        calib = json.loads(calibration_file.read_text())["policies"]
    masks = {"unfiltered": np.stack([obj.labels > 0 for obj in regions])}
    masks.update({p: np.stack([obj.select(p, calib[p]["threshold"]) for obj in regions]) for p in available})
    scores = [evaluate(site, seed, "global448", full)]
    counts = []
    for name, added in masks.items():
        recovered = (full >= .5) | added
        scores.append(evaluate(site, seed, name, recovered.astype(np.float32)))
        counts.append(site.annotate(pd.DataFrame({"true_added": count(added & truth), "false_added": count(added & ~truth),
                                                  "missing_gt": count((full < .5) & truth),
                                                  "gt_fg": count(truth)}), name, seed, np.arange(len(truth))))
    write_csv(data, folder/"regions.csv")
    write_csv(curves(data), folder/"curves.csv")
    write_csv(pd.concat(counts, ignore_index=True), folder/"additions.csv")
    write_stage_scores(folder, pd.concat(scores, ignore_index=True))
    E.write_json(folder/"complete.json", {"teacher": choice["teacher"], "site": site.name, "seed": seed})
    print(f"Region verification {site.name}, seed {seed}, prototype={use_prototypes}: {len(data)} proposals", flush=True)


def candidate_arms(full, local, votes, cover, site, choice, seed, mode, prototype=False):
    calib = json.loads(calibration_path(choice["teacher"], prototype).read_text())["policies"]
    masks = []
    prototypes = np.load(CHECKPOINTS/"prototypes_seed42.npy") if prototype else None
    for i, (g, l, v) in enumerate(zip(full, local, votes)):
        margin = prototype_map(site.tokens[i], prototypes) if prototype else None
        obj = propose(g,l,v,cover,margin)
        selected = obj.select("joint", calib["joint"]["threshold"])
        if mode == "gentle":
            union, _ = refine(g,l,obj,obj.labels > 0,False,False)
            reliability = .5 + .5*obj.scores["joint"]
            all_weights = obj.scatter(reliability, fill=1.)
            extension_weights = obj.scatter(np.where(obj.extension,reliability,1.), fill=1.)
            masks.append({MILD:(union,all_weights), EXTENSION:(union,extension_weights)})
            continue
        pair = {
            CONTROL: refine(g,l,obj,obj.labels > 0,False,False),
            "crop_verified_soft_weighted_tv": refine(g,l,obj,selected,True,True),
            UNVERIFIED_SOFT: refine(g,l,obj,obj.labels > 0,True,True),
        }
        if mode == "ablation":
            soft, _ = pair["crop_verified_soft_weighted_tv"]
            pair.update({
                "crop_probability_average": ((g+l)/2,np.ones_like(g)),
                "crop_verified_hard": refine(g,l,obj,selected,False,False),
                "crop_verified_soft": (soft,np.ones_like(g)),
                "crop_verified_soft_weighted": pair["crop_verified_soft_weighted_tv"],
                "crop_verified_soft_tv": (soft,np.ones_like(g)),
                "crop_verified_hard_weighted_tv": refine(g,l,obj,selected,False,True),
            })
        if prototype:
            keep = obj.select("prototype", calib["prototype"]["threshold"])
            pair["crop_prototype_soft_weighted_tv"] = refine(g,l,obj,keep,True,True)
        masks.append(pair)
    arms = []
    for variant in masks[0]:
        labels, weights = (np.stack([values[variant][i] for values in masks]) for i in (0,1))
        arms.append(Arm(variant, labels, weights, alpha=.3 if variant.endswith("_tv") else .5,
                        normalize="weighted" in variant or variant in (MILD,EXTENSION)))
    return arms


def evaluate_holdout(site, seed, variant, indices, probabilities, native):
    from scripts.recall_metrics import from_counts
    from scripts.run_recall_study import score_probs
    masks = [site.masks[i] for i in indices]
    sizes = site.sizes[indices]
    frame = from_counts(score_probs(probabilities, masks, sizes).assign(pixels=sizes.prod(axis=1)))
    hist = [probability_histogram(p,y) for p,y in zip(probabilities,native)]
    average = [histogram_pr(h)[2] for h in hist]
    return site.annotate(frame.assign(ap_native=average), variant, seed, indices), np.sum(hist, axis=0)


def reuse_ablation(site, seed, choice, folder):
    archive = OUT / "ablation" / site.name / f"seed{seed}"
    complete = archive/"complete.json"
    if not complete.is_file():
        return False
    metadata = json.loads(complete.read_text())
    if metadata["teacher"] != choice:
        raise ValueError("Pilot teacher differs from the replication teacher")
    selected = pd.read_csv(archive/"per_image.csv", dtype={"filename":str, "group":str})
    selected = selected[selected.variant.isin(REPEAT_ARMS)]
    if set(selected.variant) != set(REPEAT_ARMS):
        return False
    write_stage_scores(folder, selected)
    for name in ("teacher_per_image", "cost"):
        data = pd.read_csv(archive/f"{name}.csv", dtype={"filename":str, "group":str})
        write_csv(data[data.variant.isin(REPEAT_ARMS)].assign(reused_from="ablation"), folder/f"{name}.csv")
    with np.load(archive/"pr_histograms.npz") as hist:
        np.savez_compressed(folder/"pr_histograms.npz", **{name:hist[name] for name in REPEAT_ARMS})
    E.write_json(folder/"complete.json", {**metadata, "new_fits":0, "reused_from":str(archive.relative_to(OUT))})
    return True


def fit_students(site, seed, anchor, full, local, votes, cover, choice, device, mode, use_prototypes):
    folder = OUT / mode / site.name / f"seed{seed}"
    folder.mkdir(parents=True, exist_ok=True)
    if (folder/"complete.json").exists():
        return
    if mode == "repeat" and not use_prototypes and reuse_ablation(site, seed, choice, folder):
        print(f"Reused matching {site.name} seed {seed} ablation arms", flush=True)
        return
    started = time.perf_counter()
    arms = candidate_arms(full,local,votes,cover,site,choice,seed,mode,use_prototypes)
    pseudo_seconds = time.perf_counter()-started
    source = cached_source()
    baseline = source_dice(predict(anchor, source[0], LO_GRID, device), source[1], source[2])
    folds = site.rows.fold.to_numpy()
    costs, results, teacher_results = [], [], []
    hist = {}
    for fold in E.FOLD_IDS:
        train = np.flatnonzero(folds != fold)
        holdout = np.flatnonzero(folds == fold)
        fit_tokens = site.tokens[train].astype(np.float32)
        test_tokens = site.tokens[holdout].astype(np.float32)
        gt = native_masks([site.masks[i] for i in holdout])
        for arm in arms:
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
            start = time.perf_counter()
            decoder = fit(anchor, fit_tokens, replace(arm, labels=arm.labels[train], weights=arm.weights[train]), seed, device)
            torch.cuda.synchronize(device)
            train_seconds = time.perf_counter()-start
            peak = torch.cuda.max_memory_allocated(device)
            start = time.perf_counter()
            probs = predict(decoder, test_tokens, LO_GRID, device)
            torch.cuda.synchronize(device)
            eval_seconds = time.perf_counter()-start
            src = source_dice(predict(decoder, source[0], LO_GRID, device), source[1], source[2])
            result, histogram = evaluate_holdout(site, seed, arm.name, holdout, probs, gt)
            hist[arm.name] = hist.get(arm.name,0)+histogram
            results.append(result.assign(kvasir_dice=src, kvasir_source_dice=baseline))
            tt, _ = evaluate_holdout(site,seed,arm.name,holdout,arm.labels[holdout],gt)
            teacher_results.append(tt)
            costs.append({
                "site":site.name,"seed":seed,"fold":fold,"variant":arm.name,"train_seconds":train_seconds,
                "decoder_eval_seconds":eval_seconds,"test_images":len(holdout),"fit_images":len(train),
                "peak_cuda_mib":peak/2**20,"kvasir_dice":src,"kvasir_source_dice":baseline,
                "trainable_parameters":sum(p.numel() for p in decoder.parameters() if p.requires_grad),
            })
            if arm.name in (CONTROL, PRIMARY):
                path = folder/f"{arm.name}_fold{fold}.pt"
                torch.save({"model": {name: p.cpu() for name,p in decoder.state_dict().items()},
                            "source": "DINOv2 ViT-S/14 448", "fold": int(fold), "seed": seed,
                            "teacher":choice, "student_updates": A.FT_STEPS}, path)
        print(f"{site.name} seed {seed} held-out fold {fold}: {len(arms)} arms", flush=True)
    students = pd.concat(results, ignore_index=True)
    if len(students) != len(site.rows)*len(arms) or students.duplicated(["filename","variant"]).any():
        raise ValueError("Missing or duplicate grouped hold-out evaluations")
    write_stage_scores(folder, students)
    write_csv(pd.concat(teacher_results, ignore_index=True),folder/"teacher_per_image.csv")
    write_csv(pd.DataFrame(costs),folder/"cost.csv")
    np.savez_compressed(folder/"pr_histograms.npz",**hist)
    E.write_json(folder/"complete.json", {"site":site.name,"seed":seed,"masks_and_weights_seconds":pseudo_seconds,
                                          "teacher":choice,"new_fits":len(costs)})
    print(f"Completed {folder.relative_to(OUT)} in {time.perf_counter()-started:.1f}s", flush=True)


def run_student_stage(stage, config, site, seed, device, batch_size):
    choice = get_choice()
    anchor, _ = base_models(seed, device)
    g,l,v,c,costs = selected_maps(site,choice,seed,anchor,device,batch_size)
    if costs:
        folder = OUT/"teacher_costs"
        folder.mkdir(exist_ok=True)
        write_csv(pd.DataFrame(costs),folder/f"{site.name}_seed{seed}.csv")
    if stage in ("verify","verify-prototype"):
        verification(config,site,seed,choice,g,l,v,c,stage=="verify-prototype")
    else:
        include_proto = (OUT/"use_prototypes.json").exists() and json.loads((OUT/"use_prototypes.json").read_text())["include"]
        mode = "ablation" if stage == "adapt" else stage
        fit_students(site,seed,anchor,g,l,v,c,choice,device,mode,include_proto)
