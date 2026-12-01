"""Render the five final project figures from the locked evaluation."""

import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
import torch

from scripts.audit_final_validity import A, E, LO_GRID, OUT, ROOT
from scripts.cache_extension_features import read_config
from scripts.make_final_tables import NAMES, read, load_scores
from scripts.run_confidence_agreement import write_csv
from scripts.run_dice_extensions import OUT as EXT
from scripts.run_dice_extensions import HI_GRID, aligned_view, base_models, predict, resize, target_cache
from scripts.run_final_confirmation import load_high


KEY_ARMS = ("source_448", "uniform", "agree_448_448", "confidence", "resolution_average",
            "stable_repair", "lora_agreement")
LABELS = dict(zip(KEY_ARMS, ("Source-only", "Uniform", "Agreement", "Confidence",
                            "448 + 672", "Repaired masks", "LoRA + agreement")))
COLORS = dict(zip(KEY_ARMS, ("#64748b", "#67a99e", "#1d4ed8", "#8b5cf6",
                            "#e07819", "#be397e", "#16805b")))


def save(fig, filename):
    folder = OUT / "figures"
    folder.mkdir(exist_ok=True)
    fig.savefig(folder / filename, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def center_dice():
    data = read(OUT / "center_dice.csv")
    order = [*E.SITES, "ETIS", "CVC-ClinicDB", "CVC-ColonDB"]
    sites = [site for site in order if site in set(data.site)]
    fig, ax = plt.subplots(figsize=(11.6, 5.3), layout="constrained")
    y = np.arange(len(sites))
    for index, arm in enumerate(KEY_ARMS):
        method = data[data.variant == arm].set_index("site").reindex(sites)
        x = method.dice.to_numpy() * 100
        lower = np.maximum(0., x - method.ci_low.to_numpy() * 100)
        upper = np.maximum(0., method.ci_high.to_numpy() * 100 - x)
        ax.errorbar(x, y + (index-3)*.095, xerr=np.vstack((lower, upper)),
                    marker="o", linestyle="none", markersize=4, capsize=2,
                    color=COLORS[arm], label=LABELS[arm], alpha=.94)
    descriptions = [f"{site} (n={int(data[(data.site == site) & data.variant.eq('source_448')].n_images.iloc[0])})"
                    for site in sites]
    ax.set(yticks=y, yticklabels=descriptions, xlabel="Positive-image Dice (%)",
           title="Held-out Dice by center")
    ax.grid(axis="x", alpha=.23)
    ax.invert_yaxis()
    ax.legend(ncol=4, loc="lower center", bbox_to_anchor=(.5, -.27), frameon=False)
    save(fig, "f1_center_dice.png")


def pareto():
    scores = read(OUT / "high_dice.csv")
    cost = read(OUT / "cost_profiles.csv")
    observations = scores.merge(cost, on="variant", validate="many_to_one", suffixes=("", "_cost"))
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.8), layout="constrained")
    for ax, dataset in zip(axes, ("PolypGen", "ETIS")):
        current = observations[(observations.dataset == dataset) & observations.variant.isin(KEY_ARMS)]
        x, y = current.deploy_ms_median.to_numpy(), current.positive_dice.to_numpy() * 100
        groups = current.graph.to_numpy()
        for graph in dict.fromkeys(groups):
            subset = current[current.graph == graph]
            selected = subset.iloc[subset.positive_dice.to_numpy().argmax()]
            ax.scatter(subset.deploy_ms_median, subset.positive_dice*100, s=27,
                       color="#64748b", alpha=.33, zorder=3)
            ax.scatter(selected.deploy_ms_median, selected.positive_dice*100, s=56,
                       color=COLORS[selected.variant], zorder=4)
            extra = -12 if graph == "448" else 7
            ax.annotate(LABELS[selected.variant], (selected.deploy_ms_median, selected.positive_dice*100),
                        xytext=(6, extra), textcoords="offset points", fontsize=8)
        efficient = [j for j in np.argsort(x) if not
                     np.any((x <= x[j]) & (y >= y[j]) & ((x < x[j]) | (y > y[j])))]
        ax.plot(x[efficient], y[efficient], "--", color="#0f766e", lw=1.1,
                label="Pareto frontier")
        if dataset == "ETIS":
            ext = observations[(observations.dataset == dataset) &
                               observations.variant.eq("tell2adapt_rgb_port")]
            ax.scatter(ext.deploy_ms_median, ext.positive_dice*100, marker="s", s=56,
                       facecolors="white", edgecolors="#9f1239", label="External-teacher student")
        ax.set(xlabel="Median deployment latency (ms/image, batch 1)", ylabel="Positive-image Dice (%)",
               title=dataset)
        ax.margins(x=.19, y=.15)
        ax.legend(loc="lower right", frameon=False, fontsize=8)
        ax.grid(alpha=.22)
    save(fig, "f2_dice_cost_pareto.png")


def small_masks():
    data = read(OUT / "size_stratified.csv")
    data = data[(data.bin == "<1%") & data.dataset.isin(["PolypGen", "ETIS"])]
    arms = [arm for arm in KEY_ARMS if arm in set(data.variant)]
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.8), layout="constrained")
    for index, dataset in enumerate(("PolypGen", "ETIS")):
        cases = data[data.dataset == dataset].set_index("variant").reindex(arms)
        labels = [LABELS[arm] for arm in arms]
        y = np.arange(len(arms))
        color = [COLORS[arm] for arm in arms]
        ax = axes[index, 0]
        score = cases.dice.to_numpy()*100
        ax.barh(y, score, color=color, alpha=.86)
        ax.errorbar(score, y, xerr=np.vstack((np.maximum(0, score-cases.ci_low.to_numpy()*100),
                                             np.maximum(0, cases.ci_high.to_numpy()*100-score))),
                    color="#0f172a", linestyle="none", capsize=2)
        ax.set(yticks=y, yticklabels=labels, xlabel="Small-mask Dice (%)",
               title=f"{dataset} · {int(cases.n_images.iloc[0])} images")
        ax.invert_yaxis()
        ax.grid(axis="x", alpha=.22)
        ax = axes[index, 1]
        ax.barh(y, cases.zero_any_seed_images, color=color, alpha=.37, label="Any seed")
        ax.barh(y, cases.zero_all_seeds_images, color=color, alpha=.88, label="All seeds")
        ax.set(yticks=y, yticklabels=[], xlabel="Unique images with zero overlap",
               title=f"{dataset} · zero-overlap counts")
        ax.invert_yaxis()
        ax.grid(axis="x", alpha=.22)
        if index == 0:
            ax.legend(frameon=False)
    save(fig, "f3_small_masks.png")


def precision():
    data = read(OUT / "precision_coverage.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.2), sharey=True, layout="constrained")
    colors = {"uniform": "#64748b", "agreement": "#1d4ed8", "confidence": "#8b5cf6", "combined": "#16805b"}
    for dataset, ax in zip(("PolypGen", "ETIS"), axes):
        for method, rows in data[data.dataset == dataset].groupby("variant"):
            x = rows.foreground_coverage.to_numpy() * 100
            ax.plot(x, rows.foreground_precision*100, label=method.title(), marker="o", ms=4,
                    color=colors[method])
            ax.fill_between(x, rows.ci_low.to_numpy()*100, rows.ci_high.to_numpy()*100,
                            color=colors[method], alpha=.13)
        ax.set(title=dataset, xlabel="Coverage within proposed foreground (%)")
        ax.grid(alpha=.24)
    axes[0].set_ylabel("Foreground precision (%)")
    axes[1].legend(frameon=False, loc="lower left")
    save(fig, "f4_precision_coverage.png")


def overlay(ax, image, mask=None):
    ax.imshow(image)
    if mask is not None and mask.any():
        ax.contour(mask, [.5], colors=["#3dffcc"], linewidths=[1.1])
    ax.set_xticks([])
    ax.set_yticks([])
    for border in ax.spines.values():
        border.set_visible(False)


def qualitative():
    device = torch.device("cpu")
    config = read_config()
    anchor, _ = base_models(42, device)
    high = load_high(42, device)
    saved = load_scores()
    base = saved[(saved.dataset == "PolypGen") & saved.seed.eq(42) &
                 saved.variant.eq("source_448") & saved.is_pos & saved.gt_area_fraction.lt(.01)]
    panels, records = [], []
    for site in ("C4", "C5"):
        dataset, names, tokens, sizes, _ = target_cache(site, 42)
        candidates = base[base.site == site].sort_values(["dice", "filename"]).iloc[:4]
        index = pd.Index(names).get_indexer(candidates.filename)
        prob = predict(anchor, tokens[index], LO_GRID, device)
        high_prob = resize(predict(high, aligned_view(dataset, "672", names, sizes)[index], HI_GRID, device))
        avg = (prob + high_prob)/2
        images = E.dataset_files(config, dataset, candidates.filename, "images")
        masks = E.dataset_files(config, dataset, candidates.filename, "masks")
        for i, row in enumerate(candidates.itertuples()):
            with Image.open(images[i]) as image:
                rgb = image.convert("RGB")
            with Image.open(masks[i]) as mask:
                gt = np.asarray(mask.convert("L")) >= 128
            path = EXT/"teacher_masks/biomedparse_rgb"/site/f"{row.filename}.png"
            with Image.open(path) as teacher:
                external = np.asarray(teacher.convert("L").resize(rgb.size, Image.Resampling.NEAREST)) >= 128
            panels.append((site, row.filename, rgb, A.upsample_probs(prob[i], *rgb.size) >= .5,
                           A.upsample_probs(avg[i], *rgb.size) >= .5, external, gt))
            records.append((site, row.filename, row.dice, row.gt_area_fraction, 42))
    fig, axes = plt.subplots(8, 5, figsize=(12, 14), layout="constrained")
    for j, name in enumerate(("Image", "448 source-only", "448 + 672", "External teacher", "Ground truth")):
        axes[0, j].set_title(name, fontsize=10)
    for i, (site, name, image, source, average, external, truth) in enumerate(panels):
        for j, mask in enumerate((None, source, average, external, truth)):
            overlay(axes[i, j], image, mask)
        axes[i, 0].set_ylabel(site, rotation=0, fontsize=8)
    save(fig, "f5_qualitative_grid.png")
    write_csv(pd.DataFrame(records, columns=["site", "filename", "source_dice", "ground_truth_area", "seed"]),
              OUT/"qualitative_cases.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qualitative-only", action="store_true")
    args = parser.parse_args()
    if args.qualitative_only:
        qualitative()
        return
    center_dice()
    small_masks()
    precision()
    if (OUT/"cost_profiles.csv").is_file():
        pareto()


if __name__ == "__main__":
    main()
