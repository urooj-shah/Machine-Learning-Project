"""Connected foreground proposals, source prototypes, and source-only calibration."""

from dataclasses import dataclass

import numpy as np
from scipy import ndimage
from sklearn.cluster import MiniBatchKMeans

from scripts.global_local_views import SIZE
from scripts.run_dice_extensions import A, LO_GRID


POLICIES = ("confidence", "stability", "joint", "prototype")


@dataclass
class Regions:
    labels: np.ndarray
    area: np.ndarray
    extension: np.ndarray
    scores: dict

    def select(self, policy, threshold):
        accepted = np.r_[False, self.scores[policy] >= threshold]
        return accepted[self.labels]

    def scatter(self, values, fill=0.):
        return np.r_[fill, np.asarray(values, np.float32)].astype(np.float32)[self.labels]


def propose(global_map, local_map, votes, cover, prototype=None):
    global_fg = global_map >= .5
    labels, n = ndimage.label((local_map >= .5) & ~global_fg, structure=np.ones((3,3), bool))
    ids = labels.ravel()
    area = np.bincount(ids, minlength=n+1)[1:]
    boundary = ndimage.binary_dilation(global_fg, structure=np.ones((3,3), bool))
    extension = np.bincount(ids, weights=boundary.ravel(), minlength=n+1)[1:] > 0

    def average(values):
        return np.bincount(ids, weights=values.ravel(), minlength=n+1)[1:]/area

    confidence = average(local_map)
    # A singly covered location contributes neutral stability. Overlap adds evidence.
    agreement = average(np.where(cover >= 2, votes/cover, .5))
    scores = {"confidence": confidence, "stability": agreement, "joint": (confidence+agreement)/2}
    if prototype is not None:
        plausibility = average(.5 + .5*np.tanh(3*prototype))
        scores["prototype"] = .4*confidence + .4*agreement + .2*plausibility
    return Regions(labels, area, extension, scores)


def fit_prototypes(tokens, masks, seed):
    area = masks.reshape(len(masks), LO_GRID, 8, LO_GRID, 8).mean(axis=(2,4))
    area = area.reshape(-1)
    flat = tokens.reshape(len(area), -1)
    rng = np.random.default_rng(seed)
    prototypes = []
    for defining in (area >= .60, area <= .05):
        indices = np.flatnonzero(defining)
        indices = rng.choice(indices, min(len(indices), 18000), replace=False)
        features = normalize(flat[indices].astype(np.float32))
        model = MiniBatchKMeans(n_clusters=8, random_state=seed, n_init=3, batch_size=1024)
        prototypes.append(normalize(model.fit(features).cluster_centers_))
    return np.stack(prototypes)


def normalize(value):
    return value / np.maximum(np.linalg.norm(value, axis=-1, keepdims=True), 1e-6)


def prototype_map(tokens, prototypes):
    features = normalize(tokens.astype(np.float32))
    fg, bg = (np.max(features @ matrix.T, axis=1) for matrix in prototypes)
    return A.upsample_probs((fg-bg).reshape(LO_GRID, LO_GRID), SIZE, SIZE)


def region_counts(regions, truth):
    return np.bincount(regions.labels.ravel(), weights=truth.ravel(), minlength=len(regions.area)+1)[1:].astype(int)


def sufficient_threshold(score, area, true, retention=.5):
    scores, area, true = (np.asarray(val) for val in (score, area, true))
    if not len(scores) or true.sum() == 0:
        return {"threshold": 0., "precision": None, "retained_true_fraction": None}
    order = np.argsort(-scores, kind="stable")
    sorted_score = scores[order]
    overlap = np.cumsum(true[order])
    included = np.cumsum(area[order])
    last = np.r_[sorted_score[1:] != sorted_score[:-1], True]
    eligible = np.flatnonzero(last & (overlap >= retention*overlap[-1]))
    index = max(eligible, key=lambda i: (overlap[i]/included[i], overlap[i], sorted_score[i]))
    return {"threshold": float(sorted_score[index]), "precision": float(overlap[index]/included[index]),
            "retained_true_fraction": float(overlap[index]/overlap[-1])}


def refine(global_map, local, regions, selected, soft, reliability_weighted):
    """Keep the global mask and apply region-conditioned fusion only to additions."""
    labels = (global_map >= .5).astype(np.float32)
    reliability = regions.scatter(regions.scores["joint"])
    if soft:
        gate = .5 + .5*reliability[selected]
        labels[selected] = (1-gate)*global_map[selected] + gate*local[selected]
    else:
        labels[selected] = 1.
    weights = np.ones_like(global_map, dtype=np.float32)
    if reliability_weighted:
        weights[selected] = .1 + .9*reliability[selected]
    return labels, weights
