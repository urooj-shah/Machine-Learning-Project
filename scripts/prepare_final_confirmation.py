"""Validate CVC release membership, audit overlap, then lock grouped folds."""

import argparse
import hashlib
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from PIL import Image
from scipy.fft import dctn
from sklearn.model_selection import GroupKFold

from scripts.audit_final_validity import OUT, ROOT, E
from scripts.cache_extension_features import read_config
from scripts.run_confidence_agreement import write_csv


DATA = ROOT / "data/final_confirmation"
SITES = ("CVC-ClinicDB", "CVC-ColonDB")


def unlocked_archives():
    for site, zip_name, expected, image_dir, mask_dir in (
        ("CVC-ClinicDB", "cvcclinicdb.zip", 612, "PNG/Original", "PNG/Ground Truth"),
        ("CVC-ColonDB", "cvccolondb.zip", 380, "CVC-ColonDB/images", "CVC-ColonDB/masks"),
    ):
        archive = DATA / zip_name
        if not archive.exists() and site == "CVC-ColonDB":
            continue
        with ZipFile(archive) as z:
            groups = {}
            if site == "CVC-ClinicDB":
                mapping = pd.read_csv(BytesIO(z.read("metadata.csv")))
                if mapping.frame_id.nunique() != expected or set(mapping.frame_id) != set(range(1, expected+1)):
                    raise ValueError("Incomplete sequence metadata")
                groups = mapping.set_index("frame_id").sequence_id.astype(str).to_dict()
            items = []
            for frame_id in range(1, expected + 1):
                for directory, kind in ((image_dir, "images"), (mask_dir, "masks")):
                    member = f"{directory}/{frame_id}.png"
                    path = DATA / site / kind / f"{frame_id}.png"
                    path.parent.mkdir(exist_ok=True, parents=True)
                    content = z.read(member)
                    if path.exists() and path.read_bytes() != content:
                        raise ValueError(f"Archive and extracted image disagree for {path}")
                    if not path.exists():
                        path.write_bytes(content)
                with Image.open(DATA/site/"images"/f"{frame_id}.png") as image:
                    dimensions = image.size
                with Image.open(DATA/site/"masks"/f"{frame_id}.png") as mask:
                    if mask.size != dimensions:
                        raise ValueError(f"Mask dimensions differ for {site} {frame_id}")
                items.append((str(frame_id), groups.get(frame_id, ""), *dimensions))
        yield site, archive, items


def fingerprint(path):
    with Image.open(path) as source:
        image = source.convert("RGB")
    digest = hashlib.sha256(str(image.size).encode() + image.tobytes()).hexdigest()
    small = np.asarray(image.resize((32, 32), Image.Resampling.LANCZOS), dtype=np.uint8)
    gray = np.asarray(image.convert("L").resize((32, 32), Image.Resampling.LANCZOS))
    frequencies = dctn(gray, norm="ortho")[:8, :8].ravel()[1:]
    key = 0
    for value in frequencies > np.median(frequencies):
        key = 2 * key + int(value)
    return digest, key, small


def prior_inputs():
    config = read_config()
    dataset_names = ("kvasir", *(f"polypgen_{site}" for site in E.SITES), "etis")
    for dataset in dataset_names:
        names, = E.feature_data(448, dataset, "filenames")
        for path in E.dataset_files(config, dataset, names, "images"):
            yield dataset, path.stem, *fingerprint(path)


def groups_for(entities, previous, site):
    labels = list(range(len(entities)))
    overlap = []
    excluded = set()
    for i, (name, sequence, _, _, digest, key, rgb) in enumerate(entities):
        for dataset, other, old_digest, old_key, old_rgb in previous:
            distance = (key ^ old_key).bit_count()
            if digest != old_digest and distance > 4:
                continue
            error = float(np.abs(rgb.astype(np.int16) - old_rgb).mean() / 255)
            drop = digest == old_digest or error <= .02
            overlap.append((site, name, dataset, other, digest == old_digest, distance, error, drop))
            if drop:
                excluded.add(i)
        for j, (_, seq, _, _, old_digest, old_key, _) in enumerate(entities[:i]):
            if ((sequence and sequence == seq) or digest == old_digest or (key ^ old_key).bit_count() <= 4):
                labels = [labels[i] if label == labels[j] else label for label in labels]
    return labels, excluded, overlap


def prepare():
    folder = OUT / "confirmation"
    folder.mkdir(exist_ok=True, parents=True)
    if not (OUT / "PREREG_CONFIRM.md").is_file():
        raise FileNotFoundError("A locked confirmation protocol is required")
    if (folder / "provenance.json").exists():
        return
    previous = list(prior_inputs())
    combined, audits, provenance = [], [], {}
    for site, archive, cases in unlocked_archives():
        entities = [(*case, *fingerprint(DATA/site/"images"/f"{case[0]}.png")) for case in cases]
        groups, excluded, overlaps = groups_for(entities, previous, site)
        audits.extend(overlaps)
        frame = pd.DataFrame(
            [(site, name, seq, width, height, digest, groups[i]) for i,
             (name, seq, width, height, digest, _, _) in enumerate(entities) if i not in excluded],
            columns=["site", "filename", "sequence", "width", "height", "image_sha256", "group"],
        )
        for fold, (_, test) in enumerate(GroupKFold(n_splits=3).split(frame, groups=frame.group)):
            frame.loc[test, "fold"] = fold
        frame["fold"] = frame.fold.astype(int)
        combined.append(frame)
        provenance[site] = {
            "archive": str(archive.relative_to(ROOT)),
            "archive_sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
            "raw_images": len(cases),
            "excluded_overlap": len(excluded),
            "supplied_sequences": len(set(frame.sequence) - {""}),
            "groups": frame.group.nunique(), "fold_sizes": frame.groupby("fold").size().tolist(),
        }
        previous.extend((site, name, digest, key, rgb) for name, _, _, _, digest, key, rgb in entities)
        print(f"{site}: {provenance[site]}", flush=True)
    write_csv(pd.concat(combined, ignore_index=True), folder / "folds.csv")
    write_csv(pd.DataFrame(audits, columns=["site", "filename", "reference_dataset",
                                           "reference_filename", "exact", "phash_distance",
                                           "mean_absolute_rgb_error", "excluded"]),
              folder / "overlap_audit.csv")
    E.write_json(folder / "provenance.json", provenance)


if __name__ == "__main__":
    prepare()
