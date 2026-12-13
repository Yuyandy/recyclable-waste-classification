# second test set: Kaggle "Garbage Classification" (12 classes) mapped to our 6 classes
# the Kaggle set contains copies of TrashNet photos, we remove every photo that matches one
import argparse
from collections import Counter

import numpy as np
from PIL import Image

from common import CLASSES, DATA_DIR, RESULTS_DIR, ROOT, list_images, save_json

KAGGLE_DIR = ROOT / "data" / "kaggle_raw" / "garbage_classification"
KAGGLE_SPLIT = ROOT / "data" / "kaggle_xd.json"
# battery, biological, clothes, shoes are not used
CLASS_MAP = {
    "brown-glass": "glass", "cardboard": "cardboard", "green-glass": "glass", "metal": "metal",
    "paper": "paper", "plastic": "plastic", "trash": "trash", "white-glass": "glass",
}
MATCH_CORR = 0.95
THUMB = (64, 48)


def thumbs(paths):
    # small grayscale thumbnails, zero mean and unit length so dot product = correlation
    rows = []
    for p in paths:
        with Image.open(p) as im:
            rows.append(np.asarray(im.convert("L").resize(THUMB, Image.BILINEAR), dtype=np.float32).ravel())
    x = np.stack(rows)
    x -= x.mean(axis=1, keepdims=True)
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-6)


def kaggle_items():
    items = []
    for folder_name, cls in CLASS_MAP.items():
        label = CLASSES.index(cls)
        for p in sorted((KAGGLE_DIR / folder_name).glob("*.jpg")):
            items.append((f"{folder_name}/{p.name}", label))
    return items


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--inspect", action="store_true", help="only print the correlation numbers")
    args = parser.parse_args()

    items = kaggle_items()
    k_thumbs = thumbs([KAGGLE_DIR / p for p, _ in items])
    t_thumbs = thumbs([DATA_DIR / p for p, _ in list_images()])
    best = np.max(k_thumbs @ t_thumbs.T, axis=1)  # best match with any TrashNet photo

    is_512 = []
    for p, _ in items:
        with Image.open(KAGGLE_DIR / p) as im:
            is_512.append(im.size == (512, 384))
    is_512 = np.array(is_512)
    for lo, hi in [(0.0, 0.8), (0.8, 0.9), (0.9, 0.95), (0.95, 0.99), (0.99, 1.01)]:
        m = (best >= lo) & (best < hi)
        print(f"corr {lo:.2f}-{hi:.2f}: {m.sum()} images, {(m & is_512).sum()} of them 512x384")
    if args.inspect:
        return

    keep = best < MATCH_CORR
    kept = [items[i] for i in np.flatnonzero(keep)]
    kept_count = Counter(CLASSES[y] for _, y in kept)
    removed_count = Counter(CLASSES[items[i][1]] for i in np.flatnonzero(~keep))
    save_json({"items": [list(t) for t in kept]}, KAGGLE_SPLIT)
    save_json({"n_mapped": len(items), "n_removed_trashnet_overlap": int((~keep).sum()),
               "n_kept": len(kept), "kept_per_class": dict(kept_count), "removed_per_class": dict(removed_count),
               "removed_512x384": int((~keep & is_512).sum()), "kept_512x384": int((keep & is_512).sum()),
               "rule": f"max thumbnail correlation with any TrashNet photo >= {MATCH_CORR}"},
              RESULTS_DIR / "kaggle_audit.json")
    print("kept", len(kept), "of", len(items), dict(kept_count))


if __name__ == "__main__":
    main()
