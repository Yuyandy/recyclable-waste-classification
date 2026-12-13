# check TrashNet for duplicate photos and make the train/val/test split
import hashlib

import numpy as np
from PIL import Image

from common import CLASSES, DATA_DIR, RESULTS_DIR, SPLIT_FILE, SPLIT_NAMES, list_images, save_json, \
    stratified_group_split

HASH_SIZE = 16
DUP_BITS = 12
MIN_CORR = 0.96


def dhash(path):
    with Image.open(path) as im:
        g = np.asarray(im.convert("L").resize((HASH_SIZE + 1, HASH_SIZE)), dtype=np.int16)
    return (g[:, 1:] > g[:, :-1]).ravel()


def thumb(path):
    with Image.open(path) as im:
        return np.asarray(im.convert("L").resize((64, 48)), dtype=np.float64).ravel()


def md5(path):
    return hashlib.md5(path.read_bytes()).hexdigest()


def group_ids(n, pairs):
    # union find
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for a, b in pairs:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra
    return [find(i) for i in range(n)]


def find_duplicates(paths):
    # candidates: dhash differs in <= DUP_BITS bits, then check the pixel correlation
    h = np.stack([dhash(p) for p in paths]).astype(np.int32)
    dist = h.sum(1)[:, None] + h.sum(1)[None, :] - 2 * h @ h.T
    np.fill_diagonal(dist, 10000)
    pairs = []
    for a, b in zip(*np.nonzero(np.triu(dist <= DUP_BITS))):
        corr = float(np.corrcoef(thumb(paths[a]), thumb(paths[b]))[0, 1])
        if corr >= MIN_CORR:
            pairs.append((int(a), int(b), int(dist[a, b]), corr))
    return pairs


def main():
    all_items = list_images()
    all_paths = [DATA_DIR / p for p, _ in all_items]
    all_labels = [y for _, y in all_items]

    # same file in two different classes -> drop all copies
    by_md5 = {}
    for i, p in enumerate(all_paths):
        by_md5.setdefault(md5(p), []).append(i)
    conflicts = []
    for idx in by_md5.values():
        if len(idx) > 1 and len(set(all_labels[i] for i in idx)) > 1:
            conflicts.append(idx)
    dropped = set(i for idx in conflicts for i in idx)
    keep = [i for i in range(len(all_items)) if i not in dropped]
    items = [all_items[i] for i in keep]
    paths = [all_paths[i] for i in keep]
    labels = [all_labels[i] for i in keep]
    print("label conflicts:", len(conflicts), "dropped files:", len(dropped))

    pairs = find_duplicates(paths)
    groups = group_ids(len(items), [(a, b) for a, b, _, _ in pairs])
    print("near duplicate pairs:", len(pairs))

    splits = stratified_group_split(labels, groups)
    out = {}
    for name, idx in zip(SPLIT_NAMES, splits):
        out[name] = [list(items[i]) for i in idx]
    save_json(out, SPLIT_FILE)

    counts = {}
    for name, idx in zip(SPLIT_NAMES, splits):
        counts[name] = {cls: sum(1 for i in idx if labels[i] == c) for c, cls in enumerate(CLASSES)}
    audit = {
        "n_images_raw": len(all_items),
        "n_images_used": len(items),
        "rule": f"dHash {HASH_SIZE}x{HASH_SIZE} <= {DUP_BITS} bits and pixel corr >= {MIN_CORR}",
        "label_conflicts": [[all_items[i][0] for i in idx] for idx in conflicts],
        "near_duplicate_pairs": [{"a": items[a][0], "b": items[b][0], "bits": bits, "corr": round(c, 3)}
                                 for a, b, bits, c in pairs],
        "split_counts": counts,
    }
    save_json(audit, RESULTS_DIR / "data_audit.json")
    for name in SPLIT_NAMES:
        print(name, sum(counts[name].values()), counts[name])


if __name__ == "__main__":
    main()
