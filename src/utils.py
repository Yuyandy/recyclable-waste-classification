import json
from pathlib import Path

import numpy as np

from config import SPLIT_FRACTIONS, SPLIT_SEED

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "trashnet_raw" / "dataset-resized"
SPLIT_FILE = ROOT / "data" / "splits.json"
CACHE_DIR = ROOT / "data" / "cache"
RESULTS_DIR = ROOT / "results"
FIG_DIR = ROOT / "figures"

CLASSES = ("cardboard", "glass", "metal", "paper", "plastic", "trash")
SPLIT_NAMES = ("train", "val", "test")


def list_images(data_dir=DATA_DIR):
    items = []
    for label, cls in enumerate(CLASSES):
        folder = data_dir / cls
        if not folder.is_dir():
            raise FileNotFoundError(f"missing folder {folder}")
        for p in sorted(folder.glob("*.jpg")):
            items.append((f"{cls}/{p.name}", label))
    return items


def stratified_group_split(labels, groups, fractions=SPLIT_FRACTIONS, seed=SPLIT_SEED):
    # 70/15/15 per class, near duplicates stay in the same split
    labels = np.asarray(labels)
    groups = np.asarray(groups)
    rng = np.random.default_rng(seed)
    bounds = np.cumsum(fractions)[:-1]
    group_split = {}
    splits = [[] for _ in fractions]

    for cls in np.unique(labels):
        idx = np.flatnonzero(labels == cls)
        cls_groups = rng.permutation(np.unique(groups[idx]))
        cuts = np.round(bounds * len(idx)).astype(int)
        filled = 0
        for g in cls_groups:
            members = idx[groups[idx] == g]
            if g not in group_split:
                group_split[g] = int(np.searchsorted(cuts, filled, side="right"))
            splits[group_split[g]].extend(members.tolist())
            filled += len(members)
    return [sorted(s) for s in splits]


def load_splits(path=SPLIT_FILE):
    raw = json.loads(Path(path).read_text())
    return {name: [(p, int(y)) for p, y in raw[name]] for name in SPLIT_NAMES}


def confusion_matrix(y_true, y_pred, n_classes=len(CLASSES)):
    cm = np.zeros((n_classes, n_classes), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    return cm


def safe_div(a, b):
    return np.divide(a, b, out=np.zeros_like(a, dtype=float), where=b > 0)


def classification_metrics(y_true, y_pred, n_classes=len(CLASSES)):
    cm = confusion_matrix(y_true, y_pred, n_classes)
    tp = np.diag(cm).astype(float)
    precision = safe_div(tp, cm.sum(axis=0).astype(float))
    recall = safe_div(tp, cm.sum(axis=1).astype(float))
    f1 = safe_div(2 * precision * recall, precision + recall)

    if n_classes == len(CLASSES):
        names = CLASSES
    else:
        names = [str(i) for i in range(n_classes)]
    per_class = {}
    for i, name in enumerate(names):
        per_class[name] = {"precision": float(precision[i]), "recall": float(recall[i]),
                           "f1": float(f1[i]), "support": int(cm[i].sum())}

    return {
        "accuracy": float(tp.sum() / max(cm.sum(), 1)),
        "macro_f1": float(f1.mean()),
        "per_class": per_class,
        "confusion": cm.tolist(),
    }


def save_json(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2))


def load_json(path):
    return json.loads(Path(path).read_text())
