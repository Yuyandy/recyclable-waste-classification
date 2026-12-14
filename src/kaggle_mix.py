# extra experiment: put 10% of the kaggle photos into training, test on the other 90%
# python kaggle_mix.py --split   -> data/kaggle_mix.json
# python train.py --model resnet18 --seed 0 --epochs 25 --kaggle-mix
# python kaggle_mix.py --eval    -> old vs new models on the same 90%
import argparse

import numpy as np
import torch
from torch.utils.data import DataLoader

from aggregate import acc_without, summarize
from common import CLASSES, RESULTS_DIR, classification_metrics, load_json, save_json
from data_torch import kaggle_part
from eval_cross import EvalData
from kaggle_data import KAGGLE_DIR, KAGGLE_SPLIT, MIX_DIR, MIX_SPLIT, thumbs
from models import build_model
from train import pick_device, predict

GROUPS = {
    "resnet18_wce": RESULTS_DIR / "runs",  # trashnet only
    "resnet18_mix": MIX_DIR / "runs",  # trashnet + 10% kaggle
}


def make_split(frac, seed):
    labels = np.array([y for _, y in load_json(KAGGLE_SPLIT)["items"]])
    rng = np.random.default_rng(seed)
    train = []
    for cls in range(len(CLASSES)):
        idx = rng.permutation(np.flatnonzero(labels == cls))
        train += idx[:round(frac * len(idx))].tolist()
    train = sorted(train)
    test = sorted(set(range(len(labels))) - set(train))
    save_json({"frac": frac, "seed": seed, "train": train, "test": test}, MIX_SPLIT)
    for name, idx in [("train", train), ("test", test)]:
        counts = np.bincount(labels[idx], minlength=len(CLASSES))
        print(name, len(idx), dict(zip(CLASSES, counts.tolist())))


def train_similarity():
    # each test photo vs its closest kaggle train photo (thumbnail correlation)
    items = load_json(KAGGLE_SPLIT)["items"]
    sp = load_json(MIX_SPLIT)
    th = thumbs([KAGGLE_DIR / p for p, _ in items])
    return np.max(th[sp["test"]] @ th[sp["train"]].T, axis=1)


def run_eval():
    device = pick_device()
    images, labels, _ = kaggle_part("test")
    y = labels.numpy()
    loader = DataLoader(EvalData(images), batch_size=64, shuffle=False)
    far = train_similarity() < 0.8  # test photos that dont look like any train photo
    out = {"n_kaggle_test": len(y), "n_far_from_train": int(far.sum())}
    for group, runs_dir in GROUPS.items():
        rows = []
        for seed in range(3):
            run_dir = runs_dir / f"{group}_s{seed}"
            model = build_model("resnet18", len(CLASSES))
            model.load_state_dict(torch.load(run_dir / "model.pt", map_location="cpu"))
            preds, _ = predict(model.to(device), loader, device)
            m = classification_metrics(y, preds)
            rows.append({"kaggle_acc": m["accuracy"], "kaggle_f1": m["macro_f1"],
                         "kaggle_acc_no_trash": acc_without(m["confusion"], "trash"),
                         "kaggle_trash_recall": m["per_class"]["trash"]["recall"],
                         "kaggle_acc_far": float((preds[far] == y[far]).mean()),
                         "trashnet_acc": load_json(run_dir / "metrics.json")["test"]["accuracy"],
                         "kaggle_confusion": m["confusion"]})
            print(f"{group}_s{seed} kaggle acc {m['accuracy']:.3f} trashnet acc {rows[-1]['trashnet_acc']:.3f}")
        out[group] = {k: summarize([r[k] for r in rows]) for k in rows[0] if k != "kaggle_confusion"}
        out[group]["confusion_sum"] = np.sum([r["kaggle_confusion"] for r in rows], axis=0).tolist()
    save_json(out, MIX_DIR / "summary.json")

    for group in GROUPS:
        s = out[group]
        print(f"{group:14s}", "  ".join(f"{k} {100 * s[k]['mean']:.1f}±{100 * s[k]['std']:.1f}"
                                        for k in s if k != "confusion_sum"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", action="store_true")
    parser.add_argument("--eval", action="store_true")
    parser.add_argument("--frac", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.split:
        make_split(args.frac, args.seed)
    if args.eval:
        run_eval()


if __name__ == "__main__":
    main()
