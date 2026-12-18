"""Demo: classify the photos in demo/samples with the trained ResNet-18.

    python demo/demo.py

1. downloads the trained weights to checkpoints/ if they are not there yet
2. predicts a class for every photo in demo/samples
3. writes results/demo/predictions.csv and results/demo/predictions.png
"""
import csv
import hashlib
import sys
import urllib.request
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from model import load_trained, predict_files  # noqa: E402
from utils import CLASSES  # noqa: E402

SAMPLES = ROOT / "demo" / "samples"
OUT_DIR = ROOT / "results" / "demo"
WEIGHTS = ROOT / "checkpoints" / "resnet18_trashnet.pt"
WEIGHTS_URL = "https://github.com/Yuyandy/recyclable-waste-classification/releases/download/v1.0/resnet18_trashnet.pt"
WEIGHTS_SHA256 = "5a288b7c5f22705b0ac78f6ab31fc93d9c1c0504cf83d977b10658c1a2f61f31"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def get_weights():
    if not WEIGHTS.exists():
        print(f"downloading weights (45 MB) to {WEIGHTS.relative_to(ROOT)} ...")
        WEIGHTS.parent.mkdir(parents=True, exist_ok=True)
        tmp = WEIGHTS.with_suffix(".part")
        try:
            urllib.request.urlretrieve(WEIGHTS_URL, tmp)
        except OSError as e:
            sys.exit(f"download failed ({e}). Download it by hand from\n  {WEIGHTS_URL}\n"
                     f"and save it as {WEIGHTS}")
        tmp.rename(WEIGHTS)
    if sha256(WEIGHTS) != WEIGHTS_SHA256:
        sys.exit(f"{WEIGHTS} is not the expected file, delete it and run again")
    return WEIGHTS


def read_labels():
    with open(SAMPLES / "labels.csv") as f:
        return {row["file"]: row["true_label"] for row in csv.DictReader(f)}


def save_grid(paths, preds, confs, labels, out):
    cols = 6
    rows = (len(paths) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.4, rows * 2.4))
    for ax in axes.ravel():
        ax.axis("off")
    for ax, path, pred, conf in zip(axes.ravel(), paths, preds, confs):
        with Image.open(path) as im:
            ax.imshow(im.convert("RGB"))
        true = labels.get(path.name)
        color = "green" if true in (None, pred) else "red"
        ax.set_title(f"{pred} {conf:.0%}\n(true: {true})", fontsize=9, color=color)
    fig.tight_layout()
    fig.savefig(out, dpi=90)
    plt.close(fig)


def main():
    model = load_trained(get_weights())
    paths = sorted(SAMPLES.glob("*.jpg"))
    if not paths:
        sys.exit(f"no .jpg photos in {SAMPLES}")
    labels = read_labels()
    probs = predict_files(model, paths)
    preds = [CLASSES[p.argmax()] for p in probs]
    confs = [float(p.max()) for p in probs]

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUT_DIR / "predictions.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["file", "predicted", "confidence", "true_label"] + [f"p_{c}" for c in CLASSES])
        for path, pred, conf, p in zip(paths, preds, confs, probs):
            w.writerow([path.name, pred, f"{conf:.3f}", labels.get(path.name, "")] + [f"{v:.3f}" for v in p])
    save_grid(paths, preds, confs, labels, OUT_DIR / "predictions.png")

    for path, pred, conf in zip(paths, preds, confs):
        print(f"{path.name:18s} -> {pred:9s} {conf:.0%}")
    correct = sum(labels.get(p.name) == pred for p, pred in zip(paths, preds))
    print(f"{correct}/{len(paths)} correct, saved results/demo/predictions.csv and predictions.png")


if __name__ == "__main__":
    main()
