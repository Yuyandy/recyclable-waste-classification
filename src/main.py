"""Entry point.

  python src/main.py predict photo1.jpg photo2.jpg     classify photos with the trained model
  python src/main.py train --model resnet18 --seed 0   train one cnn (same options as train.py)
  bash scripts/run_all.sh                              every experiment in the report
"""
import argparse
import sys
from pathlib import Path

from model import load_trained, predict_files
from utils import CLASSES, ROOT

DEFAULT_WEIGHTS = ROOT / "checkpoints" / "resnet18_trashnet.pt"


def predict(argv):
    parser = argparse.ArgumentParser(prog="main.py predict")
    parser.add_argument("images", nargs="+", type=Path)
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    args = parser.parse_args(argv)
    if not args.weights.exists():
        sys.exit(f"no weights at {args.weights}, see README (Pre-trained model)")
    model = load_trained(args.weights)
    probs = predict_files(model, args.images)
    for path, p in zip(args.images, probs):
        print(f"{path.name}: {CLASSES[p.argmax()]} ({p.max():.0%})")


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in ("predict", "train"):
        sys.exit(__doc__)
    command, rest = sys.argv[1], sys.argv[2:]
    if command == "predict":
        predict(rest)
    else:
        import train
        sys.argv = ["train.py"] + rest
        train.main()


if __name__ == "__main__":
    main()
