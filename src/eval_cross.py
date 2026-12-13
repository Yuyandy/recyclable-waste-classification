# test every trained CNN on the Kaggle photos -> results/cross/<run>.json
import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from common import CACHE_DIR, CLASSES, RESULTS_DIR, classification_metrics, load_json, save_json
from data_torch import CACHE_SIZE, eval_transform
from kaggle_data import KAGGLE_DIR, KAGGLE_SPLIT
from models import build_model
from train import pick_device, predict

OUT_DIR = RESULTS_DIR / "cross"


def model_name(run_name):
    for name in ["resnet18_scratch", "resnet18", "smallcnn"]:
        if run_name.startswith(name):
            return name
    raise ValueError("unknown run " + run_name)


def kaggle_tensors():
    items = load_json(KAGGLE_SPLIT)["items"]
    paths = [p for p, _ in items]
    cache = CACHE_DIR / f"kaggle_xd_{CACHE_SIZE}.pt"
    if cache.exists():
        blob = torch.load(cache)
        if blob["paths"] == paths:
            return blob["images"], blob["labels"], paths

    arrays = []
    for rel in paths:
        with Image.open(KAGGLE_DIR / rel) as im:
            arrays.append(np.asarray(im.convert("RGB").resize((CACHE_SIZE, CACHE_SIZE), Image.BILINEAR)))
    images = torch.from_numpy(np.stack(arrays)).permute(0, 3, 1, 2).contiguous()
    labels = torch.tensor([int(y) for _, y in items], dtype=torch.long)
    torch.save({"images": images, "labels": labels, "paths": paths}, cache)
    return images, labels, paths


class EvalData(Dataset):
    def __init__(self, images):
        self.images = images
        self.tf = eval_transform()

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        return self.tf(self.images[i]), 0


def main():
    device = pick_device()
    images, labels, paths = kaggle_tensors()
    loader = DataLoader(EvalData(images), batch_size=64, shuffle=False)
    for run_dir in sorted((RESULTS_DIR / "runs").iterdir()):
        out = OUT_DIR / f"{run_dir.name}.json"
        if out.exists() or not (run_dir / "model.pt").exists():
            continue  # already done
        model = build_model(model_name(run_dir.name), len(CLASSES))
        model.load_state_dict(torch.load(run_dir / "model.pt", map_location="cpu"))
        preds, _ = predict(model.to(device), loader, device)
        metrics = classification_metrics(labels.numpy(), preds)
        save_json({"run": run_dir.name, "n": len(paths), "test": metrics, "preds": preds.tolist()}, out)
        print(f"{run_dir.name:24s} acc {metrics['accuracy']:.3f}  macro F1 {metrics['macro_f1']:.3f}")


if __name__ == "__main__":
    main()
