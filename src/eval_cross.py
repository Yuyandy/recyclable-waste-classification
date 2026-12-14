# run all trained cnns on the kaggle photos
import torch
from torch.utils.data import DataLoader, Dataset

from common import CLASSES, RESULTS_DIR, classification_metrics, save_json
from data_torch import eval_transform, kaggle_tensors
from models import build_model
from train import pick_device, predict

OUT_DIR = RESULTS_DIR / "cross"


def model_name(run_name):
    for name in ["resnet18_scratch", "resnet18", "smallcnn"]:
        if run_name.startswith(name):
            return name
    raise ValueError("unknown run " + run_name)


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
            continue  # skip if done
        model = build_model(model_name(run_dir.name), len(CLASSES))
        model.load_state_dict(torch.load(run_dir / "model.pt", map_location="cpu"))
        preds, _ = predict(model.to(device), loader, device)
        metrics = classification_metrics(labels.numpy(), preds)
        save_json({"run": run_dir.name, "n": len(paths), "test": metrics, "preds": preds.tolist()}, out)
        print(f"{run_dir.name} acc {metrics['accuracy']:.3f}  f1 {metrics['macro_f1']:.3f}")


if __name__ == "__main__":
    main()
