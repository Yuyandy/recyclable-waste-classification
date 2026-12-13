# Grad-CAM on layer4 of the fine-tuned resnet18
# saves some examples to results/gradcam_examples.npz, plots.py draws them
import argparse

import numpy as np
import torch
import torch.nn.functional as F

from common import CLASSES, RESULTS_DIR, load_json
from data_torch import INPUT_SIZE, eval_transform, load_tensors
from models import build_resnet18


class GradCAM:
    def __init__(self, model, layer):
        self.model = model.eval()
        self.acts = None
        self.grads = None
        layer.register_forward_hook(self.save_acts)
        layer.register_full_backward_hook(self.save_grads)

    def save_acts(self, module, inp, out):
        self.acts = out

    def save_grads(self, module, grad_in, grad_out):
        self.grads = grad_out[0]

    def __call__(self, x, target):
        self.model.zero_grad()
        logits = self.model(x)
        logits[0, target].backward()
        alpha = self.grads.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((alpha * self.acts).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=(INPUT_SIZE, INPUT_SIZE), mode="bilinear", align_corners=False)
        cam = cam[0, 0].detach().cpu().numpy()
        if cam.max() > 0:
            cam = cam / cam.max()
        return cam


def select_examples(preds, n_fail):
    # most confident correct photo of each class + most confident mistakes
    labels = np.asarray(preds["labels"])
    pred = np.asarray(preds["preds"])
    conf = np.asarray(preds["probs"]).max(axis=1)
    chosen = []
    for c in range(len(CLASSES)):
        idx = np.flatnonzero((labels == c) & (pred == c))
        chosen.append(int(idx[np.argmax(conf[idx])]))
    wrong = np.flatnonzero(labels != pred)
    seen = set()
    for i in wrong[np.argsort(-conf[wrong])]:
        pair = (labels[i], pred[i])
        if pair not in seen:  # only one mistake per (true, pred) pair
            seen.add(pair)
            chosen.append(int(i))
        if len(chosen) == len(CLASSES) + n_fail:
            break
    return chosen


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", default="resnet18_wce_s0")
    parser.add_argument("--n-fail", type=int, default=6)
    args = parser.parse_args()

    run_dir = RESULTS_DIR / "runs" / args.run
    preds = load_json(run_dir / "test_preds.json")
    model = build_resnet18(len(CLASSES), pretrained=False)
    model.load_state_dict(torch.load(run_dir / "model.pt", map_location="cpu"))
    cam = GradCAM(model, model.layer4)

    images, labels, paths = load_tensors("test")
    tf = eval_transform()
    out = {"images": [], "cams": [], "labels": [], "preds": [], "conf": [], "paths": []}
    for i in select_examples(preds, args.n_fail):
        x = tf(images[i]).unsqueeze(0)
        pred = int(preds["preds"][i])
        img = F.interpolate(images[i][None].float(), size=INPUT_SIZE, mode="bilinear", antialias=True)
        out["cams"].append(cam(x, pred))
        out["images"].append(img[0].permute(1, 2, 0).byte().numpy())
        out["labels"].append(int(labels[i]))
        out["preds"].append(pred)
        out["conf"].append(float(max(preds["probs"][i])))
        out["paths"].append(paths[i])
        print(paths[i], "true", CLASSES[labels[i]], "pred", CLASSES[pred], f"conf {out['conf'][-1]:.2f}")

    np.savez_compressed(RESULTS_DIR / "gradcam_examples.npz", **{k: np.asarray(v) for k, v in out.items()})


if __name__ == "__main__":
    main()
