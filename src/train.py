# train + test one cnn
# resnet18: first only the fc layer, then fine tune all layers
# python train.py --model resnet18 --seed 0
import argparse
import copy
import time

import numpy as np
import torch
from torch import nn

from utils import CLASSES, RESULTS_DIR, classification_metrics, save_json
from data_torch import class_weights, kaggle_part, make_loaders
from kaggle_data import MIX_DIR
from config import (BATCH_SIZE, FINETUNE_EPOCHS, FINETUNE_LR, HEAD_EPOCHS, HEAD_LR,
                    SCRATCH_EPOCHS, SCRATCH_LR, WEIGHT_DECAY)
from model import build_model, count_params


def pick_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    probs = []
    for x, _ in loader:
        probs.append(torch.softmax(model(x.to(device)), dim=1).cpu())
    probs = torch.cat(probs).numpy()
    return probs.argmax(1), probs


def evaluate(model, split, device):
    preds, probs = predict(model, split["loader"], device)
    y = split["labels"].numpy()
    loss = nn.NLLLoss()(torch.log(torch.from_numpy(probs).clamp_min(1e-8)), torch.from_numpy(y))
    metrics = {"loss": float(loss)}
    metrics.update(classification_metrics(y, preds))
    return metrics, preds, probs


def train_epoch(model, loader, device, criterion, optimizer, scheduler, frozen):
    model.train()
    if frozen:
        model.eval()  # frozen backbone -> keep imagenet bn stats
    total = 0.0
    n = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        loss = criterion(model(x), y)
        loss.backward()
        optimizer.step()
        scheduler.step()
        total += loss.item() * len(y)
        n += len(y)
    return total / n


def run_stage(name, model, data, device, criterion, params, lr, epochs, wd, frozen, history):
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=wd)
    steps = epochs * len(data["train"]["loader"])
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=lr, total_steps=steps,
                                                    pct_start=0.1, anneal_strategy="cos")
    best_f1, best_state, best_epoch = -1.0, None, -1
    for epoch in range(epochs):
        t0 = time.time()
        train_loss = train_epoch(model, data["train"]["loader"], device, criterion, optimizer, scheduler, frozen)
        val, _, _ = evaluate(model, data["val"], device)
        history.append({"stage": name, "epoch": epoch, "train_loss": train_loss,
                        "val_loss": val["loss"], "val_acc": val["accuracy"],
                        "val_macro_f1": val["macro_f1"], "seconds": time.time() - t0})
        print(f"{name} ep {epoch} loss {train_loss:.3f} val acc {val['accuracy']:.3f}"
              f" f1 {val['macro_f1']:.3f} {time.time() - t0:.1f}s")
        # save best epoch (val f1)
        if val["macro_f1"] > best_f1:
            best_f1, best_state, best_epoch = val["macro_f1"], copy.deepcopy(model.state_dict()), epoch
    model.load_state_dict(best_state)
    return best_f1, best_epoch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="resnet18", choices=["resnet18", "resnet18_scratch", "smallcnn"])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=None,
                        help=f"default {FINETUNE_EPOCHS} for resnet18, {SCRATCH_EPOCHS} otherwise")
    parser.add_argument("--head-epochs", type=int, default=HEAD_EPOCHS)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--wd", type=float, default=WEIGHT_DECAY)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--unweighted", action="store_true")
    parser.add_argument("--tag", default=None)
    parser.add_argument("--kaggle-mix", action="store_true", help="add the 10%% kaggle photos to train")
    args = parser.parse_args()
    if args.epochs is None:
        args.epochs = FINETUNE_EPOCHS if args.model == "resnet18" else SCRATCH_EPOCHS

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = pick_device()
    if args.tag:
        tag = args.tag
    elif args.kaggle_mix:
        tag = f"{args.model}_mix_s{args.seed}"
    else:
        tag = f"{args.model}_{'unw' if args.unweighted else 'wce'}_s{args.seed}"
    out_dir = RESULTS_DIR / "runs" / tag

    extra = None
    if args.kaggle_mix:
        extra = kaggle_part("train")
        out_dir = MIX_DIR / "runs" / tag  # keep out of results/runs
    data = make_loaders(args.batch_size, args.seed, extra)
    n_cls = len(CLASSES)
    if args.unweighted:
        weights = None
    else:
        weights = class_weights(data["train"]["labels"], n_cls).to(device)
    criterion = nn.CrossEntropyLoss(weight=weights)
    model = build_model(args.model, n_cls).to(device)
    history = []
    result = {"tag": tag, "args": vars(args), "device": str(device), "params": count_params(model),
              "class_weights": None if weights is None else weights.cpu().tolist()}

    t_start = time.time()
    if args.model == "resnet18":
        # stage 1: only fc
        for p in model.parameters():
            p.requires_grad = False
        for p in model.fc.parameters():
            p.requires_grad = True
        run_stage("head", model, data, device, criterion, model.fc.parameters(),
                  HEAD_LR, args.head_epochs, args.wd, True, history)
        probe, _, _ = evaluate(model, data["test"], device)
        result["linear_probe_test"] = probe
        print(f"linear probe test acc {probe['accuracy']:.3f}")
        # stage 2: everything
        for p in model.parameters():
            p.requires_grad = True
        best_f1, best_epoch = run_stage("finetune", model, data, device, criterion, model.parameters(),
                                        args.lr or FINETUNE_LR, args.epochs, args.wd, False, history)
    else:
        best_f1, best_epoch = run_stage("full", model, data, device, criterion, model.parameters(),
                                        args.lr or SCRATCH_LR, args.epochs, args.wd, False, history)
    result["train_seconds"] = time.time() - t_start
    result["best_epoch"] = best_epoch
    result["best_val_macro_f1"] = best_f1

    test, preds, probs = evaluate(model, data["test"], device)
    result["test"] = test
    print(f"[{tag}] test acc {test['accuracy']:.4f} f1 {test['macro_f1']:.4f}"
          f" trash recall {test['per_class']['trash']['recall']:.3f} (train {result['train_seconds']:.0f}s)")

    save_json(result, out_dir / "metrics.json")
    save_json(history, out_dir / "history.json")
    save_json({"paths": data["test"]["paths"], "labels": data["test"]["labels"].tolist(),
               "preds": preds.tolist(), "probs": np.round(probs, 5).tolist()}, out_dir / "test_preds.json")
    torch.save(model.state_dict(), out_dir / "model.pt")


if __name__ == "__main__":
    main()
