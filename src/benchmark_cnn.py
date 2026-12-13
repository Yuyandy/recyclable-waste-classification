# CNN speed on CPU: jpg file -> prediction, 1 thread, 1 image at a time
import statistics
import time

import numpy as np
import torch
from PIL import Image

from common import CLASSES, DATA_DIR, RESULTS_DIR, load_splits, save_json
from data_torch import INPUT_SIZE, eval_transform
from models import build_model, count_params

N_IMAGES = 100


def latency_ms(model, rel_paths):
    tf = eval_transform()
    times = []
    with torch.inference_mode():
        for rel in rel_paths:
            t0 = time.perf_counter()
            with Image.open(DATA_DIR / rel) as im:
                arr = np.asarray(im.convert("RGB").resize((INPUT_SIZE, INPUT_SIZE), Image.BILINEAR))
            x = tf(torch.from_numpy(arr).permute(2, 0, 1)).unsqueeze(0)
            model(x).argmax(1)
            times.append(1000 * (time.perf_counter() - t0))
    return statistics.median(times[5:])  # skip the first few (warm up)


def main():
    torch.set_num_threads(1)
    paths = [p for p, _ in load_splits()["test"][:N_IMAGES]]
    out = {}
    # speed does not depend on the weights, so no need to load a checkpoint
    for name, arch in [("resnet18", "resnet18_scratch"), ("smallcnn", "smallcnn")]:
        model = build_model(arch, len(CLASSES)).eval()
        ms = latency_ms(model, paths)
        params = count_params(model)
        out[name] = {"params": params, "size_mb": params * 4 / 1e6, "cpu_ms_per_image": ms}
        print(f"{name}: {params / 1e6:.2f}M params, {ms:.1f} ms per image")
    save_json(out, RESULTS_DIR / "cnn_cost.json")


if __name__ == "__main__":
    main()
