# collect all results into results/summary.json
import numpy as np

from common import CLASSES, RESULTS_DIR, load_json, save_json

GROUPS = {
    "resnet18_wce": "ResNet-18 fine-tuned",
    "resnet18_unw": "ResNet-18, unweighted loss",
    "resnet18_scratch_wce": "ResNet-18 from scratch",
    "smallcnn_wce": "Small CNN (scratch)",
}


def summarize(values):
    arr = np.asarray(values, dtype=float)
    std = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
    return {"mean": float(arr.mean()), "std": std, "n": len(arr), "values": arr.tolist()}


def summarize_test(tests):
    cm = np.sum([np.asarray(t["confusion"]) for t in tests], axis=0)
    recall = {}
    for c in CLASSES:
        recall[c] = summarize([t["per_class"][c]["recall"] for t in tests])
    return {
        "accuracy": summarize([t["accuracy"] for t in tests]),
        "macro_f1": summarize([t["macro_f1"] for t in tests]),
        "recall": recall,
        "confusion_sum": cm.tolist(),
        "confusion_row_pct": (100 * cm / cm.sum(axis=1, keepdims=True)).round(1).tolist(),
    }


def acc_without(confusion, cls):
    # accuracy on the photos whose true class is not cls
    cm = np.asarray(confusion)
    keep = [i for i, c in enumerate(CLASSES) if c != cls]
    return float(cm[keep, keep].sum() / cm[keep].sum())


def run_group(run_name):
    # resnet18_wce_s0 -> resnet18_wce, hog_hog_color -> hog_color
    if run_name.startswith("hog_"):
        return run_name[len("hog_"):]
    return run_name.rsplit("_s", 1)[0]


def cross_dataset():
    groups = {}
    for path in sorted((RESULTS_DIR / "cross").glob("*.json")):
        d = load_json(path)
        groups.setdefault(run_group(d["run"]), []).append(d)
    out = {}
    for key, ds in groups.items():
        tests = [d["test"] for d in ds]
        out[key] = {"n_images": ds[0]["n"], "test": summarize_test(tests),
                    "acc_without_trash": summarize([acc_without(t["confusion"], "trash") for t in tests])}
    return out


def main():
    runs = {}
    for path in sorted((RESULTS_DIR / "runs").glob("*/metrics.json")):
        m = load_json(path)
        runs.setdefault(m["tag"].rsplit("_s", 1)[0], []).append(m)

    summary = {"cnn": {}, "hog": {}}
    for key, label in GROUPS.items():
        if key not in runs:
            print("no runs for", key)
            continue
        ms = runs[key]
        summary["cnn"][key] = {
            "label": label,
            "params": ms[0]["params"],
            "train_seconds": summarize([m["train_seconds"] for m in ms]),
            "best_epoch": [m["best_epoch"] for m in ms],
            "test": summarize_test([m["test"] for m in ms]),
        }
        if key == "resnet18_wce" and "linear_probe_test" in ms[0]:
            summary["cnn"]["resnet18_probe"] = {
                "label": "ResNet-18 linear probe", "params": ms[0]["params"],
                "test": summarize_test([m["linear_probe_test"] for m in ms]),
            }

    for variant in ["hog", "hog_color"]:
        path = RESULTS_DIR / "hog_svm" / variant / "metrics.json"
        if path.exists():
            m = load_json(path)
            summary["hog"][variant] = {
                "label": "HOG + SVM" if variant == "hog" else "HOG + colour + SVM",
                "dims": m["dims"], "C": m["C"], "n_support_vectors": m["n_support_vectors"],
                "fit_seconds": m["fit_seconds"], "feature_ms": m["feature_ms_per_image"],
                "predict_ms": m["predict_ms_per_image"], "test": summarize_test([m["test"]]),
            }

    summary["cross"] = cross_dataset()
    for name in ["cnn_cost", "hog_cost", "data_audit", "kaggle_audit"]:
        path = RESULTS_DIR / (name + ".json")
        if path.exists():
            summary[name] = load_json(path)
    save_json(summary, RESULTS_DIR / "summary.json")

    for block in ["cnn", "hog"]:
        for key, s in summary[block].items():
            acc = s["test"]["accuracy"]
            print(f"{key:22s} acc {100 * acc['mean']:.1f} +- {100 * acc['std']:.1f}"
                  f"  F1 {s['test']['macro_f1']['mean']:.3f}  (n={acc['n']})")
    for key, c in summary["cross"].items():
        print(f"cross {key:16s} acc {100 * c['test']['accuracy']['mean']:.1f}"
              f"  without trash {100 * c['acc_without_trash']['mean']:.1f}")


if __name__ == "__main__":
    main()
