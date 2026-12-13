# baseline: HOG features + RBF SVM
# hog = HOG only, hog_color = HOG + HSV color histogram
import argparse
import time

import numpy as np
from PIL import Image
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from common import DATA_DIR, RESULTS_DIR, classification_metrics, load_json, load_splits, save_json
from hog import hog_descriptor

HOG_SIZE = (128, 96)
COLOR_SIZE = (64, 48)
COLOR_BINS = (8, 4, 4)
C_GRID = [1.0, 3.0, 10.0, 30.0]
GAMMA_SCALE = [0.5, 1.0, 2.0]


def hog_features(im, flip=False):
    gray = im.convert("L").resize(HOG_SIZE, Image.BILINEAR)
    if flip:
        gray = gray.transpose(Image.FLIP_LEFT_RIGHT)
    return hog_descriptor(np.asarray(gray, dtype=np.float64) / 255.0)


def color_features(im):
    hsv = np.asarray(im.convert("RGB").resize(COLOR_SIZE).convert("HSV")).reshape(-1, 3)
    hist, _ = np.histogramdd(hsv, bins=COLOR_BINS, range=((0, 256), (0, 256), (0, 256)))
    hist = hist.ravel()
    return (hist / hist.sum()).astype(np.float32)


def extract(items, variant, flip=False, root=DATA_DIR):
    feats = []
    t0 = time.perf_counter()
    for rel, _ in items:
        with Image.open(root / rel) as im:
            f = hog_features(im, flip)
            if variant == "hog_color":
                f = np.concatenate([f, color_features(im)])
        feats.append(f)
    ms = 1000 * (time.perf_counter() - t0) / len(items)
    return np.stack(feats), ms


def train_data(splits, variant):
    # train set + horizontally flipped copy
    y = np.array([lbl for _, lbl in splits["train"]])
    x, ms = extract(splits["train"], variant)
    x_flip, _ = extract(splits["train"], variant, flip=True)
    return np.concatenate([x, x_flip]), np.concatenate([y, y]), ms


def fit_selected(variant, splits):
    # refit with the C and gamma that hog_svm.py picked on the val set
    cfg = load_json(RESULTS_DIR / "hog_svm" / variant / "metrics.json")
    x_fit, y_fit, _ = train_data(splits, variant)
    scaler = StandardScaler().fit(x_fit)
    xs = scaler.transform(x_fit)
    gamma = cfg["gamma_x"] / (xs.shape[1] * xs.var())
    t0 = time.perf_counter()
    clf = SVC(C=cfg["C"], gamma=gamma, kernel="rbf", class_weight="balanced").fit(xs, y_fit)
    return scaler, clf, time.perf_counter() - t0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", default="hog", choices=["hog", "hog_color"])
    args = parser.parse_args()

    splits = load_splits()
    y_val = np.array([lbl for _, lbl in splits["val"]])
    y_test = np.array([lbl for _, lbl in splits["test"]])
    x_fit, y_fit, feat_ms = train_data(splits, args.variant)
    x_val, _ = extract(splits["val"], args.variant)
    x_test, _ = extract(splits["test"], args.variant)
    print(f"{args.variant}: {x_fit.shape[1]} features, {feat_ms:.1f} ms per image")

    scaler = StandardScaler().fit(x_fit)
    xs_fit = scaler.transform(x_fit)
    xs_val = scaler.transform(x_val)
    xs_test = scaler.transform(x_test)
    base_gamma = 1.0 / (xs_fit.shape[1] * xs_fit.var())  # same as sklearn gamma="scale"

    # grid search on the val set
    search = []
    best = None
    for c in C_GRID:
        for g in GAMMA_SCALE:
            t0 = time.perf_counter()
            clf = SVC(C=c, gamma=g * base_gamma, kernel="rbf", class_weight="balanced")
            clf.fit(xs_fit, y_fit)
            fit_s = time.perf_counter() - t0
            f1 = classification_metrics(y_val, clf.predict(xs_val))["macro_f1"]
            search.append({"C": c, "gamma_x": g, "val_macro_f1": f1, "fit_seconds": fit_s})
            print(f"C={c} gamma x{g}  val F1 {f1:.3f}  ({fit_s:.1f}s)")
            if best is None or f1 > best[0]:
                best = (f1, clf, c, g, fit_s)

    _, clf, c, g, fit_s = best
    t0 = time.perf_counter()
    preds = clf.predict(xs_test)
    pred_ms = 1000 * (time.perf_counter() - t0) / len(xs_test)
    test = classification_metrics(y_test, preds)
    print(f"best C={c} gamma x{g}  test acc {test['accuracy']:.4f}  macro F1 {test['macro_f1']:.4f}")

    out = RESULTS_DIR / "hog_svm" / args.variant
    save_json({"variant": args.variant, "dims": int(x_fit.shape[1]), "C": c, "gamma_x": g,
               "n_support_vectors": int(clf.n_support_.sum()), "fit_seconds": fit_s,
               "feature_ms_per_image": feat_ms, "predict_ms_per_image": pred_ms,
               "search": search, "test": test}, out / "metrics.json")
    save_json({"paths": [p for p, _ in splits["test"]], "labels": y_test.tolist(),
               "preds": preds.tolist()}, out / "test_preds.json")


if __name__ == "__main__":
    main()
