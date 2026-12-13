# HOG + SVM speed on CPU, same way as benchmark_cnn.py
# run with OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
import statistics
import time

import numpy as np
from PIL import Image

from common import DATA_DIR, RESULTS_DIR, load_splits, save_json
from hog_svm import color_features, fit_selected, hog_features

N_IMAGES = 100


def main():
    splits = load_splits()
    out = {}
    for variant in ["hog", "hog_color"]:
        scaler, clf, fit_s = fit_selected(variant, splits)
        times = []
        for rel, _ in splits["test"][:N_IMAGES]:
            t0 = time.perf_counter()
            with Image.open(DATA_DIR / rel) as im:
                f = hog_features(im)
                if variant == "hog_color":
                    f = np.concatenate([f, color_features(im)])
            clf.predict(scaler.transform(f[None]))
            times.append(1000 * (time.perf_counter() - t0))
        ms = statistics.median(times[5:])
        out[variant] = {"fit_seconds": fit_s, "cpu_ms_per_image": ms,
                        "n_support_vectors": int(clf.n_support_.sum()), "dims": int(scaler.n_features_in_)}
        print(f"{variant}: fit {fit_s:.1f}s, {ms:.1f} ms per image, {out[variant]['n_support_vectors']} SVs")
    save_json(out, RESULTS_DIR / "hog_cost.json")


if __name__ == "__main__":
    main()
