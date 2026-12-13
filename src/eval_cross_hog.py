# test both HOG + SVM models on the Kaggle photos
import numpy as np

from common import RESULTS_DIR, classification_metrics, load_json, load_splits, save_json
from hog_svm import extract, fit_selected
from kaggle_data import KAGGLE_DIR, KAGGLE_SPLIT


def main():
    splits = load_splits()
    items = [(p, int(y)) for p, y in load_json(KAGGLE_SPLIT)["items"]]
    labels = np.array([y for _, y in items])
    for variant in ["hog", "hog_color"]:
        scaler, clf, _ = fit_selected(variant, splits)
        x, _ = extract(items, variant, root=KAGGLE_DIR)
        preds = clf.predict(scaler.transform(x))
        metrics = classification_metrics(labels, preds)
        save_json({"run": f"hog_{variant}", "n": len(items), "test": metrics, "preds": preds.tolist()},
                  RESULTS_DIR / "cross" / f"hog_{variant}.json")
        print(f"{variant} acc {metrics['accuracy']:.3f}  macro F1 {metrics['macro_f1']:.3f}")


if __name__ == "__main__":
    main()
