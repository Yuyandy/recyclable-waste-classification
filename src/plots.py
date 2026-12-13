# make the image figures for the slides (grad-cam, HOG steps, example photos)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from PIL import Image

from common import CLASSES, DATA_DIR, FIG_DIR, RESULTS_DIR
from hog import cell_histograms, gradients
from hog_svm import HOG_SIZE
from kaggle_data import KAGGLE_DIR

DARK = "#12312A"
HOG_EXAMPLE = "glass/glass290.jpg"
CONFLICT_EXAMPLES = ["glass/glass115.jpg", "metal/metal91.jpg"]  # same photo in two classes
KAGGLE_EXAMPLES = ["trash/trash303.jpg", "trash/trash417.jpg"]  # face mask, toothbrushes


def save_rgb(arr, path, scale=2):
    path.parent.mkdir(parents=True, exist_ok=True)
    im = Image.fromarray(arr.astype(np.uint8))
    im.resize((im.width * scale, im.height * scale), Image.LANCZOS).save(path)


def overlay(image, cam, alpha=0.5):
    heat = plt.get_cmap("turbo")(cam)[..., :3] * 255
    return (1 - alpha) * image + alpha * heat


def gradcam_figures():
    data = np.load(RESULTS_DIR / "gradcam_examples.npz")
    out = FIG_DIR / "gradcam"
    for k in range(len(data["labels"])):
        true = CLASSES[data["labels"][k]]
        pred = CLASSES[data["preds"][k]]
        if true == pred:
            name = f"ok_{true}"
        else:
            name = f"fail_{true}_as_{pred}"
        save_rgb(data["images"][k], out / f"{name}_photo.png")
        save_rgb(overlay(data["images"][k].astype(float), data["cams"][k]), out / f"{name}_cam.png")


def hog_glyph(hist, path, cell_px=24):
    # draw each cell's histogram as lines along the edge direction (90 deg from the gradient)
    ny, nx, nb = hist.shape
    h = np.sqrt(np.clip(hist / np.percentile(hist, 99), 0, 1))
    segs = []
    widths = []
    for cy in range(ny):
        for cx in range(nx):
            center = np.array([(cx + 0.5) * cell_px, (cy + 0.5) * cell_px])
            for b in range(nb):
                theta = np.deg2rad((b + 0.5) * 180 / nb + 90)
                d = 0.5 * cell_px * h[cy, cx, b] * np.array([np.cos(theta), -np.sin(theta)])
                segs.append([center - d, center + d])
                widths.append(0.8 + 2.2 * h[cy, cx, b])
    fig = plt.figure(figsize=(nx * cell_px / 100, ny * cell_px / 100), dpi=200)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_facecolor(DARK)
    fig.patch.set_facecolor(DARK)
    ax.add_collection(LineCollection(segs, colors="#8FD6B0", linewidths=widths, capstyle="round"))
    ax.set_xlim(0, nx * cell_px)
    ax.set_ylim(ny * cell_px, 0)
    ax.axis("off")
    fig.savefig(path, facecolor=DARK)
    plt.close(fig)


def hog_figures():
    out = FIG_DIR / "hog"
    out.mkdir(parents=True, exist_ok=True)
    with Image.open(DATA_DIR / HOG_EXAMPLE) as im:
        rgb = np.asarray(im.convert("RGB").resize((HOG_SIZE[0] * 2, HOG_SIZE[1] * 2), Image.LANCZOS))
        gray = np.asarray(im.convert("L").resize(HOG_SIZE, Image.BILINEAR), dtype=float) / 255
    save_rgb(rgb, out / "1_photo.png", scale=2)
    save_rgb(np.repeat((gray * 255)[..., None], 3, axis=2), out / "2_gray.png", scale=4)
    mag, _ = gradients(gray)
    mag = np.clip(mag / np.percentile(mag, 99), 0, 1)
    save_rgb(plt.get_cmap("magma")(mag)[..., :3] * 255, out / "3_gradient.png", scale=4)
    hog_glyph(cell_histograms(gray), out / "4_hog.png")


def class_photos():
    # one photo per class (the grad-cam ones) + the duplicate with two labels
    data = np.load(RESULTS_DIR / "gradcam_examples.npz")
    out = FIG_DIR / "classes"
    out.mkdir(parents=True, exist_ok=True)
    jobs = []
    for k in range(len(CLASSES)):
        jobs.append((str(data["paths"][k]), CLASSES[data["labels"][k]] + ".jpg"))
    for rel in CONFLICT_EXAMPLES:
        jobs.append((rel, "conflict_" + rel.split("/")[0] + ".jpg"))
    for rel, name in jobs:
        with Image.open(DATA_DIR / rel) as im:
            im.convert("RGB").resize((384, 288), Image.LANCZOS).save(out / name, quality=92)


def crop_4x3(im):
    w, h = im.size
    if w * 3 >= h * 4:
        nw = h * 4 // 3
        return im.crop(((w - nw) // 2, 0, (w - nw) // 2 + nw, h))
    # taller than 4:3 -> put it on a white background
    canvas = Image.new("RGB", (h * 4 // 3, h), "white")
    canvas.paste(im, ((canvas.width - w) // 2, 0))
    return canvas


def kaggle_photos():
    out = FIG_DIR / "cross"
    out.mkdir(parents=True, exist_ok=True)
    for k, rel in enumerate(KAGGLE_EXAMPLES, start=1):
        with Image.open(KAGGLE_DIR / rel) as im:
            small = crop_4x3(im.convert("RGB")).resize((384, 288), Image.LANCZOS)
            small.save(out / f"kaggle_trash_{k}.jpg", quality=92)


if __name__ == "__main__":
    gradcam_figures()
    hog_figures()
    class_photos()
    kaggle_photos()
