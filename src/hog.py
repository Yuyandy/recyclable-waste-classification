# hog features in numpy (Dalal & Triggs 2005)
import numpy as np

from config import HOG_BLOCK as BLOCK, HOG_CELL as CELL, HOG_ORIENTATIONS as ORIENTATIONS
EPS = 1e-5
CLIP = 0.2


def gradients(gray):
    if gray.ndim != 2:
        raise ValueError("need a 2D grayscale image")
    g = gray.astype(np.float64)
    gx = np.zeros_like(g)
    gy = np.zeros_like(g)
    gx[:, 1:-1] = g[:, 2:] - g[:, :-2]
    gy[1:-1, :] = g[2:, :] - g[:-2, :]
    magnitude = np.hypot(gx, gy)
    angle = np.rad2deg(np.arctan2(gy, gx)) % 180.0
    return magnitude, angle


def cell_histograms(gray, orientations=ORIENTATIONS, cell=CELL):
    magnitude, angle = gradients(gray)
    ny = gray.shape[0] // cell
    nx = gray.shape[1] // cell
    magnitude = magnitude[:ny * cell, :nx * cell]
    angle = angle[:ny * cell, :nx * cell]

    # vote into the 2 closest bins (centers 10, 30, ..., 170)
    pos = angle / (180.0 / orientations) - 0.5
    lo = np.floor(pos).astype(int)
    w_hi = pos - lo
    lo_bin = lo % orientations
    hi_bin = (lo + 1) % orientations

    rows = np.arange(ny * cell)[:, None] // cell
    cols = np.arange(nx * cell)[None, :] // cell
    cell_id = rows * nx + cols
    size = ny * nx * orientations
    hist = np.bincount((cell_id * orientations + lo_bin).ravel(),
                       weights=(magnitude * (1 - w_hi)).ravel(), minlength=size)
    hist += np.bincount((cell_id * orientations + hi_bin).ravel(),
                        weights=(magnitude * w_hi).ravel(), minlength=size)
    return hist.reshape(ny, nx, orientations)


def block_normalize(hist, block=BLOCK):
    ny, nx, nb = hist.shape
    by = ny - block + 1
    bx = nx - block + 1
    parts = []
    for i in range(block):
        for j in range(block):
            parts.append(hist[i:i + by, j:j + bx])
    v = np.stack(parts, axis=2).reshape(by * bx, block * block * nb)
    # L2-Hys
    v = v / np.sqrt((v ** 2).sum(axis=1, keepdims=True) + EPS ** 2)
    v = np.minimum(v, CLIP)
    v = v / np.sqrt((v ** 2).sum(axis=1, keepdims=True) + EPS ** 2)
    return v


def hog_descriptor(gray):
    return block_normalize(cell_histograms(gray)).ravel().astype(np.float32)


def descriptor_length(height, width):
    ny = height // CELL
    nx = width // CELL
    return (ny - BLOCK + 1) * (nx - BLOCK + 1) * BLOCK * BLOCK * ORIENTATIONS
