import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import v2

from common import CACHE_DIR, DATA_DIR, SPLIT_NAMES, load_splits

CACHE_SIZE = 256
INPUT_SIZE = 224
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
WORKERS = 4


def load_tensors(split, size=CACHE_SIZE):
    # decode every jpg once and cache it as a uint8 tensor (much faster epochs)
    items = load_splits()[split]
    paths = [p for p, _ in items]
    cache = CACHE_DIR / f"{split}_{size}.pt"
    if cache.exists():
        blob = torch.load(cache)
        if blob["paths"] == paths:
            return blob["images"], blob["labels"], paths

    arrays = []
    for p in paths:
        with Image.open(DATA_DIR / p) as im:
            arrays.append(np.asarray(im.convert("RGB").resize((size, size), Image.BILINEAR)))
    images = torch.from_numpy(np.stack(arrays)).permute(0, 3, 1, 2)
    labels = torch.tensor([y for _, y in items], dtype=torch.long)
    cache.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"images": images.contiguous(), "labels": labels, "paths": paths}, cache)
    return images, labels, paths


def train_transform():
    return v2.Compose([
        v2.RandomResizedCrop(INPUT_SIZE, scale=(0.5, 1.0), antialias=True),
        v2.RandomHorizontalFlip(),
        v2.RandomVerticalFlip(),
        v2.RandomRotation(15, fill=200),
        v2.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.02),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(MEAN, STD),
    ])


def eval_transform():
    return v2.Compose([
        v2.Resize(INPUT_SIZE, antialias=True),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(MEAN, STD),
    ])


class ImageData(Dataset):
    def __init__(self, images, labels, transform):
        self.images = images
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        return self.transform(self.images[i]), self.labels[i]


def make_loaders(batch_size, seed):
    data = {}
    for split in SPLIT_NAMES:
        images, labels, paths = load_tensors(split)
        if split == "train":
            ds = ImageData(images, labels, train_transform())
            loader = DataLoader(ds, batch_size=batch_size, shuffle=True,
                                generator=torch.Generator().manual_seed(seed),
                                num_workers=WORKERS, persistent_workers=True)
        else:
            ds = ImageData(images, labels, eval_transform())
            loader = DataLoader(ds, batch_size=batch_size, shuffle=False,
                                generator=torch.Generator().manual_seed(seed))
        data[split] = {"loader": loader, "labels": labels, "paths": paths}
    return data


def class_weights(labels, n_classes):
    # inverse frequency, all ones if the classes were balanced
    counts = torch.bincount(labels, minlength=n_classes).float()
    return counts.sum() / (n_classes * counts)
