# Recyclable Waste Classification

EE P 596 final project — Yuyan Ding, Mingzhen Cai

## Overview

We classify a photo of one piece of waste into 6 classes: cardboard, glass, metal, paper, plastic, trash.
The main model is a ResNet-18 pretrained on ImageNet and fine-tuned on TrashNet. We compare it with
a small CNN trained from scratch and with HOG + SVM. Our goal was 90% test accuracy; the fine-tuned
ResNet-18 gets 93.8%.

| model | TrashNet test acc |
|---|---|
| ResNet-18 fine-tuned | 93.8% |
| ResNet-18 from scratch | 83.4% |
| small CNN | 79.0% |
| HOG + color + SVM | 65.1% |
| HOG + SVM | 61.6% |

(CNNs are the mean of 3 seeds.) We also tested on a second dataset (Kaggle garbage classification):
with 10% of its photos added to training, accuracy on the rest is 92%.

## Setup

```
git clone https://github.com/Yuyandy/recyclable-waste-classification.git
cd recyclable-waste-classification
pip install -r requirements.txt
```

## Demo

```
python demo/demo.py
```

It downloads the trained model into `checkpoints/` (first run only), classifies the 12 photos in
`demo/samples/` and saves the results to `results/demo/`.

To try your own photos: `python src/main.py predict photo1.jpg photo2.jpg`

## Expected output

The script prints one line per photo and a summary:

```
cardboard_1.jpg    -> cardboard 100%
glass_1.jpg        -> glass     100%
...
trash_1.jpg        -> metal     89%
trash_2.jpg        -> trash     99%
11/12 correct, saved results/demo/predictions.csv and predictions.png
```

`predictions.csv` has the predicted class and probabilities for each photo, and `predictions.png`
shows the photos with their predictions (wrong ones in red):

![demo output](results/demo/predictions.png)

## Pre-trained model

https://github.com/Yuyandy/recyclable-waste-classification/releases/download/v1.0/resnet18_trashnet.pt

The demo downloads it automatically. If you download it yourself, put it at `checkpoints/resnet18_trashnet.pt`.

## Training and reproducing results

Hyperparameters are in `src/config.py`. In short: ResNet-18 first trains only the new last layer for
5 epochs (lr 1e-3), then all layers for 25 epochs (lr 1e-4), with AdamW, batch size 32,
class-weighted cross-entropy and data augmentation (random crop, flips, rotation, color jitter).
The best epoch is picked by validation macro-F1. The data is split 70/15/15 with a fixed seed.

Datasets (not included in the repo):
- TrashNet: https://github.com/garythung/trashnet — unzip `dataset-resized.zip` so the photos are in `data/trashnet_raw/dataset-resized/<class>/`
- Kaggle garbage classification (12 classes): https://huggingface.co/datasets/UdaraChamidu/Garbage-Classification-with-12-classes — unzip so the photos are in `data/kaggle_raw/garbage_classification/<class>/`

Train one model: `python src/main.py train --model resnet18 --seed 0`

Run all experiments: `bash scripts/run_all.sh` (about 1.5 hours on a MacBook with M4 Pro)

Metrics of every run are in `results/`.

## Acknowledgments

- TrashNet dataset by Gary Thung and Mindy Yang (the demo photos come from it)
- Garbage Classification dataset (Kaggle), Hugging Face copy by UdaraChamidu
- ResNet-18 and ImageNet weights from torchvision
- HOG from Dalal & Triggs (2005), Grad-CAM from Selvaraju et al. (2017)
