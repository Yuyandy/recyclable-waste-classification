# Recyclable waste classification

EE P 596 final project, Yuyan Ding and Mingzhen Cai

## Project overview

Given one photo of a single item, predict which of 6 recycling classes it belongs to:
cardboard, glass, metal, paper, plastic or trash. One wrong item can contaminate a whole
recycling batch, and sorting by hand is slow, so a classifier like this could sit in a smart bin,
on a sorting line or in a phone app.

Our main model is a ResNet-18 pretrained on ImageNet that we fine tune on TrashNet. The question we
ask is whether it beats a classical pipeline (HOG features + SVM) by enough to justify its extra cost.
Goal: at least 90% test accuracy. We reach 93.8%. We also test on photos from a second dataset
(Kaggle garbage classification) and try putting 10% of those photos into training.

## Setup

Python 3.10 or newer.

```
git clone https://github.com/Yuyandy/recyclable-waste-classification.git
cd recyclable-waste-classification
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Runs on CPU. Training uses an Apple GPU (MPS) or CUDA when there is one.

## How to run the demo

```
python demo/demo.py
```

The script
1. downloads the trained weights (45 MB) into `checkpoints/` the first time,
2. classifies the 12 photos in `demo/samples/` (2 per class, all from our TrashNet test split, never used in training),
3. writes the results to `results/demo/`.

To classify your own photos: `python src/main.py predict path/to/photo1.jpg path/to/photo2.jpg`

## Expected output

In the terminal:

```
cardboard_1.jpg    -> cardboard 100%
cardboard_2.jpg    -> cardboard 100%
glass_1.jpg        -> glass     100%
glass_2.jpg        -> glass     100%
metal_1.jpg        -> metal     87%
metal_2.jpg        -> metal     100%
paper_1.jpg        -> paper     99%
paper_2.jpg        -> paper     99%
plastic_1.jpg      -> plastic   100%
plastic_2.jpg      -> plastic   100%
trash_1.jpg        -> metal     89%
trash_2.jpg        -> trash     99%
11/12 correct, saved results/demo/predictions.csv and predictions.png
```

- `results/demo/predictions.csv`: predicted class, confidence, true label and the probability of every class, one row per photo
- `results/demo/predictions.png`: the photos with their predictions (green = right, red = wrong)

trash_1 is a real mistake: the model calls this trash photo metal. Trash is our weakest class.
Confidences can differ by a fraction of a percent between CPU and GPU.

![demo output](results/demo/predictions.png)

## Pre-trained model

Download: https://github.com/Yuyandy/recyclable-waste-classification/releases/download/v1.0/resnet18_trashnet.pt
(release page: https://github.com/Yuyandy/recyclable-waste-classification/releases/tag/v1.0)

It is the `state_dict` of torchvision's `resnet18` with the last layer replaced by a 512-to-6 linear
layer, seed 0 of our main model (93.4% on the TrashNet test set). `demo/demo.py` downloads it and
checks its sha256. To load it yourself:

```python
import sys; sys.path.insert(0, "src")
from model import load_trained, predict_files
model = load_trained("checkpoints/resnet18_trashnet.pt")
probs = predict_files(model, ["demo/samples/glass_1.jpg"])  # order: cardboard glass metal paper plastic trash
```

## Results

Test set is 378 TrashNet photos, CNN numbers are the mean of 3 seeds.

| model | TrashNet acc | F1 | Kaggle acc |
|---|---|---|---|
| ResNet-18 fine tuned | 93.8 ± 0.6 | 0.93 | 56.9 |
| ResNet-18 no class weights | 93.7 ± 0.6 | 0.92 | 55.7 |
| ResNet-18 from scratch | 83.4 ± 2.8 | 0.81 | 28.8 |
| small CNN | 79.0 ± 0.3 | 0.77 | 34.4 |
| ResNet-18 only fc trained | 72.8 ± 1.0 | 0.70 | - |
| HOG + color + SVM | 65.1 | 0.63 | 15.3 |
| HOG + SVM | 61.6 | 0.60 | 13.5 |

Kaggle: always guessing glass gives 39%. Without the trash class ResNet-18 gets 68%
(Kaggle trash is masks and toothbrushes, TrashNet trash is mostly wrappers).

### Kaggle with 10% of it in training

We put 394 Kaggle photos (10%, same class mix) into training and tested on the other 3535.
Same training as before, 3 seeds, best epoch still picked on TrashNet val.

| model | Kaggle acc (3535 photos) | Kaggle trash recall | TrashNet acc |
|---|---|---|---|
| ResNet-18, TrashNet only | 56.9 ± 2.2 | 3.2 | 93.8 ± 0.6 |
| ResNet-18, + 10% Kaggle | 91.6 ± 0.6 | 93.3 | 93.8 ± 0.8 |

Not from duplicates: on the 3046 test photos with thumbnail correlation < 0.8 to every training photo it is
still 91.3%. Train and test here come from the same dataset, so this says a few photos from the new source
fix most of the drop, not that the model works on any new photos.

Speed on 1 CPU thread: ResNet-18 25 ms per photo, HOG + color + SVM 12 ms.

## Hyperparameters and training setup

All values are in [`src/config.py`](src/config.py), with a comment on each. In short:

- **Data**: 2521 TrashNet photos after removing duplicates, split 70/15/15 by class with seed 42
  (1765 / 378 / 378). Photos are resized to 256x256, then 224x224, ImageNet normalization.
- **Augmentation** (train only): random crop keeping 50-100% of the photo, horizontal and vertical flip,
  rotation up to 15 degrees, small color jitter.
- **ResNet-18**: stage 1 trains only the new fc layer for 5 epochs (lr 1e-3, backbone frozen), stage 2
  fine tunes all layers for 25 epochs (lr 1e-4, low so the pretrained features are not destroyed).
- **From scratch** (small CNN, ResNet-18 without pretraining): 60 epochs, lr 1e-3.
- **All CNNs**: AdamW, weight decay 0.01, batch 32, one-cycle schedule (10% warm-up, cosine decay),
  cross-entropy weighted by inverse class frequency (trash is only 5%), seeds 0, 1, 2.
  The kept epoch is the one with the best validation macro-F1; the test set is never used for any choice.
- **HOG + SVM**: 128x96 grayscale, 8x8 cells, 9 orientations, 2x2 blocks (5940 numbers per photo),
  optional 128-bin HSV color histogram; RBF SVM with C and gamma picked on validation macro-F1.
- Hardware: Apple M4 Pro laptop. Fine tuning ResNet-18 takes about 6 minutes per run.

## Reproduce everything

Data is not in the repo:
- TrashNet `dataset-resized.zip` from https://github.com/garythung/trashnet, unzip to `data/trashnet_raw/dataset-resized/`
- Kaggle garbage classification (12 classes), we used the Hugging Face copy
  https://huggingface.co/datasets/UdaraChamidu/Garbage-Classification-with-12-classes,
  unzip to `data/kaggle_raw/garbage_classification/`

Everything: `bash scripts/run_all.sh` (CNN training took about 1.5 h on an M4 Pro)

One run: `python src/main.py train --model resnet18 --seed 0`
(add `--kaggle-mix` for the 10% Kaggle version, after `cd src && python kaggle_mix.py --split`)

Tests: `python -m unittest discover -s tests`

## Files

```
src/
  main.py            entry point: predict photos or train one cnn
  config.py          hyperparameters and training setup
  model.py           resnet18 and the small cnn, loading weights, prediction
  utils.py           paths, class names, split, metrics
  make_split.py      finds duplicate photos, makes the 70/15/15 split
  data_torch.py      dataset and augmentation
  train.py           train + test one run
  hog.py             hog features in numpy
  hog_svm.py         hog + svm with grid search
  gradcam.py         grad-cam examples
  kaggle_data.py     kaggle test set, removes photos that are also in trashnet
  eval_cross.py      cnns on the kaggle photos
  eval_cross_hog.py  hog + svm on the kaggle photos
  kaggle_mix.py      10% kaggle into training, test on the rest
  benchmark_cnn.py   cnn speed
  benchmark_hog.py   hog + svm speed
  aggregate.py       all results -> results/summary.json
  plots.py           figures for the slides
demo/                demo.py and 12 sample photos
checkpoints/         trained weights go here (downloaded by the demo)
data/                split files; datasets are downloaded separately (see above)
results/             metrics of every run, demo output
figures/             figures in the slides
scripts/             run everything
tests/               unit tests
```

## Notes

- 3 photos in TrashNet are the same file in 2 classes, we removed all 6 copies. 6 near duplicate pairs
  are kept in the same split so test has no copies of train photos. 2521 photos left (1765 / 378 / 378).
- The Kaggle set has TrashNet photos in it. We removed every photo whose thumbnail has correlation >= 0.95
  with a TrashNet photo (2359 removed, 3929 left).

## Acknowledgments

- TrashNet dataset by Gary Thung and Mindy Yang: https://github.com/garythung/trashnet
  (the demo sample photos come from it)
- Garbage Classification (12 classes) on Kaggle, Hugging Face copy by UdaraChamidu:
  https://huggingface.co/datasets/UdaraChamidu/Garbage-Classification-with-12-classes
- ResNet-18 and its ImageNet weights from torchvision (He et al., Deep Residual Learning for Image Recognition, 2016)
- HOG: Dalal and Triggs, Histograms of Oriented Gradients for Human Detection, 2005 (our own NumPy version)
- Grad-CAM: Selvaraju et al., 2017
- PyTorch, torchvision, scikit-learn, NumPy, Pillow, matplotlib
