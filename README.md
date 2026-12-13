# Recyclable Waste Classification

EE P 596 final project, Yuyan Ding and Mingzhen Cai.

We classify photos of single waste items into 6 classes (cardboard, glass, metal, paper, plastic, trash)
using the TrashNet dataset. Our main model is an ImageNet-pretrained ResNet-18 that we fine-tune.
We compare it with a small CNN trained from scratch and a HOG + SVM baseline, and we also test
all models on photos from a second dataset (Kaggle Garbage Classification).

Slides: `deck/RecyclableWasteClassification_Final.pptx` (PDF copy next to it), talk script: `deck/speaker_script.md`

## Results

Test set = 378 TrashNet photos. CNNs are the mean of 3 seeds.

| Model | TrashNet test acc | Macro F1 | Kaggle photos acc |
|---|---|---|---|
| ResNet-18 fine-tuned | 93.8 ± 0.6 | 0.93 | 56.9 |
| ResNet-18 unweighted loss | 93.7 ± 0.6 | 0.92 | 55.7 |
| ResNet-18 from scratch | 83.4 ± 2.8 | 0.81 | 28.8 |
| Small CNN | 79.0 ± 0.3 | 0.77 | 34.4 |
| ResNet-18 linear probe (only fc trained) | 72.8 ± 1.0 | 0.70 | - |
| HOG + color + SVM | 65.1 | 0.63 | 15.3 |
| HOG + SVM | 61.6 | 0.60 | 13.5 |

On the Kaggle photos always guessing "glass" gives 39%. ResNet-18 gets 68% if the trash class is left out
(Kaggle "trash" is masks and toothbrushes, TrashNet "trash" is wrappers).

CPU time per photo (1 thread): ResNet-18 25 ms, HOG + color + SVM 12 ms.

## Files

```
src/
  common.py          paths, class names, split function, metrics
  make_split.py      finds duplicate photos and makes the 70/15/15 split -> data/splits.json
  data_torch.py      pytorch dataset / augmentation
  models.py          resnet18 and the small CNN
  train.py           training + test for one run
  hog.py             HOG features written in numpy
  hog_svm.py         HOG + SVM baseline with grid search on the val set
  gradcam.py         Grad-CAM examples
  kaggle_data.py     builds the Kaggle test set (removes photos that are also in TrashNet)
  eval_cross.py      tests the CNNs on the Kaggle photos
  eval_cross_hog.py  tests HOG + SVM on the Kaggle photos
  benchmark_cnn.py   CPU speed of the CNNs
  benchmark_hog.py   CPU speed of HOG + SVM
  aggregate.py       puts all results into results/summary.json
  plots.py           figures for the slides
scripts/             shell scripts to run everything
tests/               unit tests
results/             metrics of every run (model weights are not uploaded)
figures/             figures used in the slides
```

## How to run

```
pip install -r requirements.txt
```

Data (not in the repo):
- TrashNet `dataset-resized.zip` from https://github.com/garythung/trashnet, unzip to `data/trashnet_raw/dataset-resized/`
- Kaggle Garbage Classification (12 classes), we used the Hugging Face copy
  `UdaraChamidu/Garbage-Classification-with-12-classes`, unzip to `data/kaggle_raw/garbage_classification/`

Then run everything (the CNN training took about 1.5 hours on an M4 Pro laptop GPU):

```
bash scripts/run_all.sh
```

or one step, e.g. `cd src && python train.py --model resnet18 --seed 0 --epochs 25`.

Unit tests: `python -m unittest discover -s tests`

## Notes

- 3 photos in TrashNet are the exact same file under two different classes, we removed all 6 copies.
  6 near-duplicate pairs are kept in the same split so the test set has no copies of training photos.
  This leaves 2521 photos (1765 train / 378 val / 378 test).
- The Kaggle dataset contains TrashNet photos too. We removed every Kaggle photo whose small grayscale
  thumbnail has correlation >= 0.95 with a TrashNet photo (2359 removed), 3929 photos are left.
