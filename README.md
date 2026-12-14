# Recyclable waste classification

EE P 596 final project, Yuyan Ding and Mingzhen Cai

Classify photos of trash into 6 classes (cardboard, glass, metal, paper, plastic, trash) using the TrashNet dataset.
Main model is a ResNet-18 pretrained on ImageNet that we fine tune. Baselines are a small CNN trained from scratch
and HOG + SVM. We also tested everything on photos from another dataset (Kaggle garbage classification),
and tried putting a few of those photos into training.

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

## Run it

```
pip install -r requirements.txt
```

Data is not in the repo:
- TrashNet `dataset-resized.zip` from https://github.com/garythung/trashnet, unzip to `data/trashnet_raw/dataset-resized/`
- Kaggle garbage classification (12 classes), we used the Hugging Face copy
  `UdaraChamidu/Garbage-Classification-with-12-classes`, unzip to `data/kaggle_raw/garbage_classification/`

Everything: `bash scripts/run_all.sh` (CNN training took about 1.5 h on an M4 Pro)

One run: `cd src && python train.py --model resnet18 --seed 0 --epochs 25`
(add `--kaggle-mix` for the 10% Kaggle version, after `python kaggle_mix.py --split`)

Tests: `python -m unittest discover -s tests`

## Files

```
src/
  common.py          paths, class names, split, metrics
  make_split.py      finds duplicate photos, makes the 70/15/15 split
  data_torch.py      dataset and augmentation
  models.py          resnet18 and the small cnn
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
scripts/             run everything
tests/               unit tests
results/             metrics of every run (no model weights)
figures/             figures in the slides
```

## Notes

- 3 photos in TrashNet are the same file in 2 classes, we removed all 6 copies. 6 near duplicate pairs
  are kept in the same split so test has no copies of train photos. 2521 photos left (1765 / 378 / 378).
- The Kaggle set has TrashNet photos in it. We removed every photo whose thumbnail has correlation >= 0.95
  with a TrashNet photo (2359 removed, 3929 left).
