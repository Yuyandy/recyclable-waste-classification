#!/bin/bash
# full pipeline, run from the project root: bash scripts/run_all.sh
set -e
cd "$(dirname "$0")/../src"

python make_split.py
python hog_svm.py --variant hog
python hog_svm.py --variant hog_color
bash ../scripts/run_cnn_experiments.sh
python gradcam.py --run resnet18_wce_s0

python kaggle_data.py
python eval_cross.py
python eval_cross_hog.py

OMP_NUM_THREADS=1 python benchmark_cnn.py
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python benchmark_hog.py

python aggregate.py
python plots.py
