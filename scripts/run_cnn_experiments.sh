#!/bin/bash
# train all CNN runs one after another
cd "$(dirname "$0")/../src"

for s in 0 1 2; do python train.py --model resnet18 --seed $s --epochs 25 --head-epochs 5; done
for s in 0 1 2; do python train.py --model smallcnn --seed $s --epochs 60; done
for s in 0 1 2; do python train.py --model resnet18 --seed $s --epochs 25 --head-epochs 5 --unweighted; done
for s in 0 1 2; do python train.py --model resnet18_scratch --seed $s --epochs 60; done
