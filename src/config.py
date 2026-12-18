# hyperparameters and training setup, in one place
# train.py, data_torch.py and hog_svm.py read their defaults from here

# data
SPLIT_FRACTIONS = (0.7, 0.15, 0.15)  # train / val / test, stratified by class
SPLIT_SEED = 42                      # fixed, so everyone gets the same split
CACHE_SIZE = 256                     # photos are resized to 256x256 once and cached
INPUT_SIZE = 224                     # ResNet-18's ImageNet input size
MEAN = (0.485, 0.456, 0.406)         # ImageNet mean / std, needed for the pretrained weights
STD = (0.229, 0.224, 0.225)

# augmentation (train only)
CROP_SCALE = (0.5, 1.0)   # random crop keeps 50-100% of the photo
ROTATION_DEG = 15         # objects lie at any angle on the board
JITTER = dict(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.02)  # small lighting changes

# cnn training
SEEDS = (0, 1, 2)         # every cnn result is the mean of these 3 runs
BATCH_SIZE = 32
WEIGHT_DECAY = 0.01       # AdamW
HEAD_EPOCHS = 5           # resnet18 stage 1: only the new fc layer, backbone frozen
HEAD_LR = 1e-3
FINETUNE_EPOCHS = 25      # resnet18 stage 2: all layers
FINETUNE_LR = 1e-4        # low, so the pretrained features are not destroyed
SCRATCH_EPOCHS = 60       # small cnn / resnet18 from scratch need more epochs
SCRATCH_LR = 1e-3
# schedule: one-cycle, 10% warm-up then cosine decay (train.py)
# loss: cross-entropy weighted by inverse class frequency (trash is only 5%)
# checkpoint: the epoch with the best validation macro-F1; test is never used for choices

# hog + svm
HOG_SIZE = (128, 96)      # width, height; keeps TrashNet's 4:3 shape
HOG_ORIENTATIONS = 9      # standard Dalal & Triggs settings
HOG_CELL = 8
HOG_BLOCK = 2
SVM_C_GRID = [1.0, 3.0, 10.0, 30.0]  # searched on validation macro-F1
SVM_GAMMA_SCALE = [0.5, 1.0, 2.0]    # times sklearn's gamma="scale"
