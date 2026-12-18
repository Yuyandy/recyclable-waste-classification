import numpy as np
import torch
from PIL import Image
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18
from torchvision.transforms import v2

from config import CACHE_SIZE, INPUT_SIZE, MEAN, STD


def build_resnet18(num_classes, pretrained=True):
    weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    model = resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def conv_block(c_in, c_out):
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, padding=1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
        nn.Conv2d(c_out, c_out, 3, padding=1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class SmallCNN(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.features = nn.Sequential(
            conv_block(3, 32),
            conv_block(32, 64),
            conv_block(64, 128),
            conv_block(128, 256),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(0.3), nn.Linear(256, num_classes))

    def forward(self, x):
        return self.head(self.pool(self.features(x)))


def build_model(name, num_classes):
    if name == "resnet18":
        return build_resnet18(num_classes, pretrained=True)
    if name == "resnet18_scratch":
        return build_resnet18(num_classes, pretrained=False)
    if name == "smallcnn":
        return SmallCNN(num_classes)
    raise ValueError("unknown model " + name)


def count_params(model):
    return sum(p.numel() for p in model.parameters())


def load_trained(path, name="resnet18", num_classes=6, device="cpu"):
    # weights saved by train.py with torch.save(model.state_dict(), ...)
    if name == "resnet18":
        # no imagenet download needed, the saved weights replace them
        model = build_resnet18(num_classes, pretrained=False)
    else:
        model = build_model(name, num_classes)
    state = torch.load(path, map_location=device, weights_only=True)
    model.load_state_dict(state)
    return model.to(device).eval()


def preprocess(path):
    # same as evaluation in training: 256x256 resize, then 224, imagenet normalization
    with Image.open(path) as im:
        arr = np.array(im.convert("RGB").resize((CACHE_SIZE, CACHE_SIZE), Image.BILINEAR))
    x = torch.from_numpy(arr).permute(2, 0, 1).contiguous()
    tf = v2.Compose([v2.Resize(INPUT_SIZE, antialias=True), v2.ToDtype(torch.float32, scale=True),
                     v2.Normalize(MEAN, STD)])
    return tf(x)


@torch.no_grad()
def predict_files(model, paths, device="cpu"):
    # returns class probabilities, one row per photo
    x = torch.stack([preprocess(p) for p in paths]).to(device)
    return torch.softmax(model(x), dim=1).cpu().numpy()
