import torch
import torch.nn as nn
from torchvision import models

NUM_CLASSES = 10  # EuroSAT has 10

MODEL_NAMES = ["mlp", "vgg16", "resnet50", "efficientnet_b0"]

DISPLAY_NAMES = {
    "mlp": "MLP",
    "vgg16": "VGG16",
    "resnet50": "ResNet-50",
    "efficientnet_b0": "EfficientNet-B0",
}

def _freeze(module):
    for p in module.parameters():
        p.requires_grad = False

# 1) Conventional model: MLP
def build_mlp(num_classes=NUM_CLASSES, input_size=64, in_channels=3,
              hidden_dims=(512, 256), dropout=0.3):
    layers = [nn.Flatten()]
    in_features = in_channels * input_size * input_size
    for h in hidden_dims:
        layers += [
            nn.Linear(in_features, h),
            nn.BatchNorm1d(h),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        ]
        in_features = h
    layers.append(nn.Linear(in_features, num_classes))
    return nn.Sequential(*layers)

# 2) VGG16
def build_vgg16(num_classes=NUM_CLASSES, pretrained=True, freeze_backbone=False):
    weights = models.VGG16_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.vgg16(weights=weights)
    if freeze_backbone:
        _freeze(model.features)
    model.classifier[6] = nn.Linear(model.classifier[6].in_features, num_classes)
    return model

# 3) ResNet-50
def build_resnet50(num_classes=NUM_CLASSES, pretrained=True, freeze_backbone=False):
    weights = models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
    model = models.resnet50(weights=weights)
    if freeze_backbone:
        _freeze(model)
    model.fc = nn.Linear(model.fc.in_features, num_classes)  # new head stays trainable
    return model

# 4) EfficientNet-B0
def build_efficientnet_b0(num_classes=NUM_CLASSES, pretrained=True, freeze_backbone=False):
    weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.efficientnet_b0(weights=weights)
    if freeze_backbone:
        _freeze(model.features)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
    return model

def get_model(name, num_classes=NUM_CLASSES, pretrained=True, freeze_backbone=False, input_size=64):
    name = name.lower()
    if name == "mlp":
        return build_mlp(num_classes=num_classes, input_size=input_size)
    if name == "vgg16":
        return build_vgg16(num_classes, pretrained, freeze_backbone)
    if name == "resnet50":
        return build_resnet50(num_classes, pretrained, freeze_backbone)
    if name == "efficientnet_b0":
        return build_efficientnet_b0(num_classes, pretrained, freeze_backbone)
    raise ValueError(f"Unknown model '{name}'. Choose from {MODEL_NAMES}")

if __name__ == "__main__":
    x = torch.randn(2, 3, 64, 64)
    for n in MODEL_NAMES:
        m = get_model(n, pretrained=False).eval()
        with torch.no_grad():
            out = m(x)
        n_params = sum(p.numel() for p in m.parameters())
        print(f"{DISPLAY_NAMES[n]:<16} output={tuple(out.shape)}  params={n_params:,}")