import torch
import torch.nn as nn
from torchvision import models

class ResNet50(nn.Module):
    def __init__(self, num_classes=10, freeze=False, pretrained=True):
        super(ResNet50, self).__init__()
        weights = models.ResNet50_Weights.IMAGENET1K_V1 if pretrained else None
        og_resnet = models.resnet50(weights=weights)

        # everything up to and including layer4 is the conv part
        self.features = nn.Sequential(
            og_resnet.conv1,
            og_resnet.bn1,
            og_resnet.relu,
            og_resnet.maxpool,
            og_resnet.layer1,
            og_resnet.layer2,
            og_resnet.layer3,
            og_resnet.layer4,   # last conv block
        )

        self.avgpool = og_resnet.avgpool

        # replace final fc to match num_classes
        in_features = og_resnet.fc.in_features
        self.fc = nn.Linear(in_features, num_classes)

        if freeze:
            for param in self.fc.parameters():
                param.requires_grad = False

    def forward(self, x):
        features_out = self.features(x)          # (B, 2048, 7, 7) for 224x224
        out = self.avgpool(features_out)         # (B, 2048, 1, 1)
        out = torch.flatten(out, 1)              # (B, 2048)
        out = self.fc(out)                       # (B, num_classes)
        return out, features_out
