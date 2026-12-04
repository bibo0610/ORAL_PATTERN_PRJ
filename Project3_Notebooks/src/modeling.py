"""Shared model and inference preprocessing definitions."""
import torch
from torch import nn
from torchvision import transforms, models

CLASSES=('calculus','caries','gingivitis','hypodontia','toothDiscoloration','ulcers')
LABELS_VI=('Cao răng','Sâu răng','Viêm nướu','Thiếu răng bẩm sinh','Đổi màu răng','Loét miệng')
ARCHS=('custom_cnn','resnet50','crossvit_9_240')
MEAN=[.485,.456,.406]; STD=[.229,.224,.225]

def image_transform(train=False):
    # Keep the same deterministic preprocessing for training, validation,
    # testing and API inference; train argument retained for compatibility.
    ops=[transforms.Resize(256),transforms.CenterCrop(224)]
    return transforms.Compose(ops+[transforms.ToTensor(),transforms.Normalize(MEAN,STD)])

class CustomCNN(nn.Module):
    def __init__(self):
        super().__init__(); layers=[]; prev=3
        for channels in (32,64,128,256):
            layers += [nn.Conv2d(prev,channels,3,padding=1,bias=False),nn.BatchNorm2d(channels),nn.ReLU(),nn.MaxPool2d(2)]; prev=channels
        self.features=nn.Sequential(*layers,nn.AdaptiveAvgPool2d(1))
        self.head=nn.Sequential(nn.Flatten(),nn.Dropout(.3),nn.Linear(256,len(CLASSES)))
    def forward(self,x): return self.head(self.features(x))

def build_model(arch,pretrained=False):
    if arch=='custom_cnn': return CustomCNN()
    if arch=='resnet50':
        model=models.resnet50(weights=models.ResNet50_Weights.DEFAULT if pretrained else None)
        model.fc=nn.Linear(model.fc.in_features,len(CLASSES)); return model
    if arch=='crossvit_9_240':
        import timm
        return timm.create_model(arch,pretrained=pretrained,num_classes=len(CLASSES))
    raise ValueError(f'Unsupported model: {arch}')
