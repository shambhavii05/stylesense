"""Grad-CAM: highlights which image regions drove the article-type prediction."""
import numpy as np
import torch.nn as nn
from PIL import Image
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image


class _TypeHead(nn.Module):
    """Grad-CAM needs a model that returns one tensor of logits — use the article-type head."""

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        return self.net(x)[0]


class Explainer:
    def __init__(self, classifier):
        self.clf = classifier
        # Last convolutional block of EfficientNet-B0 (1x1 conv producing 1280 feature maps).
        target_layer = classifier.model.backbone.conv_head
        self.cam = GradCAM(model=_TypeHead(classifier.model), target_layers=[target_layer])

    def heatmap(self, img: Image.Image) -> np.ndarray:
        x = self.clf.preprocess(img)
        grayscale = self.cam(input_tensor=x, targets=None)[0]   # None = explain the top predicted class
        s = x.shape[-1]
        rgb = np.asarray(img.convert("RGB").resize((s, s)), dtype=np.float32) / 255.0
        return show_cam_on_image(rgb, grayscale, use_rgb=True)
