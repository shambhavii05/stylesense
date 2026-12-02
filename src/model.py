"""Model definition + preprocessing — identical to the training notebooks (run on Google Colab)."""
import json
from pathlib import Path

import numpy as np
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as T
from PIL import Image


class StyleNet(nn.Module):
    """EfficientNet-B0 backbone with two heads: article type and colour (multi-task)."""

    def __init__(self, n_types, n_colours, pretrained=False):
        super().__init__()
        self.backbone = timm.create_model("efficientnet_b0", pretrained=pretrained, num_classes=0)
        d = self.backbone.num_features
        self.dropout = nn.Dropout(0.2)
        self.type_head = nn.Linear(d, n_types)
        self.colour_head = nn.Linear(d, n_colours)

    def embed(self, x):
        return self.backbone(x)

    def forward(self, x):
        f = self.dropout(self.backbone(x))
        return self.type_head(f), self.colour_head(f)


class Classifier:
    """Loads the trained weights and turns a PIL image into predictions + an embedding."""

    def __init__(self, out_dir: Path):
        self.labels = json.loads((out_dir / "model" / "labels.json").read_text())
        self.types = self.labels["article_types"]
        self.colours = self.labels["colours"]
        self.model = StyleNet(len(self.types), len(self.colours))
        state = torch.load(out_dir / "model" / "stylesense_effb0.pt", map_location="cpu")
        self.model.load_state_dict(state)
        self.model.eval()
        s = self.labels["img_size"]
        # Exactly the eval transform used in training (resize to 224x224, ImageNet normalisation).
        self.transform = T.Compose([T.Resize((s, s)), T.ToTensor(),
                                    T.Normalize(self.labels["mean"], self.labels["std"])])

    def preprocess(self, img: Image.Image) -> torch.Tensor:
        return self.transform(img.convert("RGB")).unsqueeze(0)

    @torch.no_grad()
    def predict(self, img: Image.Image, allowed_types=None):
        """allowed_types: optional list of category names to choose from (e.g. only trousers/jeans/shorts
        when the segmenter already knows the region is pants). Other categories get probability 0."""
        x = self.preprocess(img)
        feats = self.model.backbone(x)
        type_logits = self.model.type_head(feats)
        if allowed_types:
            keep = torch.tensor([t in allowed_types for t in self.types])
            type_logits = type_logits.masked_fill(~keep, float("-inf"))
        pt = F.softmax(type_logits, 1)[0].numpy()
        pc = F.softmax(self.model.colour_head(feats), 1)[0].numpy()
        emb = F.normalize(feats, dim=1)[0].numpy().astype(np.float32)
        colour_probs = {c: float(p) for c, p in zip(self.colours, pc)}
        # "Other" is a catch-all bucket used in training; never show it as the answer —
        # report the highest-scoring real colour instead.
        real = {c: p for c, p in colour_probs.items() if c != "Other"}
        return {
            "type_probs": {t: float(p) for t, p in zip(self.types, pt)},
            "colour_probs": colour_probs,
            "type": self.types[int(pt.argmax())],
            "colour": max(real, key=real.get),
            "embedding": emb,
        }
