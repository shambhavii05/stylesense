"""Clothing segmentation: find each garment in a photo and cut it out onto a white background.

Uses a pre-trained SegFormer-B2 human-parsing model (mattmdjaga/segformer_b2_clothes, trained on the ATR
dataset; NVIDIA SegFormer licence = non-commercial / research use). Every pixel gets a label such as
Upper-clothes, Pants, Left-shoe, Bag or Background. Each garment is cropped and placed on white so it looks
like the studio product photos our classifier was trained on.
"""
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

# Segmenter label ids -> shopper-facing item name.
ITEM_LABELS = {"Top": [4], "Pants": [6], "Shoes": [9, 10], "Bag": [16], "Belt": [8], "Sunglasses": [3],
               "Skirt": [5], "Dress": [7], "Hat": [1], "Scarf": [17]}
PERSON_LABELS = [2, 11, 12, 13, 14, 15]          # hair, face, legs, arms

# Which of our 20 trained categories each segmented item may be (None = not in our catalogue).
ALLOWED_TYPES = {
    "Top": ["Tshirts", "Shirts", "Tops", "Kurtas"],
    "Pants": ["Jeans", "Trousers", "Shorts"],
    "Shoes": ["Casual Shoes", "Sports Shoes", "Formal Shoes", "Heels", "Flats", "Sandals", "Flip Flops"],
    "Bag": ["Handbags", "Backpacks"],
    "Belt": ["Belts"],
    "Sunglasses": ["Sunglasses"],
    "Skirt": None, "Dress": None, "Hat": None, "Scarf": None,
}
MIN_AREA = {"Top": 0.02, "Pants": 0.02, "Shoes": 0.004, "Bag": 0.01, "Belt": 0.002, "Sunglasses": 0.001,
            "Skirt": 0.02, "Dress": 0.03, "Hat": 0.005, "Scarf": 0.005}


class Segmenter:
    def __init__(self, model_dir: Path, max_side: int = 640):
        from transformers import AutoModelForSemanticSegmentation, SegformerImageProcessor
        self.processor = SegformerImageProcessor.from_pretrained(str(model_dir))
        self.model = AutoModelForSemanticSegmentation.from_pretrained(str(model_dir), use_safetensors=True).eval()
        self.max_side = max_side

    @torch.no_grad()
    def parse(self, img: Image.Image) -> np.ndarray:
        """Return an H x W array of label ids (same size as `img`)."""
        inputs = self.processor(images=img, return_tensors="pt")
        logits = self.model(**inputs).logits                     # 1 x 18 x h/4 x w/4
        up = F.interpolate(logits, size=img.size[::-1], mode="bilinear", align_corners=False)
        return up.argmax(1)[0].numpy()

    def items(self, img: Image.Image):
        """Find garments. Returns (items, has_person); items sorted by area, each a dict with
        name, area (fraction of image), crop (PIL, white background), supported (bool)."""
        img = img.convert("RGB")
        img.thumbnail((self.max_side, self.max_side))
        mask = self.parse(img)
        arr = np.asarray(img)
        found = []
        for name, ids in ITEM_LABELS.items():
            m = np.isin(mask, ids)
            area = float(m.mean())
            if area < MIN_AREA[name]:
                continue
            found.append({"name": name, "area": area, "crop": cut_out(arr, m),
                          "supported": ALLOWED_TYPES[name] is not None})
        found.sort(key=lambda d: -d["area"])
        has_person = float(np.isin(mask, PERSON_LABELS).mean()) > 0.01
        return found, has_person


def cut_out(arr: np.ndarray, m: np.ndarray, margin: float = 0.08) -> Image.Image:
    """Paint everything except the garment white, crop to it, and pad to a 3:4 product-photo frame."""
    out = np.full_like(arr, 255)
    out[m] = arr[m]
    ys, xs = np.where(m)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    h, w = y1 - y0, x1 - x0
    crop = Image.fromarray(out[y0:y1, x0:x1])
    # pad with white: a margin around the item and a 3:4 (w:h) frame like the catalogue photos
    W = int(max(w, h * 3 / 4) * (1 + 2 * margin))
    H = int(max(h, w * 4 / 3) * (1 + 2 * margin))
    canvas = Image.new("RGB", (W, H), (255, 255, 255))
    canvas.paste(crop, ((W - w) // 2, (H - h) // 2))
    return canvas
