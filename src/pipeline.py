"""One object that runs the whole StyleSense pipeline on an uploaded image."""
from PIL import Image

from .complete_look import complete_the_look, group_of, infer_context
from .config import find_out_dir
from .explain import Explainer
from .model import Classifier
from .search import Gallery


class StyleSense:
    def __init__(self, out_dir=None):
        self.out_dir = out_dir or find_out_dir()
        self.clf = Classifier(self.out_dir)
        self.gallery = Gallery(self.out_dir)
        self.explainer = Explainer(self.clf)

    def analyse(self, img: Image.Image, k: int = 8, n_look: int = 3, overrides=None):
        pred = self.clf.predict(img)
        idx, sims = self.gallery.search(pred["embedding"], k=max(k, 10))
        ctx = infer_context(self.gallery, idx)
        for key, val in (overrides or {}).items():
            if val and val != "Auto":
                ctx[key] = val
        similar = [{"idx": int(i), "score": float(s)} for i, s in zip(idx[:k], sims[:k])]
        look = complete_the_look(self.gallery, pred["embedding"], pred["type"], pred["colour"], ctx,
                                 n=n_look, exclude=idx[:k])
        return {"pred": pred, "group": group_of(pred["type"]), "context": ctx,
                "heatmap": self.explainer.heatmap(img), "similar": similar, "look": look}
