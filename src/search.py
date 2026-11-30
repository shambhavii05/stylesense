"""FAISS visual search. Embeddings are L2-normalised, so inner product == cosine similarity."""
import zipfile
from pathlib import Path

import faiss
import numpy as np
import pandas as pd


class Gallery:
    def __init__(self, out_dir: Path):
        g = out_dir / "gallery"
        self.meta = pd.read_csv(g / "gallery_meta.csv", dtype={"id": str}).fillna("Unknown")
        emb = np.load(g / "gallery_embeddings.npy").astype(np.float32)
        faiss.normalize_L2(emb)                       # already unit length; this is just a safety net
        self.emb = emb
        self.index = faiss.IndexFlatIP(emb.shape[1])  # exact search, inner product
        self.index.add(emb)
        self.image_dir = g / "images"
        if not self.image_dir.exists():               # first run: unzip the gallery images
            with zipfile.ZipFile(g / "gallery_images.zip") as z:
                z.extractall(self.image_dir)

    def image_path(self, i: int) -> str:
        return str(self.image_dir / self.meta.filename.iloc[i])

    def search(self, query_emb: np.ndarray, k: int = 8):
        """Return (indices, cosine similarities) of the k most similar gallery items."""
        sims, idx = self.index.search(query_emb.reshape(1, -1).astype(np.float32), k)
        return idx[0], sims[0]

    def all_similarities(self, query_emb: np.ndarray) -> np.ndarray:
        """Cosine similarity of the query to EVERY gallery item (in gallery order), via FAISS."""
        sims, idx = self.index.search(query_emb.reshape(1, -1).astype(np.float32), self.index.ntotal)
        out = np.empty(self.index.ntotal, dtype=np.float32)
        out[idx[0]] = sims[0]
        return out
