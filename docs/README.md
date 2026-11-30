# StyleSense — Cloud-Based Visual Search & Complete-the-Look Recommendation for Fashion E-Commerce

StyleSense lets a shopper **upload a photo of a fashion product** and instantly get:

1. the predicted **article type** and **colour** (with confidence),
2. a **Grad-CAM heatmap** showing *where* the model looked,
3. the **top-8 visually similar products** from the catalogue (visual search),
4. **3 "Complete-the-Look" suggestions** — items from complementary categories that go with it.

**Cloud story:** all training and heavy computation (fine-tuning, embedding extraction for 3 models,
evaluation, clustering, t-SNE) runs on a **cloud GPU (NVIDIA T4) — Google Colab or Kaggle**. The lightweight app runs on
CPU locally and is exposed to the internet through a **Gradio public share link**. Deploying to
Hugging Face Spaces / Cloud Run is future work.

## Architecture

```mermaid
flowchart LR
    A[(Kaggle dataset<br/>Fashion Product Images Small<br/>44k images + styles.csv)] -->|Kaggle API| B

    subgraph CLOUD["☁️ Cloud GPU T4 — Google Colab / Kaggle notebook"]
        B[Clean + filter + stratified 70/15/15 split] --> C[Fine-tune EfficientNet-B0<br/>2 heads: type + colour]
        C --> D[Embeddings: fine-tuned / frozen / CLIP]
        D --> E[Retrieval eval P@K, mAP]
        D --> F[Classical ML: LR, KNN, SVM, DT, RF]
        D --> G[K-Means + t-SNE]
        C --> H[[stylesense_artifacts.zip<br/>weights, labels, 5k gallery<br/>embeddings + images, results, plots]]
        D --> H
    end

    H -->|Google Drive → download| I

    subgraph LOCAL["💻 Local CPU — app/app.py"]
        I[Load model + FAISS IndexFlatIP] --> J[Gradio UI]
        J --> K[Classify + Grad-CAM]
        J --> L[Top-8 similar via FAISS]
        J --> M[Rule-based Complete-the-Look]
    end

    J -->|share=True| N((🌍 Public share link))
    J -.->|future work| O[(Hugging Face Spaces / Cloud Run)]
```

## Repository layout

```
stylesense/
├── notebooks/train_kaggle.ipynb   # cloud GPU notebook (Kaggle version)
├── notebooks/train_colab.ipynb    # same, Colab version (Kaggle API + Google Drive, resumable)
├── src/
│   ├── config.py                  # paths (artifacts folder)
│   ├── model.py                   # StyleNet (EfficientNet-B0 + 2 heads), preprocessing, predict
│   ├── search.py                  # FAISS inner-product index (= cosine on L2-normalised vectors)
│   ├── explain.py                 # Grad-CAM on the last conv block (conv_head)
│   ├── complete_look.py           # rule-based outfit recommender
│   └── pipeline.py                # ties everything together
├── app/app.py                     # Gradio app (python app/app.py)
├── artifacts/                     # put the downloaded Kaggle zip here (unzipped)
├── docs/                          # README, report, viva notes
└── requirements.txt
```

## How to run

### 1. Train in the cloud (Kaggle or Google Colab, T4 GPU, ~30 min)

The results below were produced with `notebooks/train_colab.ipynb` on Google Colab (same content as the Kaggle notebook; it downloads the data via the Kaggle API and saves to Google Drive). Kaggle steps:
1. kaggle.com → **+ Create → New Notebook** → **File → Import Notebook** → choose `notebooks/train_kaggle.ipynb`.
2. Right panel → **+ Add Input** → search *fashion product images small* (by Param Aggarwal) → **+**.
3. **Session options** → Accelerator **GPU T4 x1**, Internet **On** (needs a phone-verified account).
4. **Run All**. When it prints `DONE`, download **`stylesense_artifacts.zip`** from the Output panel.

### 2. Run the app locally (CPU)
```bash
cd stylesense
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# trained model + gallery (63 MB) — from the GitHub Release, or your own cloud run:
curl -L -o stylesense_artifacts.zip https://github.com/shambhavii05/stylesense/releases/download/v1.0/stylesense_artifacts.zip
unzip stylesense_artifacts.zip -d artifacts/      # gives artifacts/model, artifacts/gallery, ...
python app/app.py                                 # prints a local URL and a public *.gradio.live link
```
`STYLESENSE_SHARE=0 python app/app.py` runs without the public link.

## Results (test set)

<!-- RESULTS:START -->
**Setup:** 44,424 rows read → **32,565 images** kept, **20 article types**, **13 colour classes**
(top-12 + Other). Split train **22,795** / val **4,885** / test **4,885**. Training: 5 epochs on a
**Tesla T4** (Google Colab). The whole notebook ran in **29.7 min**. Best checkpoint = epoch 5.

### Classification (CNN, test set)
| task | accuracy | macro-F1 |
|---|---|---|
| Article type (20 classes) | **92.6%** | 0.896 |
| Colour (13 classes) | **73.9%** | 0.691 |

### Visual search (test queries vs train+val gallery, cosine similarity)
| embedding | relevance | P@5 | P@10 | mAP@10 |
|---|---|---|---|---|
| **Fine-tuned EfficientNet-B0** | same type | **0.911** | **0.908** | **0.885** |
| CLIP ViT-B/32 (zero-shot) | same type | 0.873 | 0.864 | 0.823 |
| Frozen EfficientNet-B0 (ImageNet) | same type | 0.852 | 0.838 | 0.792 |
| **Fine-tuned EfficientNet-B0** | same type + colour | **0.631** | **0.620** | **0.548** |
| CLIP ViT-B/32 (zero-shot) | same type + colour | 0.426 | 0.402 | 0.294 |
| Frozen EfficientNet-B0 (ImageNet) | same type + colour | 0.385 | 0.362 | 0.258 |

### Classical ML on fine-tuned embeddings (article type, test set)
| model | accuracy | macro-F1 | fit time (s) |
|---|---|---|---|
| CNN head (end-to-end) | 0.926 | 0.896 | — |
| Random Forest (200 trees) | **0.927** | **0.899** | 270 |
| Logistic Regression | 0.924 | 0.896 | 41 |
| KNN (k=5) | 0.922 | 0.893 | 0.05 |
| Linear SVM | 0.921 | 0.896 | 208 |
| Decision Tree | 0.879 | 0.844 | 105 |

### Unsupervised (K-Means on fine-tuned embeddings)
| chosen k | silhouette | NMI vs article type | ARI vs article type |
|---|---|---|---|
| 30 | 0.170 | 0.778 | 0.441 |

### Hardest classes (test F1)
| class | F1 | main confusion |
|---|---|---|
| Flats | 0.31 | 49 of 75 predicted as Heels |
| Tops | 0.83 | 28 → Tshirts, 15 → Shirts |
| Formal Shoes | 0.82 | 19 → Casual Shoes |
| Casual Shoes | 0.86 | 33 → Sports Shoes |
| Colour: Beige / Other / Navy Blue / Grey | 0.45 / 0.49 / 0.57 / 0.58 | close shades and the mixed "Other" bucket |

### Figures
| | |
|---|---|
| ![](figures/training_curves.png) | ![](figures/confusion_matrix_articleType.png) |
| Training curves | Confusion matrix (article type) |
| ![](figures/retrieval_examples.png) | ![](figures/tsne_embeddings.png) |
| Visual search examples | t-SNE: frozen vs fine-tuned |
| ![](figures/kmeans_elbow_silhouette.png) | ![](figures/kmeans_cluster_samples.png) |
| Elbow + silhouette | Sample images per cluster |
<!-- RESULTS:END -->

## Screenshots

| | |
|---|---|
| ![App — prediction + Grad-CAM](screenshots/app_prediction.png) | ![App — similar items + complete the look](screenshots/app_results.png) |
| *Placeholder: prediction & Grad-CAM* | *Placeholder: visual search & Complete-the-Look* |

All plots are in `docs/figures/` (copied from `artifacts/plots/`) (training curves, confusion matrices, retrieval examples,
elbow/silhouette, cluster samples, t-SNE).

## Future work
Hugging Face Spaces / Cloud Run deployment · learned outfit-compatibility model (siamese network on
co-purchase data, e.g. H&M) · YOLO detection to crop items from full-body photos · larger datasets.
