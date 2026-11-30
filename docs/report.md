# StyleSense: Cloud-Based Visual Search and Complete-the-Look Recommendation for Fashion E-Commerce

*AIML Lab Project — Theme: cloud-based ML & DL applications in retail / e-commerce*

## Abstract
Online fashion shoppers often know what they want visually but cannot describe it in keywords.
We present **StyleSense**, an end-to-end system that, given a product photo, (i) classifies its article
type and colour with a multi-task EfficientNet-B0 fine-tuned on a cloud GPU, (ii) retrieves visually
similar catalogue items with FAISS cosine-similarity search over learned embeddings, (iii) explains its
prediction with Grad-CAM, and (iv) recommends complementary items through a rule-based
"Complete-the-Look" engine. All training and heavy computation ran on an NVIDIA T4 cloud GPU (Google Colab, ~30 minutes); the
app is served with Gradio through a public share link. On the Fashion Product Images (Small) dataset the
model reaches **92.6%** article-type accuracy and **73.9%** colour accuracy on a held-out test
set, and fine-tuned embeddings achieve **0.908** Precision@10 for same-type retrieval, compared with
**0.838** for frozen ImageNet features and **0.864** for CLIP ViT-B/32. We also compare five
classical classifiers on the deep features and analyse the embedding space with K-Means and t-SNE.

## 1. Introduction
Visual search ("shop the look", "find similar") is now standard in large e-commerce platforms because it
shortens the path from inspiration to purchase. Complementary recommendation (what goes *with* an
item) increases basket size. Both rely on good image representations, which deep convolutional networks
learn well but which are expensive to train without GPUs. Cloud notebooks such as Google Colab provide free GPU
time, making such systems feasible for small teams. This project builds and evaluates a complete,
explainable pipeline along these lines.

## 2. Problem statement
Given an image of a single fashion product, build a system that:
1. predicts its **article type** and **base colour**;
2. returns the **top-K most visually similar products** from a catalogue;
3. suggests **3 complementary products** that form an outfit;
4. explains *why* it predicted the class;

using cloud GPU resources for training, and a lightweight CPU app for inference.

## 3. Related work
- **Fashion recognition and retrieval:** DeepFashion (Liu et al., 2016) introduced large-scale clothing
  attribute and retrieval benchmarks; Street2Shop (Kiapour et al., 2015) matched street photos to shop images.
  Pinterest's visual search (Jing et al., 2015) showed CNN embeddings plus nearest-neighbour search at production scale.
- **Backbones:** EfficientNet (Tan & Le, 2019) scales depth, width and resolution jointly for strong accuracy per FLOP.
  CLIP (Radford et al., 2021) learns transferable image features from 400M image–text pairs.
- **Similarity search:** FAISS (Johnson et al., 2019) provides efficient exact and approximate nearest-neighbour search.
- **Outfit compatibility:** Han et al. (2017) modelled outfits with Bi-LSTMs on Polyvore; Vasileva et al. (2018)
  learned type-aware compatibility embeddings. Our rule-based engine is a transparent baseline for these.
- **Explainability:** Grad-CAM (Selvaraju et al., 2017) produces class-discriminative heatmaps from CNN gradients.
- **Visualisation:** t-SNE (van der Maaten & Hinton, 2008).

## 4. Dataset
**Fashion Product Images (Small)** (Kaggle: `paramaggarwal/fashion-product-images-small`): ~44k product
photos (≈60×80 px) from Myntra with `styles.csv` metadata: gender, masterCategory, subCategory,
articleType, baseColour, season, year, usage, productDisplayName.

**Pre-processing.**
- Malformed CSV lines skipped (`on_bad_lines='skip'`); rows without an image file dropped.
- Article types: we kept outfit-relevant types with ≥450 images (max 20). The plain top-15 contains
  innerwear and cosmetics but *no bottomwear*, which would make Complete-the-Look impossible.
  Innerwear/cosmetics were excluded.
- Colours: top-12 base colours kept, the rest mapped to "Other".
- Stratified (by article type) 70/15/15 train/val/test split, seed 42.

<!-- DATASET:START -->
| | value |
|---|---|
| rows read (bad lines skipped) | 44,424 |
| images used (20 types, with image) | 32,565 |
| train / val / test | 22,795 / 4,885 / 4,885 |
| article types (20) | Backpacks, Belts, Casual Shoes, Flats, Flip Flops, Formal Shoes, Handbags, Heels, Jeans, Kurtas, Sandals, Shirts, Shorts, Sports Shoes, Sunglasses, Tops, Trousers, Tshirts, Wallets, Watches |
| colour classes (13) | Beige, Black, Blue, Brown, Green, Grey, Navy Blue, Pink, Purple, Red, White, Yellow, Other |
| largest / smallest class | Tshirts ≈ 7,070 / Flats ≈ 500 |
| app gallery | 5,000 images, 250 per article type |
<!-- DATASET:END -->

Figures: `plots/eda_class_counts.png`, `plots/eda_meta_counts.png`, `plots/eda_sample_grid.png`.

## 5. Methodology

### 5.1 Deep learning: multi-task EfficientNet-B0
- ImageNet-pretrained EfficientNet-B0 (timm), global-average-pooled 1280-D features → dropout(0.2) →
  two linear heads (article type, colour).
- Loss: L = CE(type) + CE(colour).
- Input 224×224, ImageNet normalisation. Augmentation: random resized crop (scale 0.85–1.0) + horizontal flip.
- AdamW (lr 5e-4, wd 1e-4), one-cycle schedule with 15% warm-up, batch 64, 5 epochs, mixed precision (FP16) on a T4.
- Model selection: best mean validation accuracy over the two heads.

### 5.2 Embeddings and retrieval
L2-normalised penultimate-layer embeddings from three encoders:
(i) the fine-tuned model, (ii) frozen ImageNet EfficientNet-B0, (iii) CLIP ViT-B/32 image encoder.
Test images are queries against the train+val gallery and are ranked by cosine similarity.
Metrics: Precision@5, Precision@10, mAP@10 (AP normalised by min(R, 10), where R is the number of relevant
gallery items), with relevance = same article type, or same article type + colour.
In the app, a balanced 5,000-image gallery is indexed with **FAISS `IndexFlatIP`**: inner product on unit
vectors = cosine similarity.

### 5.3 Classical machine learning on deep features
On the fine-tuned training embeddings we fit Logistic Regression, KNN (k=5), Linear SVM, Decision Tree
and Random Forest (scikit-learn) to predict article type, and compare them with the end-to-end CNN head
on the same test set.

### 5.4 Unsupervised learning
K-Means on fine-tuned embeddings, with k ∈ {4, 6, …, 30} chosen by the elbow (inertia) and the highest
silhouette score on an 8k subsample. Clusters are compared with true article types via NMI/ARI.
t-SNE (after PCA to 50-D) on a 5k subsample visualises frozen vs fine-tuned embeddings.

### 5.5 Explainability
Grad-CAM (pytorch-grad-cam) on the last convolutional block (`conv_head`) for the predicted article type.

### 5.6 Complete-the-Look (rule-based)
1. Map the article type to an outfit group: Topwear, Bottomwear, Dress, Footwear, Bags, Accessories.
2. Complementary groups: Topwear → Bottomwear + Footwear (+ Accessories); Bottomwear → Topwear + Footwear;
   Dress → Footwear + Bags; Footwear → Topwear + Bottomwear; and so on.
3. Context (gender, usage, season) for an uploaded image is inferred by majority vote of its 10 nearest
   gallery neighbours (user-overridable). Candidates must match gender (or be Unisex), compatible usage
   and compatible season. Season and then usage are relaxed if no candidate survives.
4. Colour harmony: neutrals (black, white, grey, navy, beige, brown, …) match anything (+0.10). Blue
   bottomwear is treated as neutral (denim), whether it is the query or the candidate. Clashing pairs
   (e.g. red–pink, red–orange, orange–purple) are excluded. Any other pair of strong colours, including
   the same strong colour twice (e.g. red shirt + red shorts), gets −0.05.
5. Rank by cosine similarity + colour bonus; pick round-robin across target groups for variety.

### 5.7 System and cloud architecture
Cloud notebook on a T4 GPU in Google Colab (an equivalent Kaggle notebook is included as an alternative but was not used for the results). The dataset is pulled with the Kaggle API using Colab Secrets, and outputs and per-epoch checkpoints are written to Google Drive so the run survives disconnects → `stylesense_artifacts.zip` (weights, label maps, gallery embeddings,
images, results) → local CPU Gradio app (`python app/app.py`) → public `*.gradio.live` link (`share=True`).
See the mermaid diagram in `README.md`.

### 5.8 User interface
The Gradio app is designed as a shopper-facing e-commerce page, so it uses plain shop language and shows
no model names, metrics or technical terms. The shopper uploads a photo (or picks one of seven test images
the model never saw) and sees a result card: their photo and a plain title such as "Red Shirt", with
simple tags (item, colour, outfit group). The "Other" colour bucket is never shown; the best real colour
is used instead. The explainability heatmap (Grad-CAM) sits behind an optional "See what caught our eye"
link. Below come eight "Similar items" cards (image, product name, item · colour, % match, where % match =
cosine similarity × 100). Then a "Complete the look" row shows the uploaded item plus three matching pieces,
each tagged with group, occasion and season. Gender, occasion and season are filled in automatically and
can be changed under "Outfit options". Product images (60×80 px originals) are shown at most 180 px tall so
they stay sharp. Model results are reported in this document, not in the app.

## 6. Results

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

Figures: training curves (`training_curves.png`), confusion matrices (`confusion_matrix_articleType.png`,
`confusion_matrix_colour.png`), retrieval examples (`retrieval_examples.png`), elbow/silhouette
(`kmeans_elbow_silhouette.png`), cluster samples (`kmeans_cluster_samples.png`), t-SNE (`tsne_embeddings.png`).

## 7. Discussion
<!-- DISCUSSION:START -->
- **Fine-tuning clearly pays off.** Compared with the same network frozen at ImageNet weights, fine-tuning
  raised same-type P@10 from 0.838 to 0.908 and mAP@10 from 0.792 to 0.885. The gain is much larger for the
  stricter type + colour relevance (P@10 0.362 → 0.620), because the colour head forces colour into the
  embedding. The t-SNE plot shows the same thing: fine-tuned categories form tight, separate islands.
- **CLIP is a strong zero-shot baseline.** With no fashion training it beats frozen ImageNet features
  (P@10 0.864 vs 0.838), thanks to its 400M image–text pairs. It is still behind the task-specific
  fine-tuned model, especially on colour-aware retrieval (0.402 vs 0.620).
- **Deep features make classical ML easy.** On the 1280-D fine-tuned embeddings, Random Forest (0.927),
  Logistic Regression (0.924), KNN (0.922) and Linear SVM (0.921) all match the end-to-end CNN head (0.926)
  within about half a percentage point. That means the classes are almost linearly separable in the
  embedding space. KNN needs no training at all (0.05 s fit), which is exactly what visual search relies on.
  The single Decision Tree is the weakest (0.879): axis-aligned splits on single features suit dense
  1280-D features poorly, and a forest of 200 trees fixes this.
- **Errors are between genuinely similar classes.** Flats are the worst class (F1 0.31; 49 of 75 predicted
  as Heels). Flats is also the smallest class (500 images), and its low-resolution side views resemble heels.
  Tops ↔ Tshirts ↔ Shirts and Casual ↔ Sports ↔ Formal shoes are the other confusions, and these labels
  are also ambiguous for humans.
- **Colour is harder than type** (73.9% vs 92.6%). Shades like Navy Blue vs Blue, Grey vs Black and Beige
  vs White/Brown are close. "Other" mixes many colours. The dataset labels the dominant colour of
  multi-coloured items in an inconsistent way.
- **Training behaviour.** Validation accuracy rose every epoch (type 0.863 → 0.924), but validation loss
  flattened after epoch 4 (0.980 → 0.982) while training accuracy kept climbing (96.8%). That is the start
  of overfitting, so 5 epochs was a sensible stopping point.
- **Clustering finds categories without labels.** K-Means clusters agree strongly with the true article
  types (NMI 0.78). Clusters mostly merge look-alike classes (Shorts + Trousers, Flip Flops + Sandals,
  Heels + Flats) or split the huge Tshirts class into several style/colour groups. That is why ARI (0.44) is
  lower than NMI. The silhouette score kept rising up to the largest k tried (30) and there was no sharp
  elbow, which is typical for real data with no clear-cut cluster count. Silhouette is already about 0.16
  from k ≈ 18, close to the 20 true classes. A wider k search is a cheap extension.
- **Complete-the-Look** produced sensible outfits in manual tests. A red shirt got beige trousers, white
  flip-flops and a brown belt. Black heels got a black top, black jeans and sunglasses. Rules alone cannot
  judge style, though: a green kurta was paired with green trousers. This motivates a learned compatibility model.
<!-- DISCUSSION:END -->

## 8. Conclusion
StyleSense shows that a compact CNN fine-tuned for a few minutes on a free cloud GPU gives strong
classification, a high-quality embedding space for visual search, and features on which even classical
classifiers and clustering work well. Combined with FAISS, Grad-CAM and a transparent rule-based outfit
engine, it forms a complete, explainable e-commerce prototype accessible through a public link.

## 9. Limitations
- Trained on clean studio product shots; full-body or street photos with several items are out of distribution.
- Complete-the-Look uses hand-written rules, not learned compatibility; colour rules are simplistic.
- Gender/usage/season of uploads are inferred from neighbours and can be wrong.
- Dresses (~460 images) fell just below the 450-per-type threshold after cleaning, so the Dress → Footwear + Bags rule exists but is not exercised by the current model. Flats are frequently mistaken for Heels.
- Small low-resolution images (60×80) upscaled and squashed to 224×224; colour labels are noisy (e.g. Navy vs Blue).
- The gallery in the app is a 5k subset; exact (flat) search would need approximate indexes at millions of items.

## 10. Future work
- **Deployment:** Hugging Face Spaces (Gradio) or Google Cloud Run (Docker) for a permanent URL and autoscaling.
- **Learned compatibility:** siamese/triplet network trained on co-purchase or outfit data (e.g. the H&M
  Personalized Fashion Recommendations dataset, Polyvore Outfits).
- **Detection:** YOLO to detect and crop individual garments from full-body photos before search.
- **Larger data and models:** the full-resolution dataset, DeepFashion, larger backbones, and text+image search via CLIP.

## References
1. Tan, M., Le, Q. *EfficientNet: Rethinking Model Scaling for CNNs.* ICML 2019.
2. Radford, A. et al. *Learning Transferable Visual Models From Natural Language Supervision (CLIP).* ICML 2021.
3. Johnson, J., Douze, M., Jégou, H. *Billion-scale similarity search with GPUs (FAISS).* IEEE TBD 2019.
4. Selvaraju, R. et al. *Grad-CAM: Visual Explanations from Deep Networks.* ICCV 2017.
5. Liu, Z. et al. *DeepFashion: Powering Robust Clothes Recognition and Retrieval.* CVPR 2016.
6. Kiapour, M. H. et al. *Where to Buy It: Matching Street Clothing Photos in Online Shops.* ICCV 2015.
7. Jing, Y. et al. *Visual Search at Pinterest.* KDD 2015.
8. Han, X. et al. *Learning Fashion Compatibility with Bidirectional LSTMs.* ACM MM 2017.
9. Vasileva, M. et al. *Learning Type-Aware Embeddings for Fashion Compatibility.* ECCV 2018.
10. van der Maaten, L., Hinton, G. *Visualizing Data using t-SNE.* JMLR 2008.
11. Aggarwal, P. *Fashion Product Images (Small)*, Kaggle dataset.
