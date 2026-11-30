# StyleSense — Viva Notes (plain-language explanations)


## Part 0 — Your key numbers (memorise these)
- **Data:** 32,565 images · 20 article types · 13 colour classes · split 22,795 / 4,885 / 4,885 (70/15/15, stratified).
- **Training:** EfficientNet-B0, 5 epochs, T4 GPU on Google Colab, whole notebook **≈30 min**.
- **Test accuracy:** article type **92.6%** (macro-F1 0.896) · colour **73.9%** (macro-F1 0.691).
- **Visual search P@10 (same type):** fine-tuned **0.908** > CLIP 0.864 > frozen 0.838. mAP@10: 0.885 / 0.823 / 0.792.
- **Type + colour P@10:** fine-tuned **0.620** vs CLIP 0.402 vs frozen 0.362. Fine-tuning helps most here.
- **Classical ML on embeddings:** RF 92.7%, LR 92.4%, KNN 92.2%, SVM 92.1%, DT 87.9% (CNN head 92.6%).
- **K-Means:** k = 30, silhouette 0.17, NMI 0.78, ARI 0.44.
- **Hardest class:** Flats (F1 0.31): 49 of 75 predicted as Heels. Hardest colours: Beige, Other, Navy Blue, Grey.
- **App:** 5,000-item gallery (250 per type), FAISS IndexFlatIP, Grad-CAM on `conv_head`, Gradio `share=True`.
- **App screen (shopper-facing, no ML jargon):** result card ("We found: Red Shirt", optional "See what caught our eye" = Grad-CAM), 8 similar items with % match (= cosine similarity × 100), Complete the look (your item + 3 pieces). Results/plots are shown from the README/report, not the app.

## Part 1 — Concepts with analogies

**CNN (Convolutional Neural Network)**
A CNN looks at an image through many small "windows" (filters) that slide across it. Early layers detect
simple things (edges, colours), later layers combine them into complex things (collars, soles, straps).
*Analogy:* reading a page letter → word → sentence → meaning.

**Transfer learning**
Start from a model already trained on a huge dataset (ImageNet, 1.2M photos) instead of from scratch.
*Analogy:* a trained chef learning a new cuisine learns it much faster than someone who has never cooked.

**Fine-tuning**
Continue training that pretrained model on *our* data (fashion images), with a small learning rate, so its
knowledge adapts to our task. We fine-tuned EfficientNet-B0 for 5 epochs.

**Multi-task heads**
One shared body (EfficientNet) + two small output layers ("heads"): one predicts article type, one predicts
colour. Loss = CE(type) + CE(colour). *Analogy:* one pair of eyes, two questions answered at once.
Cheaper than two models, and learning one task can help the other.

**Embeddings**
The 1280 numbers the network produces just before the heads — a compact "fingerprint" of the image.
Similar-looking items have similar fingerprints. We L2-normalise them (make their length 1).

**Cosine similarity**
Measures the angle between two vectors: 1 = same direction (very similar), 0 = unrelated.
For length-1 vectors, cosine similarity = dot product. *Analogy:* two arrows pointing the same way.

**kNN & FAISS**
k-Nearest-Neighbours = "find the k closest items". Comparing against every item is slow for millions of
products; **FAISS** (Facebook AI Similarity Search) is a library that does this extremely fast. We use
`IndexFlatIP` (exact inner-product search) — with normalised vectors this is cosine similarity.

**CLIP**
An OpenAI model trained on 400 million image–caption pairs to put images and text in the same space.
We used only its image encoder as a strong *general-purpose* baseline (no fashion training).

**Grad-CAM**
Explains a CNN's decision: it uses the gradients flowing into the last convolutional layer to produce a
heatmap of the image regions that most increased the predicted class score.
*Analogy:* highlighting the sentences in a textbook that led you to your answer.

**Cross-entropy loss**
Measures how "surprised" the model is by the true answer. If it gave the right class 90% probability the
loss is small (−log 0.9 ≈ 0.1); if it gave 1% the loss is big (−log 0.01 ≈ 4.6). Training minimises it.

**Overfitting**
The model memorises the training images instead of learning general patterns — great training accuracy,
worse validation accuracy. *Analogy:* memorising last year's answers instead of understanding the subject.
We fight it with pretrained weights, augmentation, dropout, weight decay, few epochs, and best-epoch selection on validation.

**Augmentation**
Randomly flipping and slightly cropping training images so the model sees "new" versions each epoch.
Teaches it that a flipped shirt is still a shirt.

**Train / validation / test split (70/15/15)**
Train = textbook (learn from it). Validation = practice tests (choose the best epoch/settings).
Test = final exam, used once at the end. **Stratified** = each split keeps the same class proportions.

**Accuracy vs F1**
Accuracy = % correct overall; it can look good even if small classes are ignored. F1 = harmonic mean of
precision and recall per class. **Macro-F1** averages F1 equally across classes, so rare classes matter too.

**Confusion matrix**
A table: rows = true class, columns = predicted class. The diagonal is correct; off-diagonal cells show
which classes get mixed up (e.g. Casual Shoes ↔ Sports Shoes, Tshirts ↔ Tops).

**Precision@K & mAP**
Precision@K = of the top K search results, the fraction that are relevant (e.g. 9 of 10 → 0.9).
Average Precision also rewards placing relevant results *higher*; mAP = mean over all queries.
We used relevance = same article type, and the stricter same type + colour.

**Supervised vs unsupervised**
Supervised = learning with labels (classification). Unsupervised = finding structure without labels
(K-Means clustering, t-SNE visualisation).

**K-Means, elbow, silhouette**
K-Means splits data into k groups by repeatedly assigning points to the nearest centre and moving centres.
*Elbow:* plot inertia (within-cluster spread) vs k; pick where improvement slows (the "elbow").
*Silhouette:* for each point, how close it is to its own cluster vs the nearest other cluster
(−1 to 1, higher = better separated). We picked k with the highest silhouette.

**t-SNE**
Squashes high-dimensional vectors (1280-D) into 2-D for plotting while keeping neighbours close.
We first reduce to 50-D with PCA for speed. Good for *looking*, not for measuring distances between far clusters.

**Why DL features + classical classifiers work**
The CNN has already turned pixels into meaningful features where classes are nearly separable, so even a
simple linear model (Logistic Regression, Linear SVM) or KNN can classify well. *Analogy:* once a
translator has turned a foreign text into English, anyone can answer questions about it.

**What is "cloud" about this project?**
All heavy compute — GPU training, embedding extraction for ~32k images × 3 models, evaluation,
clustering — ran on a cloud GPU (NVIDIA T4) in Google Colab. Data came from Kaggle via its API, and
outputs and checkpoints were saved to Google Drive (cloud storage). The trained artifacts are downloaded and served by a
lightweight app; Gradio's `share=True` publishes it through a public cloud tunnel URL. Hosting on Hugging
Face Spaces or Google Cloud Run is the next step.

## Part 2 — 28 likely viva questions (short answers)

1. **What problem does StyleSense solve?** Shoppers often can't describe an item in words. Visual search finds similar products from a photo, and Complete-the-Look suggests matching items, which raises basket size.
2. **Which dataset did you use?** Kaggle "Fashion Product Images (Small)", ~44k Myntra product images (32,565 used after cleaning) with labels in `styles.csv` (article type, colour, gender, season, usage).
3. **How did you clean the data?** Skipped malformed CSV lines, dropped rows with missing images, kept outfit-relevant article types with ≥450 images and the top-12 colours (others → "Other").
4. **Why not exactly the top-15 article types?** The top 15 include socks, briefs and perfume but no bottomwear. Complete-the-Look needs jeans, trousers and shorts, so we kept outfit-relevant types instead.
5. **Why EfficientNet-B0?** Good accuracy for its small size (~5M parameters). It trains fast on a T4 and runs on CPU in the app.
6. **Why two heads instead of two models?** Shared features cost half the compute, and colour and type learning help each other. Loss = sum of the two cross-entropies.
7. **What is mixed precision?** Doing most maths in 16-bit floats on the GPU for speed and memory, with a gradient scaler to avoid underflow.
8. **Why AdamW?** Adam with properly decoupled weight decay. It's the standard reliable optimiser for fine-tuning. We used a one-cycle learning-rate schedule with warm-up.
9. **How do you pick the best model?** We save the checkpoint with the highest mean validation accuracy (type + colour). The test set is never used for choices.
10. **What is an embedding and where do you take it from?** The 1280-D output of the global-average-pooled backbone (the penultimate layer), L2-normalised.
11. **Why L2-normalise?** So the dot product equals cosine similarity and FAISS inner-product search ranks by cosine.
12. **Why FAISS rather than a for-loop?** It's optimised C++/SIMD and scales to millions of vectors. It also offers approximate indexes (IVF, HNSW) for even more speed.
13. **How did you evaluate visual search?** Test images were queries against the train+val gallery. We measured Precision@5, Precision@10 and mAP@10, with relevance = same type, and also same type + colour.
14. **Which embedding was best and why?** The fine-tuned EfficientNet: P@10 0.908 and mAP@10 0.885 for same type, against CLIP 0.864 / 0.823 and frozen ImageNet 0.838 / 0.792. It was trained on exactly these categories and colours. CLIP comes second without any fashion training because of its huge, diverse training data.
15. **Why compare with a frozen model?** It isolates the benefit of fine-tuning: same architecture, before vs after training on fashion.
16. **Why do classical classifiers do so well on embeddings?** The CNN already made the classes almost linearly separable. Random Forest 92.7%, LR 92.4%, KNN 92.2% and SVM 92.1% all match the CNN head's 92.6%. The Decision Tree is weakest (87.9%) because single-feature splits suit 1280-D dense features poorly.
17. **How did you choose k in K-Means?** Elbow on inertia plus the highest silhouette score over k = 4…30. This gave k = 30 (silhouette 0.17). There was no sharp elbow and silhouette was still rising slowly, so it is honest to say the data has no single 'true' k. Clusters match article types well: NMI 0.78.
18. **What does the t-SNE plot show?** Fine-tuned embeddings form tight, separate islands per category. Frozen ImageNet embeddings overlap more.
19. **What is Grad-CAM showing in your app?** The regions of the image (from the last conv block, `conv_head`) that pushed the predicted article type up. It's a sanity check that the model looks at the product, not the background.
20. **How does Complete-the-Look work?** It's rule-based. It maps the item to a group, picks complementary groups, filters by same gender (or unisex), compatible usage and season, and colour harmony (neutrals match all, clashing pairs are excluded). Then it ranks by embedding similarity plus a colour bonus.
21. **How do you know the gender/occasion of an uploaded photo?** By majority vote of its 10 nearest gallery products. The user can override it in the UI.
22. **Limitations?** Studio product shots only (no full-body photos). The rules are hand-written, not learned. The gallery is 5k items. Colour labels are noisy. 224×224 squashing distorts aspect ratio.
23. **How would you learn compatibility instead of rules?** Train a siamese/triplet network on outfit or co-purchase pairs (e.g. the H&M dataset, Polyvore outfits) so compatible items end up close in a shared space.
24. **How would you deploy this for real?** Push to Hugging Face Spaces or Cloud Run (Docker). Store embeddings in a vector DB or FAISS IVF index, and put the model behind an API with autoscaling.
25. **What is "cloud" in your project?** Training and all heavy compute ran on a Google Colab cloud GPU (T4). Data was pulled from Kaggle via API, and results were stored on Google Drive. The app is shared through Gradio's cloud tunnel (public URL), and managed cloud hosting is future work.
26. **Which classes are hardest and why?** Flats (F1 0.31): 49 of 75 were predicted as Heels. It's the smallest class, and tiny side views of flats and low heels look alike. Tops ↔ Tshirts and Casual ↔ Sports shoes are the other confusions.
27. **Did your model overfit?** Slightly, at the end. Validation loss flattened after epoch 4 (0.980 → 0.982) while training accuracy kept rising to 96.8% (validation 92.4%). Stopping at 5 epochs with best-on-validation checkpointing kept it in check.
28. **Why is colour accuracy lower than type accuracy?** Shades are close (Navy vs Blue, Beige vs White), "Other" mixes many colours, and labels for multi-coloured items are inconsistent.
