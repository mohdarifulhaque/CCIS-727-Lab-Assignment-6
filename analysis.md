# 1. What changed when the patch size changed

With 4×4 patches the model reached **38.8%** validation accuracy (loss 1.640). With 8×8 patches it reached **36.7%** (loss 1.729). The gap is 2.2 points, or 43 of 2,000 images. The two models disagree often. They agree on only 59% of predictions: 219 images are right only for P=4 and 176 only for P=8. A paired McNemar test on those counts gives p ≈ 0.035, so the gap is probably real for this seed. It is still one run and should not be over-read. The errors moved in different directions. P=4 was clearly better on truck (+15.5 points), cat (+13) and frog (+10), but worse on airplane (−7.5) and horse (−5). Bird was nearly unsolved by both (4% and 6.5%). On the eight fixed images, P=8 actually scored 2/8 against 1/8 for P=4, so a small sample can point the wrong way. Neither model overfit, since training and validation accuracy track each other. Both are still under-trained after five epochs. Cost moved much more than accuracy. Training took 63.7 s vs 15.0 s (4.2×), while L² grew 14.6× (4,225 vs 289 scores per head per layer). The difference is explained by the MAC count. At d = 64, the Q/K/V projections and the MLP scale linearly with L and dominate the work, so total compute rises only 4.0×. Fixed costs such as the optimizer step, data handling and Python overhead do not depend on L. Parameters barely change (75k vs 81k), so model memory is almost the same.

# 2. Global attention, CNNs, and position

A convolution mixes only a small neighbourhood. Distant pixels interact only after many stacked layers, so path length grows with distance. In self-attention every token scores every other token in a single layer, giving an O(1) path and a global receptive field from the first block. The price is the quadratic L² score matrix. Attention on its own is permutation-equivariant: in the notebook, shuffling the patches without positional embeddings left the logits unchanged. The learned positional embedding is what tells the model where each patch sits, which a CNN gets for free from its grid.

# 3. Why a small, briefly trained ViT is weak

A CNN builds in locality and translation equivariance. A ViT must learn those regularities from data. The lecture stresses that ViT's results came from pre-training on JFT-300M before fine-tuning. Here the model sees 10,000 images for five epochs, with no augmentation, no pre-training and only about 75k parameters, so roughly 38% is expected. This experiment compares two ViTs under one tiny budget. It cannot show that CNNs or transformers are better in general, because that depends on data scale, training length, augmentation and model size, none of which were varied.

# 4. Swin for dense prediction

A flat ViT with coarse patches outputs one low-resolution token grid, and its attention cost grows quadratically with image size. Swin addresses this in three separate ways. **Local windows** limit attention to a fixed number of patches, making cost linear in image size and allowing small patches. **Shifted windows** in alternate layers let neighbouring windows exchange information, recovering cross-window context. **Patch merging** downsamples stage by stage into a multiscale feature pyramid, which segmentation and small-object detectors need.

# 5. A stronger experiment

Repeat both runs over several seeds (e.g., five), and train long enough for the curves to flatten, with augmentation. Then report mean ± standard deviation for accuracy and per-class accuracy. Adding P=2 and a parameter-matched small CNN would test whether the trend holds once noise is controlled.
