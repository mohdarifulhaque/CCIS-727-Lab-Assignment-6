# Lab Assignment 6: Patch Size in a Vision Transformer

This lab builds a small Vision Transformer (ViT) from scratch in PyTorch and trains it on a reproducible, stratified CIFAR-10 subset at native 32×32 RGB. The model is trained once with **4×4 patches** and once with **8×8 patches**. Data, seed, batch order, width, depth, heads, MLP width, optimizer, batch size and epochs are identical in both runs. The lab then compares accuracy, errors, runtime and attention cost.

## Contents
| File | Purpose |
|---|---|
| `ViT_PatchSize_Lab6.ipynb` | **Executed notebook with outputs.** Contains the config record, the stratified split, 16 labeled examples, the ViT code, tensor-shape traces, the attention worked example, both training runs, learning curves, the eight fixed validation predictions, confusion matrices, attention-cost calculations and the results table. |
| `report/Lab6_ViT_PatchSize_Report.pdf` | Written report with figures, tables and the 400–600-word analysis. |
| `analysis.md` | Analysis text used in the PDF. |
| `build_report.py` | Rebuilds the PDF from `outputs/` and `analysis.md`. |
| `outputs/split_indices.npz`, `outputs/split_indices.json` | Saved training and validation indices into the official CIFAR-10 training split. |
| `outputs/results.json` | Config, environment, per-epoch metrics, runtimes, parameter breakdown, shapes, attention-cost numbers and fixed-eight predictions. |
| `outputs/comparison_table.csv` | Compact results table. |
| `outputs/figures/*.png` | All figures produced by the notebook. |

**Headline result:** validation accuracy was 38.8% for 4×4 patches and 36.7% for 8×8 patches. Training was 4.2× slower with 4×4 patches, even though L² is 14.6× larger.

## Setup and run
```bash
cd Assignment6
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute --inplace ViT_PatchSize_Lab6.ipynb   # or open it in Jupyter and Run All
python build_report.py                                                         # rebuilds report/Lab6_ViT_PatchSize_Report.pdf
```
- On the first run, torchvision downloads CIFAR-10 (~170 MB) into `data/`. That folder is git-ignored and is not submitted. To use an existing copy, set `CIFAR_DIR=/path/to/folder` (the folder that contains `cifar-10-batches-py/`).
- Only the official **training** split is loaded. The official test split is never used.
- The notebook runs on CUDA if available and on CPU otherwise. The submitted run used **CPU only** (Intel Xeon @ 2.30 GHz, 2 threads, Linux, Python 3.13, PyTorch 2.15). Training took 63.7 s for P=4 and 15.0 s for P=8, and the whole notebook took about 2.5 minutes. Exact hardware and runtimes are recorded in the first cell and in `outputs/results.json`.
- For slow hardware, set `USE_COMPUTE_OPTION = True` in the first code cell. This uses 2,000 training images, 500 validation images and 3 epochs for both runs. The choice is recorded in the config.
- Seeds are fixed (seed 42 for the split, the model initialization and the batch order). Re-running on the same hardware and library versions reproduces the logged numbers. Other hardware or versions may differ slightly.

## Configuration (both runs)
Patches 4×4 (run A) and 8×8 (run B), shared linear patch projection, embedding dimension 64, learnable class token, learnable positional embeddings, 2 pre-LayerNorm encoder blocks with residual connections, 4 heads, MLP hidden size 128 (GELU), dropout 0.1 (training only), linear head with 10 logits, `nn.CrossEntropyLoss` on raw logits, Adam (lr 3e-4, default betas, no weight decay), batch size 64, 5 epochs, no augmentation. Normalization uses the per-channel mean and std of the training subset.

## Sources for adapted code
- Dosovitskiy et al., *An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale*, ICLR 2021: ViT design (patch tokens, `[CLS]`, learned positional embeddings).
- Vaswani et al., *Attention Is All You Need*, NeurIPS 2017: scaled dot-product and multi-head attention.
- `timm` `vision_transformer.py` (https://github.com/huggingface/pytorch-image-models): the pre-LN block layout and truncated-normal (std 0.02) initialization follow this file. The code here was rewritten for this small configuration, and attention is implemented explicitly rather than with a library encoder layer.
- Course lectures `VisionTransformers_Details.pdf` (the attention worked example is reproduced in Section 5 of the notebook) and `visiontransformers.pdf`.
