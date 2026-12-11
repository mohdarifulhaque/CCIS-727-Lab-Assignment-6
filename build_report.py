"""Builds report/Lab6_ViT_PatchSize_Report.pdf from outputs/results.json, outputs/figures/*.png and analysis.md.
Run after executing the notebook:  python build_report.py"""
import json, re, os
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.lib import colors
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image, Table, TableStyle, KeepTogether
from PIL import Image as PILImage

HERE = os.path.dirname(os.path.abspath(__file__))
R = json.load(open(os.path.join(HERE, "outputs", "results.json")))
FIG = os.path.join(HERE, "outputs", "figures")
os.makedirs(os.path.join(HERE, "report"), exist_ok=True)
OUT = os.path.join(HERE, "report", "Lab6_ViT_PatchSize_Report.pdf")

ss = getSampleStyleSheet()
body = ParagraphStyle("b", parent=ss["BodyText"], fontSize=9.6, leading=13.2, spaceAfter=5)
small = ParagraphStyle("s", parent=body, fontSize=8, leading=10.5, textColor=colors.HexColor("#444444"))
h1 = ParagraphStyle("h1", parent=ss["Title"], fontSize=17, spaceAfter=4)
h2 = ParagraphStyle("h2", parent=ss["Heading2"], fontSize=12.5, spaceBefore=8, spaceAfter=4)
h3 = ParagraphStyle("h3", parent=ss["Heading3"], fontSize=10.5, spaceBefore=5, spaceAfter=3)
cap = ParagraphStyle("c", parent=small, alignment=1, spaceAfter=8)
def fx(t):
    t = str(t)
    return t.replace("²", "<super>2</super>").replace("ᵀ", "<super>T</super>").replace("√", "sqrt ")
P = lambda t, s=body: Paragraph(fx(t), s)

def img(name, width):
    p = os.path.join(FIG, name); w, h = PILImage.open(p).size
    return Image(p, width=width, height=width * h / w)

def tbl(rows, widths, header=True):
    rows = [[Paragraph(fx(c), ParagraphStyle("t", parent=small, fontSize=8, leading=9.6, textColor=colors.black)) for c in r] for r in rows]
    t = Table(rows, colWidths=widths, repeatRows=1 if header else 0)
    st = [("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#999999")), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
          ("TOPPADDING", (0, 0), (-1, -1), 2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2)]
    if header: st += [("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e8eef5"))]
    t.setStyle(TableStyle(st)); return t

def md_inline(s):
    s = s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    s = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", s)
    s = re.sub(r"`(.+?)`", r"<font face='Courier'>\1</font>", s)
    return re.sub(r"\*(.+?)\*", r"<i>\1</i>", s)

C, E = R["config"], R["environment"]
RS, CO, PB = R["results"], R["cost"], R["param_breakdown"]
r4, r8, c4, c8 = RS["4"], RS["8"], CO["4"], CO["8"]
story = [P("Lab Assignment 6: Patch Size in a Vision Transformer", h1),
         P("CCIS 727 Intro to Computer Vision · Mohd Ariful Haque · PyTorch · CIFAR-10 (32×32 RGB)",
           ParagraphStyle("sub", parent=small, alignment=1)), Spacer(1, 8)]

# ---------- 1. data/config
story.append(P("1. Data and documented configuration", h2))
opt = "compute option: 2,000 / 500 / 3 epochs" if C["compute_option"] else "full setting (compute option not used)"
story.append(P(
    f"CIFAR-10 official <b>training</b> split at native 32×32 RGB. A seeded, class-stratified split (seed {C['seed']}) takes "
    f"<b>{C['n_train']:,}</b> training and <b>{C['n_val']:,}</b> validation images ({C['n_train']//10:,} and {C['n_val']//10} per class). "
    f"The two sets are disjoint, and the indices are saved in <i>outputs/split_indices.npz/.json</i>. The official test split is never loaded. "
    f"Normalization uses per-channel mean {C['normalization']['mean']} and std {C['normalization']['std']}, computed on the training subset only. "
    f"No augmentation is used. Both runs use identical tensors and the same mini-batch order ({opt})."))
cfg_rows = [["setting", "value", "setting", "value"],
            ["optimizer", f"Adam, lr {C['lr']}, betas {tuple(C['adam_betas'])}, wd 0", "batch size / epochs", f"{C['batch_size']} / {C['epochs']}"],
            ["embedding dim / depth", f"{C['embed_dim']} / {C['depth']} blocks", "heads / MLP hidden", f"{C['heads']} / {C['mlp_dim']}"],
            ["dropout (train only)", C["dropout"], "loss", "CrossEntropyLoss on logits"],
            ["Python / PyTorch", f"{E['python']} / {E['torch']}", "torchvision / NumPy", f"{E['torchvision']} / {E['numpy']}"],
            ["hardware", f"{E['device'].upper()}: {E['gpu'] or E['cpu']}", "threads / OS", f"{E['cpu_threads']} / {E['os'][:38]}"]]
story += [tbl(cfg_rows, [1.25 * inch, 2.35 * inch, 1.25 * inch, 2.15 * inch]), Spacer(1, 6),
          img("examples_16.png", 6.9 * inch), P("Figure 1. Sixteen labeled examples from the training subset.", cap)]

# ---------- 2. model
story.append(P("2. ViT implementation, tensor shapes and attention", h2))
story.append(P(
    "Each image is cut into non-overlapping P×P patches with <font face='Courier'>unfold</font>. Every flattened patch goes through one "
    "shared <font face='Courier'>Linear(3P², 64)</font>. A learnable [CLS] token is prepended and a learnable positional embedding is added. "
    "The tokens then pass through two pre-LayerNorm encoder blocks, each computing x + MHSA(LN(x)) and then x + MLP(LN(x)) with 4 heads of 16 dimensions "
    "and a 64→128→64 GELU MLP. A final LayerNorm is applied, and the [CLS] output goes through <font face='Courier'>Linear(64, 10)</font>. The model "
    "outputs raw logits, and softmax is applied only once, inside <font face='Courier'>CrossEntropyLoss</font>. Attention is written out explicitly "
    "(no library encoder layer) and uses no mask."))
sh4, sh8 = R["shapes"]["4"], R["shapes"]["8"]
rows = [["stage", "P = 4 (N = 64, L = 65)", "P = 8 (N = 16, L = 17)"]]
for (n, s4), (_, s8) in zip(sh4, sh8):
    rows.append([n.strip(), str(tuple(s4)), str(tuple(s8))])
story += [tbl(rows, [2.6 * inch, 2.2 * inch, 2.2 * inch]),
          P("Table 1. Shapes traced from a real batch of B = 2 images. N = (32/P)² patches; L = N + 1 tokens including [CLS].", cap)]
prow = [["component", "P = 4", "P = 8"]] + [[k, f"{PB['4'][k]:,}", f"{PB['8'][k]:,}"] for k in PB["4"]]
story += [tbl(prow, [3.4 * inch, 1.4 * inch, 1.4 * inch]),
          P("Table 2. Parameters. Only the patch projection (48·64+64 vs 192·64+64) and the positional embedding (65·64 vs 17·64) change.", cap)]
story.append(P("<b>Queries, keys and values.</b> For token i, its query is compared with every key by a scaled dot product "
               "q<sub>i</sub>·k<sub>j</sub>/√d<sub>k</sub>. Softmax over j turns these scores into attention weights a<sub>ij</sub> that sum to 1. "
               "The output is the weighted sum Σ<sub>j</sub> a<sub>ij</sub> v<sub>j</sub>, so the query/key pair decides <i>where</i> to look and the "
               "values decide <i>what</i> is passed on. <b>Numerical example</b> (lecture slides 27–34): q<sub>1</sub> = [1,0,2] and keys "
               "[0,1,1], [4,4,0], [2,3,1] give scores [2,4,4]. Exact softmax weights are [0.0634, 0.4683, 0.4683] (the slides round to [0,.5,.5]). With values "
               "v<sub>1</sub> = [1,2,3], v<sub>2</sub> = [2,8,0], v<sub>3</sub> = [2,6,3], the weighted sum is "
               "0.0634·v<sub>1</sub> + 0.4683·v<sub>2</sub> + 0.4683·v<sub>3</sub> = <b>[1.937, 6.680, 1.595]</b> ([2.0, 7.0, 1.5] with the rounded weights)."))
story.append(P("<b>Position and masking.</b> Without positional embeddings, attention and the token-wise MLP are permutation-equivariant. "
               "The notebook shows that shuffling the 64 patches leaves the logits unchanged up to float error, so the model would see only a bag of patches. "
               "Adding learned positions breaks this symmetry. A causal mask belongs in autoregressive decoders, where future words must stay hidden. "
               "An image is available all at once and has no time order, so every patch, and especially [CLS], should attend to every patch. "
               "The notebook confirms that the attention matrices are dense, with rows summing to 1 over all L tokens."))

# ---------- 3. training
story.append(P("3. Training results and prediction evidence", h2))
story += [img("curves_both.png", 6.9 * inch),
          P("Figure 2. Per-epoch loss and accuracy. Training values are running averages with dropout on. "
            "Validation runs in eval mode under no_grad.", cap)]
hist_rows = [["epoch", "P=4 train loss/acc", "P=4 val loss/acc", "P=8 train loss/acc", "P=8 val loss/acc"]]
h4, h8 = r4["history"], r8["history"]
for i in range(len(h4["epoch"])):
    hist_rows.append([h4["epoch"][i], f"{h4['train_loss'][i]:.3f} / {h4['train_acc'][i]:.3f}", f"{h4['val_loss'][i]:.3f} / {h4['val_acc'][i]:.3f}",
                      f"{h8['train_loss'][i]:.3f} / {h8['train_acc'][i]:.3f}", f"{h8['val_loss'][i]:.3f} / {h8['val_acc'][i]:.3f}"])
story += [tbl(hist_rows, [0.6 * inch] + [1.6 * inch] * 4), P("Table 3. Per-epoch metrics.", cap)]
story += [KeepTogether([img("predictions_both.png", 6.9 * inch),
          P("Figure 3. The same eight fixed validation images (the first validation image of classes 0–7, chosen before training) for both models.", cap)])]
story += [KeepTogether([img("confusion_both.png", 6.4 * inch),
          P(f"Figure 4. Validation confusion matrices. Most common confusions: P=4 {', '.join(R['top_confusions']['4'])}; "
            f"P=8 {', '.join(R['top_confusions']['8'])}.", cap)])]

# ---------- 4. comparison
story.append(P("4. Controlled patch-size comparison and attention cost", h2))
A = R["agreement"]
comp = [["metric", "P = 4", "P = 8"],
        ["N = (32/P)² patch tokens / L = N+1", f"{c4['N']} / {c4['L']}", f"{c8['N']} / {c8['L']}"],
        ["L² scores per head per layer", f"{c4['L2']:,}", f"{c8['L2']:,}"],
        ["... × 4 heads × 2 layers, per image", f"{c4['attn_entries_per_image']:,}", f"{c8['attn_entries_per_image']:,}"],
        ["total parameters", f"{r4['params']:,}", f"{r8['params']:,}"],
        ["final validation accuracy", f"{r4['final_val_acc']:.4f}", f"{r8['final_val_acc']:.4f}"],
        ["final validation loss", f"{r4['final_val_loss']:.4f}", f"{r8['final_val_loss']:.4f}"],
        ["training runtime (s)", f"{r4['train_runtime_s']:.1f}", f"{r8['train_runtime_s']:.1f}"],
        ["total runtime incl. validation (s)", f"{r4['total_runtime_s']:.1f}", f"{r8['total_runtime_s']:.1f}"],
        ["measured ms per train step (batch 64)", f"{c4['ms_per_train_step']:.1f}", f"{c8['ms_per_train_step']:.1f}"],
        ["forward M MACs per image (attention-score share)", f"{c4['total_MMACs']:.2f} ({c4['attn_share']:.0%})", f"{c8['total_MMACs']:.2f} ({c8['attn_share']:.0%})"],
        ["fixed-eight images correct", sum(p == t for p, t in zip(R["fixed8"]["pred"]["4"], R["fixed8"]["true"])),
         sum(p == t for p, t in zip(R["fixed8"]["pred"]["8"], R["fixed8"]["true"]))]]
story += [tbl(comp, [3.2 * inch, 1.7 * inch, 1.7 * inch]),
          P(f"Table 4. Results summary. The two models agree on {A['pred_agreement']:.1%} of validation predictions. "
            f"{A['only_P4_correct']} images are correct only for P=4 and {A['only_P8_correct']} only for P=8.", cap)]
mac_rows = [["forward MACs per image", "P = 4", "P = 8", "ratio"]] + \
    [[k, f"{c4['macs'][k]:,}", f"{c8['macs'][k]:,}", f"{c4['macs'][k]/c8['macs'][k]:.2f}×"] for k in c4["macs"]]
story += [tbl(mac_rows, [2.9 * inch, 1.3 * inch, 1.3 * inch, 0.8 * inch]), Spacer(1, 4)]
l2r = c4["L2"] / c8["L2"]
story.append(P(
    f"<b>Why the L² ratio ({c4['L2']:,}/{c8['L2']:,} = {l2r:.1f}×) does not predict total runtime or memory.</b> The L² count covers only the "
    f"QKᵀ score matrix and the A·V product. At this width (d = 64) and short sequence length, most of the work is in parts that scale "
    f"<i>linearly</i> in L: the Q/K/V and output projections, the MLP, the LayerNorms and residual adds. The patch projection does not change at all "
    f"(N·3P² = 3,072 inputs per image for both P). Total forward compute therefore changes by {c4['total_MMACs']/c8['total_MMACs']:.1f}×, not {l2r:.1f}×. "
    f"The measured step-time ratio was {c4['ms_per_train_step']/c8['ms_per_train_step']:.1f}× and the full training-time ratio was "
    f"{r4['train_runtime_s']/r8['train_runtime_s']:.1f}×. Wall time also includes costs that do not depend on L: the backward pass and Adam updates over "
    f"~{r4['params']//1000}k parameters, data loading and batching, Python and kernel-launch overhead, and validation passes. "
    f"Memory has the same issue. Parameters and Adam states are almost equal ({r4['params']:,} vs {r8['params']:,}), and the attention matrices for a batch "
    f"are small ({c4['attn_matrix_MB_per_batch']:.2f} MB vs {c8['attn_matrix_MB_per_batch']:.2f} MB). Activations stored for backprop grow with L, "
    f"and the in-memory dataset and framework runtime are the same in both runs. So L² sets the asymptotic attention cost, but it is not the "
    f"constant-factor cost of the whole system."))

# ---------- 5. analysis
story.append(P("5. Analysis", h2))
txt = open(os.path.join(HERE, "analysis.md")).read()
wc = len(re.sub(r"[#*`]", "", txt).split())
for block in [b.strip() for b in txt.split("\n\n") if b.strip()]:
    if block.startswith("#"):
        story.append(P(md_inline(block.lstrip("# ")), h3))
    else:
        story.append(P(md_inline(block.replace("\n", " "))))
story.append(P(f"(Analysis length: {wc} words.)", small))

# ---------- 6. reproducibility
story.append(P("6. Reproducibility and sources", h2))
story.append(P("Run <font face='Courier'>pip install -r requirements.txt</font>, execute <font face='Courier'>ViT_PatchSize_Lab6.ipynb</font> "
               "(Run All), then run <font face='Courier'>python build_report.py</font>. The split indices, configuration and every metric are in "
               "<i>outputs/</i>. Seeds are fixed, so the same hardware and library versions reproduce these numbers. Other hardware may differ slightly."))
story.append(P("<b>References and adapted code.</b> Dosovitskiy et al., “An Image is Worth 16x16 Words,” ICLR 2021 (ViT architecture, [CLS], "
               "learned positions). Vaswani et al., “Attention Is All You Need,” NeurIPS 2017 (scaled dot-product and multi-head attention). Liu et al., "
               "“Swin Transformer,” ICCV 2021. Course lectures <i>VisionTransformers_Details.pdf</i> (attention worked example, pretraining, Swin) and "
               "<i>visiontransformers.pdf</i> (encoder blocks, positional encoding, windowed attention). The pre-LN block layout and 0.02 truncated-normal "
               "initialization follow the <font face='Courier'>timm</font> library's <font face='Courier'>vision_transformer.py</font> "
               "(github.com/huggingface/pytorch-image-models). The PyTorch code itself was written for this lab, and no library encoder layer was used.", small))

doc = SimpleDocTemplate(OUT, pagesize=letter, leftMargin=0.75 * inch, rightMargin=0.75 * inch, topMargin=0.7 * inch, bottomMargin=0.7 * inch,
                        title="Lab 6 - ViT patch size", author="Mohd Ariful Haque")
doc.build(story)
print("wrote", OUT, "| analysis words:", wc)
