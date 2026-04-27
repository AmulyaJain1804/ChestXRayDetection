import kagglehub
paultimothymooney_chest_xray_pneumonia_path = kagglehub.dataset_download('paultimothymooney/chest-xray-pneumonia')

print('Data source import complete.')

# ─────────────────────────────────────────────────────────────────────────────
# 0.  Imports & device
# ─────────────────────────────────────────────────────────────────────────────
import os, random, math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, WeightedRandomSampler
from sklearn.metrics import (
    classification_report, confusion_matrix, accuracy_score,
    roc_auc_score, roc_curve, precision_recall_curve,
    average_precision_score, f1_score, precision_score, recall_score
)
import cv2
import seaborn as sns
import matplotlib
matplotlib.use("Agg")          # headless – remove if running in a notebook
import matplotlib.pyplot as plt
from tqdm import tqdm
import pandas as pd

SEED = 42
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

set_seed(SEED)
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

# ─────────────────────────────────────────────────────────────────────────────
# 1.  Paths — edit these for your environment
# ─────────────────────────────────────────────────────────────────────────────
# Kaggle paths (default):
# Kaggle dataset path — chest-xray-pneumonia
TRAIN_DIR = "/kaggle/input/datasets/paultimothymooney/chest-xray-pneumonia/chest_xray/train"
VAL_DIR   = "/kaggle/input/datasets/paultimothymooney/chest-xray-pneumonia/chest_xray/val"
TEST_DIR  = "/kaggle/input/datasets/paultimothymooney/chest-xray-pneumonia/chest_xray/test"

# ─────────────────────────────────────────────────────────────────────────────
# 2.  Hyper-parameters  (Table 1 of report)
# ─────────────────────────────────────────────────────────────────────────────
IMG_SIZE   = 224
PATCH_SIZE = 16
D_MODEL    = 128
N_HEADS    = 4
D_FF       = 256
N_LAYERS   = 3
DROPOUT    = 0.1
BATCH_SIZE = 32
LR         = 1e-4
WEIGHT_DECAY = 1e-4
EPOCHS     = 50
MIN_EPOCHS = 30   # early-stopping not active before this epoch
PATIENCE   = 5

# ─────────────────────────────────────────────────────────────────────────────
# 3.  Data transforms  (report §3.1.1)
#     • Grayscale  • 224×224  • flip + rotation  • mean=0.5 std=0.25
# ─────────────────────────────────────────────────────────────────────────────
train_transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(degrees=8),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5], std=[0.25]),
])

test_transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5], std=[0.25]),
])

train_dataset = torchvision.datasets.ImageFolder(TRAIN_DIR, transform=train_transform)
val_dataset   = torchvision.datasets.ImageFolder(VAL_DIR,   transform=test_transform)
test_dataset  = torchvision.datasets.ImageFolder(TEST_DIR,  transform=test_transform)

# Weighted sampler for class imbalance
class_counts   = np.bincount(train_dataset.targets)
class_weights  = 1.0 / class_counts
sample_weights = [class_weights[t] for t in train_dataset.targets]
sampler        = WeightedRandomSampler(sample_weights, len(sample_weights), replacement=True)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, sampler=sampler,  num_workers=2, pin_memory=True)
val_loader   = DataLoader(val_dataset,   batch_size=BATCH_SIZE, shuffle=False,    num_workers=2, pin_memory=True)
test_loader  = DataLoader(test_dataset,  batch_size=BATCH_SIZE, shuffle=False,    num_workers=2, pin_memory=True)

print(f"Classes : {train_dataset.classes}")
print(f"Train={len(train_dataset)} | Val={len(val_dataset)} | Test={len(test_dataset)}")
print(f"Class counts (train): {class_counts}")

# ─────────────────────────────────────────────────────────────────────────────
# 4.  Architecture building blocks
# ─────────────────────────────────────────────────────────────────────────────

# ── 4a. Patch Embedding ──────────────────────────────────────────────────────
class PatchEmbedding(nn.Module):
    """Conv2d with kernel=patch_size splits image into non-overlapping patches."""
    def __init__(self, img_size=224, patch_size=16, in_channels=1, d_model=128):
        super().__init__()
        self.n_patches = (img_size // patch_size) ** 2
        self.proj = nn.Conv2d(in_channels, d_model,
                              kernel_size=patch_size, stride=patch_size)

    def forward(self, x):
        x = self.proj(x)        # (B, d_model, G, G)
        x = x.flatten(2)        # (B, d_model, N)
        x = x.transpose(1, 2)  # (B, N, d_model)
        return x

# ── 4b. Rotary Positional Encoding (RoPE)  §3.2.2 ────────────────────────────
class RotaryPositionalEncoding(nn.Module):
    """
    Applies RoPE to Q and K inside each attention head.
    Equations from Su et al. 2021 (arXiv:2104.09864).
    """
    def __init__(self, head_dim, max_len=512):
        super().__init__()
        assert head_dim % 2 == 0, "head_dim must be even for RoPE"
        theta = 1.0 / (10000 ** (torch.arange(0, head_dim, 2).float() / head_dim))
        pos   = torch.arange(max_len).float()
        sincos = torch.einsum("i,j->ij", pos, theta)        # (max_len, head_dim//2)
        self.register_buffer("sin", sincos.sin())           # (max_len, head_dim//2)
        self.register_buffer("cos", sincos.cos())

    def _rotate_half(self, x):
        x1, x2 = x[..., ::2], x[..., 1::2]
        return torch.stack([-x2, x1], dim=-1).flatten(-2)

    def forward(self, x):
        """x: (B, seq_len, n_heads, head_dim)"""
        seq_len = x.shape[1]
        sin = self.sin[:seq_len].unsqueeze(0).unsqueeze(2)  # (1, seq_len, 1, hd//2)
        cos = self.cos[:seq_len].unsqueeze(0).unsqueeze(2)
        # interleave sin/cos across full head_dim
        sin_full = torch.repeat_interleave(sin, 2, dim=-1)
        cos_full = torch.repeat_interleave(cos, 2, dim=-1)
        return x * cos_full + self._rotate_half(x) * sin_full

# ── 4c. Sinusoidal PE (ablation) ─────────────────────────────────────────────
class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=512, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))  # (1, max_len, d_model)

    def forward(self, x):
        return self.dropout(x + self.pe[:, :x.size(1)])

# ── 4d. Learned PE (ablation) ────────────────────────────────────────────────
class LearnedPositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=512, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.pe = nn.Embedding(max_len, d_model)

    def forward(self, x):
        pos = torch.arange(x.size(1), device=x.device)
        return self.dropout(x + self.pe(pos).unsqueeze(0))

# ── 4e. Depthwise-Separable Hybrid Conv Block  §3.2.4 ────────────────────────
class HybridConvBlock(nn.Module):
    """
    Inserted after patch embedding: 3×3 depthwise conv → 1×1 pointwise conv → BN.
    Operates on the 2-D feature map (reshapes sequence back to grid).
    """
    def __init__(self, d_model, grid_size):
        super().__init__()
        self.grid = grid_size
        # depthwise
        self.dw_conv = nn.Conv2d(d_model, d_model, kernel_size=3, padding=1,
                                 groups=d_model, bias=False)
        # pointwise
        self.pw_conv = nn.Conv2d(d_model, d_model, kernel_size=1, bias=False)
        self.bn      = nn.BatchNorm2d(d_model)
        self.act     = nn.GELU()

    def forward(self, x):
        """x: (B, N, d_model)"""
        B, N, D = x.shape
        G = self.grid
        h = x.transpose(1, 2).view(B, D, G, G)   # (B, D, G, G)
        h = self.act(self.bn(self.pw_conv(self.dw_conv(h))))
        h = h.flatten(2).transpose(1, 2)          # (B, N, D)
        return x + h                              # residual

# ── 4f. GatedFFN (SwiGLU-style)  §3.2.3 ─────────────────────────────────────
class GatedFFN(nn.Module):
    def __init__(self, d_model, d_ff):
        super().__init__()
        self.fc1  = nn.Linear(d_model, d_ff)
        self.fc2  = nn.Linear(d_model, d_ff)   # gate
        self.proj = nn.Linear(d_ff, d_model)

    def forward(self, x):
        return self.proj(F.silu(self.fc1(x)) * self.fc2(x))

# ── 4g. Standard FFN (ablation: Vanilla FFN) ─────────────────────────────────
class StandardFFN(nn.Module):
    def __init__(self, d_model, d_ff):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_ff), nn.GELU(),
            nn.Linear(d_ff, d_model)
        )

    def forward(self, x):
        return self.net(x)

# ── 4h. Linear Attention (ablation)  Katharopoulos et al. 2020 ───────────────
class LinearAttention(nn.Module):
    """O(N) linear attention via ELU+1 kernel feature maps."""
    def __init__(self, d_model, n_heads):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads  = n_heads
        self.head_dim = d_model // n_heads
        self.qkv  = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)

    def _kernel(self, x):
        return F.elu(x) + 1.0          # positive kernel feature map

    def forward(self, x):
        B, N, D = x.shape
        H, HD   = self.n_heads, self.head_dim
        qkv = self.qkv(x).reshape(B, N, 3, H, HD).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]  # (B, H, N, HD)
        q, k = self._kernel(q), self._kernel(k)
        # Linear attention: Z^{-1} (Q (K^T V))
        kv   = torch.einsum("bhnd,bhnm->bhdm", k, v)   # (B, H, HD, HD)
        qkv_out = torch.einsum("bhnd,bhdm->bhnm", q, kv)  # (B, H, N, HD)
        z   = 1.0 / (torch.einsum("bhnd,bhd->bhn", q,
                      k.sum(dim=2)).clamp(min=1e-6)).unsqueeze(-1)
        out = (qkv_out * z).transpose(1, 2).contiguous().reshape(B, N, D)
        return self.proj(out), None  # match MHA return signature

# ── 4i. DropPath ─────────────────────────────────────────────────────────────
class DropPath(nn.Module):
    def __init__(self, drop_prob=0.0):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep = 1 - self.drop_prob
        # shape: (batch, 1, 1) so it drops entire samples, not tokens
        shape = (x.shape[0], 1, 1)
        mask  = torch.empty(shape, device=x.device).bernoulli_(keep).div_(keep)
        return x * mask

# ── 4j. Transformer Encoder Layer ────────────────────────────────────────────
class EncoderLayer(nn.Module):
    def __init__(self, d_model, n_heads, d_ff,
                 attention_type="vanilla",
                 ffn_type="gated",
                 drop_path=0.1,
                 rope=None):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.rope  = rope
        self.n_heads  = n_heads
        self.head_dim = d_model // n_heads
        self.attention_type = attention_type

        if attention_type == "linear":
            self.attn = LinearAttention(d_model, n_heads)
        else:
            self.attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)

        if ffn_type == "gated":
            self.ffn = GatedFFN(d_model, d_ff)
        else:
            self.ffn = StandardFFN(d_model, d_ff)

        self.dp1  = DropPath(drop_path)
        self.dp2  = DropPath(drop_path)
        # Layer scale: use 1.0 init (NOT 1e-4) — tiny datasets like this one
        # (5K images) cannot recover from 1e-4 scale which suppresses all
        # gradients for the first ~20 epochs, forcing the model to predict
        # the majority class and causing artificially high recall / poor F1.
        self.ls1  = nn.Parameter(torch.ones(d_model))
        self.ls2  = nn.Parameter(torch.ones(d_model))

    def _apply_rope(self, t):
        """t: (B, N, D) → (B, N, n_heads, head_dim) → apply RoPE → (B, N, D)"""
        B, N, D = t.shape
        t = t.view(B, N, self.n_heads, self.head_dim)
        t = self.rope(t)
        return t.view(B, N, D)

    def forward(self, x):
        normed = self.norm1(x)
        if self.attention_type == "linear":
            attn_out, _ = self.attn(normed)
        else:
            q = k = normed
            if self.rope is not None:
                q = self._apply_rope(q)
                k = self._apply_rope(k)
            attn_out, _ = self.attn(q, k, normed)
        x = x + self.dp1(self.ls1 * attn_out)
        x = x + self.dp2(self.ls2 * self.ffn(self.norm2(x)))
        return x

# ── 4k. Full Model ────────────────────────────────────────────────────────────
class XRayTransformerClassifier(nn.Module):
    def __init__(self,
                 img_size    = IMG_SIZE,
                 patch_size  = PATCH_SIZE,
                 in_channels = 1,           # grayscale
                 n_classes   = 2,
                 d_model     = D_MODEL,
                 n_heads     = N_HEADS,
                 d_ff        = D_FF,
                 n_layers    = N_LAYERS,
                 dropout     = DROPOUT,
                 pos_encoding    = "rope",      # "rope"|"sinusoidal"|"learned"
                 attention_type  = "vanilla",   # "vanilla"|"linear"
                 ffn_type        = "gated",     # "gated"|"standard"
                 use_hybrid_block = True):
        super().__init__()
        grid    = img_size // patch_size
        seq_len = grid * grid
        max_len = seq_len + 1    # +1 for CLS token

        self.patch_embed = PatchEmbedding(img_size, patch_size, in_channels, d_model)
        self.cls_token   = nn.Parameter(torch.zeros(1, 1, d_model))

        # Positional encoding
        self.pos_encoding_type = pos_encoding
        head_dim = d_model // n_heads
        rope_module = None
        if pos_encoding == "rope":
            rope_module   = RotaryPositionalEncoding(head_dim, max_len)
            self.pos_drop = nn.Dropout(dropout)
        elif pos_encoding == "sinusoidal":
            self.pos_enc  = SinusoidalPositionalEncoding(d_model, max_len, dropout)
        elif pos_encoding == "learned":
            self.pos_enc  = LearnedPositionalEncoding(d_model, max_len, dropout)
        else:
            raise ValueError(f"Unknown pos_encoding: {pos_encoding}")

        # Optional hybrid conv block (report §3.2.4)
        self.use_hybrid = use_hybrid_block
        if use_hybrid_block:
            self.hybrid = HybridConvBlock(d_model, grid)

        # Transformer encoder
        self.layers = nn.ModuleList([
            EncoderLayer(d_model, n_heads, d_ff,
                         attention_type=attention_type,
                         ffn_type=ffn_type,
                         drop_path=0.1,
                         rope=rope_module)
            for _ in range(n_layers)
        ])

        self.norm = nn.LayerNorm(d_model)

        # Classification head
        self.classifier = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, n_classes),
        )
        self._init_weights()

    def _init_weights(self):
        nn.init.trunc_normal_(self.cls_token, std=0.02)

    def forward(self, x):
        B = x.shape[0]
        x = self.patch_embed(x)                        # (B, N, d_model)

        # Prepend CLS token
        cls = self.cls_token.expand(B, -1, -1)
        x   = torch.cat([cls, x], dim=1)               # (B, N+1, d_model)

        # Positional encoding
        if self.pos_encoding_type == "rope":
            x = self.pos_drop(x)                       # RoPE applied inside attention
        else:
            x = self.pos_enc(x)

        # Hybrid conv block (operates on patch tokens only, excluding CLS)
        if self.use_hybrid:
            x_cls, x_patches = x[:, :1], x[:, 1:]
            x_patches = self.hybrid(x_patches)
            x = torch.cat([x_cls, x_patches], dim=1)

        # Transformer layers
        for layer in self.layers:
            x = layer(x)

        x = self.norm(x)
        return self.classifier(x[:, 0])               # CLS token

# ─────────────────────────────────────────────────────────────────────────────
# 5.  Training utilities
# ─────────────────────────────────────────────────────────────────────────────

class EarlyStopping:
    def __init__(self, patience=5, min_delta=0.0):
        self.patience   = patience
        self.min_delta  = min_delta
        self.counter    = 0
        self.best_score = None
        self.early_stop = False

    def __call__(self, val_metric):
        if self.best_score is None:
            self.best_score = val_metric
        elif val_metric < self.best_score + self.min_delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = val_metric
            self.counter    = 0


def run_epoch(model, loader, criterion, optimizer=None, threshold=0.5):
    """
    Single train or eval pass.
    threshold: decision boundary for positive class (PNEUMONIA).
               Default 0.5 — but tune with find_best_threshold() on val set
               to improve F1 without changing the model.
    Returns (loss, acc, f1, auc, prec, rec, labels, preds, probs)
    """
    is_train = optimizer is not None
    model.train() if is_train else model.eval()

    all_labels, all_preds, all_probs = [], [], []
    total_loss, total_n = 0.0, 0

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        if is_train:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(is_train):
            logits = model(images)
            loss   = criterion(logits, labels)

        if is_train:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        probs = F.softmax(logits, dim=1)[:, 1].detach().cpu().numpy()
        # Apply threshold instead of hard argmax
        preds = (probs >= threshold).astype(int)
        total_loss += loss.item() * labels.size(0)
        total_n    += labels.size(0)
        all_labels.extend(labels.cpu().numpy().tolist())
        all_preds.extend(preds.tolist())
        all_probs.extend(probs.tolist())

    avg_loss = total_loss / max(total_n, 1)
    acc  = accuracy_score(all_labels, all_preds)
    f1   = f1_score(all_labels, all_preds, average="binary", zero_division=0)
    prec = precision_score(all_labels, all_preds, average="binary", zero_division=0)
    rec  = recall_score(all_labels, all_preds, average="binary", zero_division=0)
    try:
        auc = roc_auc_score(all_labels, all_probs)
    except Exception:
        auc = float("nan")
    return avg_loss, acc, f1, auc, prec, rec, all_labels, all_preds, all_probs


def find_best_threshold(labels, probs):
    """
    Sweep thresholds on the val set and pick the one maximising F1.
    This is the correct way to handle precision/recall trade-off for
    imbalanced medical datasets — do NOT tune on test set.
    """
    best_f1, best_thr = 0.0, 0.5
    for thr in np.arange(0.1, 0.9, 0.01):
        preds = (np.array(probs) >= thr).astype(int)
        f = f1_score(labels, preds, average="binary", zero_division=0)
        if f > best_f1:
            best_f1, best_thr = f, float(thr)
    return best_thr, best_f1

# ─────────────────────────────────────────────────────────────────────────────
# 6.  Main training loop (baseline)
# ─────────────────────────────────────────────────────────────────────────────

# Class-weighted cross-entropy — correct formula from report §3.3:
# weight_i = total_samples / (n_classes * count_i)
# This is the standard sklearn-style balanced class weight.
n_classes_total = len(train_dataset.classes)
cw_correct = torch.tensor(
    class_counts.sum() / (n_classes_total * class_counts),
    dtype=torch.float32
).to(device)
criterion  = nn.CrossEntropyLoss(weight=cw_correct)
print(f"Class weights: NORMAL={cw_correct[0]:.4f}, PNEUMONIA={cw_correct[1]:.4f}")

model     = XRayTransformerClassifier().to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
early_stopping = EarlyStopping(patience=PATIENCE)

best_val_auc  = -1.0
best_ckpt_path = "best_xray_model.pt"

# Metric history
history = {k: [] for k in [
    "train_loss","val_loss",
    "train_acc","val_acc",
    "train_f1","val_f1",
    "train_auc","val_auc",
    "train_prec","val_prec",
    "train_rec","val_rec",
]}

print("\n" + "="*70)
print("BASELINE TRAINING — XRayTransformerClassifier")
print("="*70)

for epoch in range(1, EPOCHS + 1):
    tr = run_epoch(model, train_loader, criterion, optimizer)
    va = run_epoch(model, val_loader,   criterion, optimizer=None)
    scheduler.step()

    tr_loss, tr_acc, tr_f1, tr_auc, tr_prec, tr_rec = tr[:6]
    va_loss, va_acc, va_f1, va_auc, va_prec, va_rec = va[:6]

    for key, val in zip(history.keys(),
                        [tr_loss, va_loss, tr_acc, va_acc,
                         tr_f1,   va_f1,   tr_auc, va_auc,
                         tr_prec, va_prec, tr_rec,  va_rec]):
        history[key].append(val)

    print(f"Epoch {epoch:02d}/{EPOCHS} | "
          f"loss {tr_loss:.4f}/{va_loss:.4f} | "
          f"acc {tr_acc:.4f}/{va_acc:.4f} | "
          f"auc {tr_auc:.4f}/{va_auc:.4f} | "
          f"f1 {tr_f1:.4f}/{va_f1:.4f}")

    # Save best checkpoint
    if np.isfinite(va_auc) and va_auc > best_val_auc:
        best_val_auc = va_auc
        torch.save(model.state_dict(), best_ckpt_path)
        print(f"  ✓ Best model saved (val_auc={va_auc:.4f})")

    # Early stopping (active only after MIN_EPOCHS)
    if epoch >= MIN_EPOCHS:
        early_stopping(va_auc)
        if early_stopping.early_stop:
            print(f"Early stopping triggered at epoch {epoch}")
            break

print(f"\nBest Val AUC: {best_val_auc:.4f}")

# ─────────────────────────────────────────────────────────────────────────────
# 7.  Plot training curves (report Fig 3a, 3b, 3d, 3e)
# ─────────────────────────────────────────────────────────────────────────────

def plot_training_curves(history, save_prefix=""):
    epochs = range(1, len(history["train_loss"]) + 1)

    # --- Fig 3(a): Loss ---
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(epochs, history["train_loss"], label="Training Loss")
    ax.plot(epochs, history["val_loss"],   label="Validation Loss", linestyle="--")
    ax.set_title("Fig 3(a): Training and Validation Loss")
    ax.set_xlabel("Epoch"); ax.set_ylabel("Cross-Entropy Loss")
    ax.legend(); ax.grid(True)
    plt.tight_layout()
    plt.savefig(f"{save_prefix}fig3a_loss.png", dpi=150)
    plt.close()
    print("Saved fig3a_loss.png")

    # --- Fig 3(b): ROC-AUC ---
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(epochs, history["train_auc"], label="Training ROC-AUC")
    ax.plot(epochs, history["val_auc"],   label="Validation ROC-AUC", linestyle="--")
    ax.axhline(y=best_val_auc, linestyle=":", color="purple",
               label=f"Best Val AUC = {best_val_auc:.4f}")
    ax.set_title("Fig 3(b): Training and Validation ROC-AUC")
    ax.set_xlabel("Epoch"); ax.set_ylabel("ROC-AUC")
    ax.legend(); ax.grid(True)
    plt.tight_layout()
    plt.savefig(f"{save_prefix}fig3b_auc.png", dpi=150)
    plt.close()
    print("Saved fig3b_auc.png")

    # --- Fig 3(d): Accuracy & F1 ---
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    for ax, (tr_key, va_key, title, ylabel) in zip(axes, [
        ("train_acc", "val_acc", "(i) Accuracy",      "Accuracy"),
        ("train_f1",  "val_f1",  "(ii) Binary F1 Score", "F1 Score"),
    ]):
        ax.plot(epochs, history[tr_key], label="Train")
        ax.plot(epochs, history[va_key], label="Val", linestyle="--")
        ax.set_title(title); ax.set_xlabel("Epoch"); ax.set_ylabel(ylabel)
        ax.legend(); ax.grid(True)
    fig.suptitle("Fig 3(d): Training and Validation Accuracy and F1 Score")
    plt.tight_layout()
    plt.savefig(f"{save_prefix}fig3d_acc_f1.png", dpi=150)
    plt.close()
    print("Saved fig3d_acc_f1.png")

    # --- Fig 3(e): Precision & Recall ---
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    for ax, (tr_key, va_key, title, ylabel) in zip(axes, [
        ("train_prec", "val_prec", "(i) Precision", "Precision"),
        ("train_rec",  "val_rec",  "(ii) Recall",   "Recall"),
    ]):
        ax.plot(epochs, history[tr_key], label="Train")
        ax.plot(epochs, history[va_key], label="Val", linestyle="--")
        ax.set_title(title); ax.set_xlabel("Epoch"); ax.set_ylabel(ylabel)
        ax.legend(); ax.grid(True)
    fig.suptitle("Fig 3(e): Training and Validation Precision and Recall")
    plt.tight_layout()
    plt.savefig(f"{save_prefix}fig3e_prec_rec.png", dpi=150)
    plt.close()
    print("Saved fig3e_prec_rec.png")

plot_training_curves(history, save_prefix="baseline_")

# ─────────────────────────────────────────────────────────────────────────────
# 8.  Test evaluation
# ─────────────────────────────────────────────────────────────────────────────

# Load best checkpoint
model.load_state_dict(torch.load(best_ckpt_path, map_location=device))

# ── Threshold tuning on VALIDATION set (never on test!) ──────────────────────
print("\nFinding optimal decision threshold on validation set …")
va_final = run_epoch(model, val_loader, criterion, optimizer=None, threshold=0.5)
va_labels_final, _, va_probs_final = va_final[6], va_final[7], va_final[8]
best_thr, best_val_f1 = find_best_threshold(va_labels_final, va_probs_final)
print(f"  Best threshold = {best_thr:.2f}  (val F1 = {best_val_f1:.4f})")
print(f"  (Default 0.5 val F1 = {va_final[2]:.4f})")

te = run_epoch(model, test_loader, criterion, optimizer=None, threshold=best_thr)
te_loss, te_acc, te_f1, te_auc, te_prec, te_rec, test_labels, test_preds, test_probs = te

print("\n" + "="*50)
print("BASELINE TEST METRICS (Table 2)")
print("="*50)
print(f"Test Loss  : {te_loss:.4f}")
print(f"Accuracy   : {te_acc:.4f}  ({te_acc*100:.2f}%)")
print(f"F1 (binary): {te_f1:.4f}")
print(f"ROC-AUC    : {te_auc:.4f}")
print(f"Precision  : {te_prec:.4f}")
print(f"Recall     : {te_rec:.4f}")
print("\nClassification Report:")
print(classification_report(test_labels, test_preds,
                            target_names=["NORMAL", "PNEUMONIA"]))

# ─────────────────────────────────────────────────────────────────────────────
# 9.  Confusion Matrix
# ─────────────────────────────────────────────────────────────────────────────

cm = confusion_matrix(test_labels, test_preds)
fig, ax = plt.subplots(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["NORMAL", "PNEUMONIA"],
            yticklabels=["NORMAL", "PNEUMONIA"], ax=ax)
ax.set_xlabel("Predicted Label")
ax.set_ylabel("True Label")
ax.set_title("Confusion Matrix — Chest X-ray Pneumonia")
plt.tight_layout()
plt.savefig("baseline_confusion_matrix.png", dpi=150)
plt.close()
print("Saved baseline_confusion_matrix.png")

# ─────────────────────────────────────────────────────────────────────────────
# 10. ROC Curve
# ─────────────────────────────────────────────────────────────────────────────

fpr, tpr, _ = roc_curve(test_labels, test_probs)
fig, ax = plt.subplots(figsize=(6, 5))
ax.plot(fpr, tpr, linewidth=2, label=f"AUC = {te_auc:.4f}")
ax.plot([0, 1], [0, 1], linestyle="--", color="grey")
ax.set_xlabel("False Positive Rate")
ax.set_ylabel("True Positive Rate")
ax.set_title("ROC Curve — Pneumonia Detection")
ax.legend(loc="lower right"); ax.grid(True)
plt.tight_layout()
plt.savefig("baseline_roc_curve.png", dpi=150)
plt.close()
print("Saved baseline_roc_curve.png")

# ─────────────────────────────────────────────────────────────────────────────
# 11. Precision-Recall Curve
# ─────────────────────────────────────────────────────────────────────────────

precision_vals, recall_vals, _ = precision_recall_curve(test_labels, test_probs)
ap = average_precision_score(test_labels, test_probs)
fig, ax = plt.subplots(figsize=(6, 5))
ax.plot(recall_vals, precision_vals, linewidth=2, label=f"AP = {ap:.4f}")
ax.set_xlabel("Recall")
ax.set_ylabel("Precision")
ax.set_title("Precision-Recall Curve")
ax.legend(); ax.grid(True)
plt.tight_layout()
plt.savefig("baseline_pr_curve.png", dpi=150)
plt.close()
print("Saved baseline_pr_curve.png")

# ─────────────────────────────────────────────────────────────────────────────
# 12. GradCAM  (fixed: hooks on patch_embed.proj, retain_grad)
# ─────────────────────────────────────────────────────────────────────────────

_feature_maps = [None]
_gradients    = [None]

def _forward_hook(module, inp, out):
    _feature_maps[0] = out
    if out.requires_grad:
        out.retain_grad()

def _backward_hook(module, grad_in, grad_out):
    _gradients[0] = grad_out[0]

fwd_handle = model.patch_embed.proj.register_forward_hook(_forward_hook)
bwd_handle = model.patch_embed.proj.register_full_backward_hook(_backward_hook)


def generate_gradcam(image_tensor):
    """
    image_tensor: (1, 1, H, W) on device, requires_grad already enabled via
                  model being in eval() but torch.enable_grad() context.
    Returns cam: (H, W) numpy array in [0,1].
    """
    model.eval()
    image_tensor = image_tensor.to(device)
    image_tensor.requires_grad_(True)

    with torch.enable_grad():
        output    = model(image_tensor)
        pred_cls  = output.argmax(dim=1).item()
        model.zero_grad()
        output[0, pred_cls].backward(retain_graph=True)

    fmaps = _feature_maps[0]   # (1, d_model, G, G)
    grads = _gradients[0]      # (1, d_model, G, G)

    if fmaps is None or grads is None:
        print("Warning: GradCAM hooks returned None — check model architecture.")
        return None

    weights = grads.mean(dim=(2, 3), keepdim=True)   # (1, d_model, 1, 1)
    cam     = (weights * fmaps).sum(dim=1)            # (1, G, G)
    cam     = F.relu(cam).squeeze().cpu().detach().numpy()
    cam     = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    return cam, pred_cls


def show_gradcam(image_tensor, cam, title="Grad-CAM", save_path=None):
    img = image_tensor.squeeze().cpu().numpy()       # (H, W) grayscale
    cam_resized = cv2.resize(cam, (IMG_SIZE, IMG_SIZE))
    heatmap = cv2.applyColorMap(np.uint8(255 * cam_resized), cv2.COLORMAP_JET)
    img_rgb  = np.stack([img] * 3, axis=-1)
    img_rgb  = ((img_rgb - img_rgb.min()) /
                (img_rgb.max() - img_rgb.min() + 1e-8) * 255)
    overlay  = (0.6 * img_rgb + 0.4 * heatmap).clip(0, 255).astype(np.uint8)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].imshow(img, cmap="gray"); axes[0].set_title("Original"); axes[0].axis("off")
    axes[1].imshow(overlay);         axes[1].set_title("Grad-CAM"); axes[1].axis("off")
    plt.suptitle(title)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
        plt.close()
        print(f"Saved {save_path}")
    else:
        plt.show()


# Show GradCAM for first 4 test images
print("\nGenerating GradCAM visualisations …")
test_iter = iter(test_loader)
images_batch, labels_batch = next(test_iter)
for i in range(min(4, images_batch.shape[0])):
    img_t  = images_batch[i:i+1]
    result = generate_gradcam(img_t)
    if result is not None:
        cam, pred = result
        true_cls  = ["NORMAL", "PNEUMONIA"][labels_batch[i].item()]
        pred_cls  = ["NORMAL", "PNEUMONIA"][pred]
        show_gradcam(img_t, cam,
                     title=f"True: {true_cls} | Pred: {pred_cls}",
                     save_path=f"gradcam_sample_{i}.png")

fwd_handle.remove()
bwd_handle.remove()

# ─────────────────────────────────────────────────────────────────────────────
# 13. Ablation Study  (Table 3)
# ─────────────────────────────────────────────────────────────────────────────


ABLATION_CONFIGS = [
    {"name": "Baseline (RoPE, Vanilla, Gated)",
     "pos_encoding": "rope",        "attention_type": "vanilla", "ffn_type": "gated",   "use_hybrid_block": True},
    {"name": "No Hybrid Block",
     "pos_encoding": "rope",        "attention_type": "vanilla", "ffn_type": "gated",   "use_hybrid_block": False},
    {"name": "Sinusoidal PE",
     "pos_encoding": "sinusoidal",  "attention_type": "vanilla", "ffn_type": "gated",   "use_hybrid_block": True},
    {"name": "Learned PE",
     "pos_encoding": "learned",     "attention_type": "vanilla", "ffn_type": "gated",   "use_hybrid_block": True},
    {"name": "Vanilla FFN",
     "pos_encoding": "rope",        "attention_type": "vanilla", "ffn_type": "standard","use_hybrid_block": True},
    {"name": "Linear Attention",
     "pos_encoding": "rope",        "attention_type": "linear",  "ffn_type": "gated",   "use_hybrid_block": True},
]


def run_ablation(config, epochs=EPOCHS, min_epochs=MIN_EPOCHS, patience=PATIENCE):
    set_seed(SEED)
    print(f"\n{'─'*60}")
    print(f"Ablation: {config['name']}")
    print(f"{'─'*60}")

    m = XRayTransformerClassifier(
        pos_encoding    = config["pos_encoding"],
        attention_type  = config["attention_type"],
        ffn_type        = config["ffn_type"],
        use_hybrid_block= config["use_hybrid_block"],
    ).to(device)

    opt   = torch.optim.AdamW(m.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    es    = EarlyStopping(patience=patience)
    best_auc = -1.0
    ckpt_path = f"ablation_{config['name'].replace(' ', '_').replace('(','').replace(')','').replace(',','')}.pt"

    for ep in range(1, epochs + 1):
        tr = run_epoch(m, train_loader, criterion, opt)
        va = run_epoch(m, val_loader,   criterion, optimizer=None)
        sched.step()

        va_auc = va[3]
        if np.isfinite(va_auc) and va_auc > best_auc:
            best_auc = va_auc
            torch.save(m.state_dict(), ckpt_path)

        if ep % 10 == 0:
            print(f"  ep {ep:02d} | tr_loss={tr[0]:.4f} tr_auc={tr[3]:.4f} | "
                  f"va_loss={va[0]:.4f} va_auc={va[3]:.4f}")

        if ep >= min_epochs:
            es(va_auc)
            if es.early_stop:
                print(f"  Early stopping at epoch {ep}")
                break

    # Test with best checkpoint
    m.load_state_dict(torch.load(ckpt_path, map_location=device))
    te = run_epoch(m, test_loader, criterion, optimizer=None)
    te_loss, te_acc, te_f1, te_auc, te_prec, te_rec = te[:6]
    print(f"  → Test | loss={te_loss:.4f} acc={te_acc:.4f} "
          f"f1={te_f1:.4f} auc={te_auc:.4f} prec={te_prec:.4f} rec={te_rec:.4f}")
    return {
        "Experiment":  config["name"],
        "Loss":        round(te_loss, 4),
        "Accuracy":    round(te_acc,  4),
        "F1":          round(te_f1,   4),
        "ROC-AUC":     round(te_auc,  4),
        "Precision":   round(te_prec, 4),
        "Recall":      round(te_rec,  4),
    }


print("\n" + "="*70)
print("ABLATION STUDY")
print("="*70)
ablation_results = [run_ablation(cfg) for cfg in ABLATION_CONFIGS]

# ─────────────────────────────────────────────────────────────────────────────
# 14. Ablation Table + Bar Chart  (Table 3 / Fig 3c)
# ─────────────────────────────────────────────────────────────────────────────

df = pd.DataFrame(ablation_results)
print("\n" + "="*70)
print("ABLATION RESULTS SUMMARY (Table 3)")
print("="*70)
print(df.to_string(index=False))

# Bar chart — Accuracy and ROC-AUC by configuration
names = [r["Experiment"] for r in ablation_results]
accs  = [r["Accuracy"]   for r in ablation_results]
aucs  = [r["ROC-AUC"]    for r in ablation_results]

x     = np.arange(len(names))
width = 0.35

fig, ax = plt.subplots(figsize=(14, 6))
bars1 = ax.bar(x - width/2, accs, width, label="Accuracy",  color="steelblue")
bars2 = ax.bar(x + width/2, aucs, width, label="ROC-AUC",   color="salmon")

for bar in bars1 + bars2:
    ax.text(bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.005,
            f"{bar.get_height():.4f}",
            ha="center", va="bottom", fontsize=7.5)

ax.set_xticks(x)
ax.set_xticklabels(names, rotation=15, ha="right", fontsize=9)
ax.set_ylim(0.60, 1.00)
ax.set_ylabel("Score")
ax.set_title("Fig 3(c): Ablation Study — Accuracy and ROC-AUC by Configuration")
ax.legend()
ax.grid(axis="y", alpha=0.4)
plt.tight_layout()
plt.savefig("ablation_bar_chart.png", dpi=150)
plt.close()
print("Saved ablation_bar_chart.png")

print("\n✓ All outputs saved. Training complete.")