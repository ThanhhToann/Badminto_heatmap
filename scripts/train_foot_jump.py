"""Training & ONNX Export Pipeline for Stage 2 FootJumpNet (TV4).

Self-designed custom PyTorch CNN (NO MediaPipe, OpenPose, MMPose, or YOLO-Pose):
  - Input : RGB image crop resized to (W=128, H=256) -> tensor (B, 3, 256, 128)
  - Head 1: Foot midpoint regression (x_rel, y_rel) in [0, 1] using Smooth L1 Loss
  - Head 2: Jump binary classification (is_jumping) using BCEWithLogitsLoss
  - Output: Saves best checkpoint `models/foot_jump_v2.pt`, exports
            `models/foot_jump_v2.onnx`, verifies cv2.dnn ONNX parity, and plots
            `outputs/tv4_training_curves.png`.

Run on Google Colab / Kaggle GPU (or local machine with PyTorch installed):
  python scripts/train_foot_jump.py \
      --crops-dir data/crops \
      --csv data/crops/annotations.csv \
      --epochs 40 --batch-size 32
"""

from __future__ import annotations

import argparse
import csv
import os
import random
import sys
from typing import Dict, List, Optional, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

try:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, Dataset
    _HAS_TORCH = True
except ImportError:
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    DataLoader = object  # type: ignore[misc, assignment]
    Dataset = object  # type: ignore[misc, assignment]
    _HAS_TORCH = False

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.foot_detector import NORM_MEAN, NORM_STD

INPUT_WIDTH = 128
INPUT_HEIGHT = 256


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    if _HAS_TORCH:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)


def load_samples_from_csv(crops_dir: str, csv_path: str) -> List[Dict]:
    """Load annotation rows whose image files exist on disk."""
    if not os.path.isfile(csv_path):
        raise FileNotFoundError(f"Annotations CSV not found: {csv_path}")

    samples: List[Dict] = []
    with open(csv_path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rel_name = str(row["filename"]).strip().replace("\\", "/")
            img_path = os.path.join(crops_dir, rel_name.replace("/", os.sep))
            if not os.path.isfile(img_path):
                continue
            samples.append(
                {
                    "img_path": img_path,
                    "filename": rel_name,
                    "x_rel": float(np.clip(float(row["x_rel"]), 0.0, 1.0)),
                    "y_rel": float(np.clip(float(row["y_rel"]), 0.0, 1.0)),
                    "is_jumping": int(row["is_jumping"]),
                }
            )
    return samples


def stratified_split(
    samples: List[Dict], val_ratio: float = 0.2, seed: int = 42
) -> Tuple[List[Dict], List[Dict]]:
    """Split samples into train/val while preserving jump class ratio."""
    rng = random.Random(seed)
    pos = [s for s in samples if s["is_jumping"] == 1]
    neg = [s for s in samples if s["is_jumping"] == 0]
    rng.shuffle(pos)
    rng.shuffle(neg)

    def _split_list(items: List[Dict]) -> Tuple[List[Dict], List[Dict]]:
        if len(items) <= 1:
            return items, []
        n_val = max(1, int(round(len(items) * val_ratio)))
        n_val = min(n_val, len(items) - 1)
        return items[n_val:], items[:n_val]

    pos_tr, pos_va = _split_list(pos)
    neg_tr, neg_va = _split_list(neg)
    train_set = pos_tr + neg_tr
    val_set = pos_va + neg_va
    rng.shuffle(train_set)
    rng.shuffle(val_set)
    return train_set, val_set


def augment_sample(
    img_bgr: np.ndarray,
    x_rel: float,
    y_rel: float,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, float, float]:
    """Apply label-consistent geometric & photometric augmentations."""
    h, w = img_bgr.shape[:2]

    # 1. Random horizontal flip (reflect x_rel)
    if rng.random() < 0.5:
        img_bgr = cv2.flip(img_bgr, 1)
        x_rel = 1.0 - x_rel

    # 2. Random crop/zoom jitter (+/- 8%) keeping foot label inside crop
    if rng.random() < 0.5 and h >= 32 and w >= 16:
        dx1 = int(rng.uniform(0.0, 0.08) * w)
        dx2 = int(rng.uniform(0.0, 0.08) * w)
        dy1 = int(rng.uniform(0.0, 0.08) * h)
        dy2 = int(rng.uniform(0.0, 0.08) * h)

        nx1, nx2 = dx1, w - dx2
        ny1, ny2 = dy1, h - dy2
        if nx2 - nx1 >= 12 and ny2 - ny1 >= 24:
            fx = x_rel * w
            fy = y_rel * h
            if (nx1 + 2) <= fx <= (nx2 - 2) and (ny1 + 2) <= fy <= (ny2 - 2):
                img_bgr = img_bgr[ny1:ny2, nx1:nx2]
                x_rel = (fx - nx1) / float(nx2 - nx1)
                y_rel = (fy - ny1) / float(ny2 - ny1)

    # 3. Brightness / contrast jitter
    if rng.random() < 0.7:
        alpha = float(rng.uniform(0.80, 1.25))  # contrast
        beta = float(rng.uniform(-20.0, 20.0))  # brightness
        img_bgr = np.clip(img_bgr.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)

    # 4. Saturation jitter in HSV
    if rng.random() < 0.5:
        hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[:, :, 1] = np.clip(hsv[:, :, 1] * float(rng.uniform(0.75, 1.25)), 0, 255)
        img_bgr = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

    # 5. Slight Gaussian motion/defocus blur
    if rng.random() < 0.2:
        img_bgr = cv2.GaussianBlur(img_bgr, (3, 3), 0)

    x_rel = float(np.clip(x_rel, 0.0, 1.0))
    y_rel = float(np.clip(y_rel, 0.0, 1.0))
    return img_bgr, x_rel, y_rel


_ModuleBase = nn.Module if _HAS_TORCH else object
_DatasetBase = Dataset if _HAS_TORCH else object


class FootJumpDataset(_DatasetBase):
    """PyTorch Dataset for (128x256) badminton near-court player crops."""

    def __init__(
        self,
        samples: List[Dict],
        input_width: int = INPUT_WIDTH,
        input_height: int = INPUT_HEIGHT,
        augment: bool = False,
        seed: int = 42,
    ) -> None:
        self.samples = samples
        self.input_width = input_width
        self.input_height = input_height
        self.augment = augment
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        item = self.samples[index]
        if "synthetic_img" in item:
            img_bgr = item["synthetic_img"].copy()
        else:
            buf = np.fromfile(item["img_path"], dtype=np.uint8)
            img_bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
            if img_bgr is None:
                raise RuntimeError(f"Failed to read image: {item['img_path']}")

        x_rel = float(item["x_rel"])
        y_rel = float(item["y_rel"])
        is_jumping = float(item["is_jumping"])

        if self.augment:
            img_bgr, x_rel, y_rel = augment_sample(img_bgr, x_rel, y_rel, self.rng)

        resized = cv2.resize(
            img_bgr, (self.input_width, self.input_height), interpolation=cv2.INTER_LINEAR
        )
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        norm = (rgb - NORM_MEAN) / NORM_STD
        tensor_x = torch.from_numpy(np.transpose(norm, (2, 0, 1)).copy()).float()
        target_coords = torch.tensor([x_rel, y_rel], dtype=torch.float32)
        target_jump = torch.tensor([is_jumping], dtype=torch.float32)
        return tensor_x, target_coords, target_jump


class _ConvBNReLU(_ModuleBase):
    """Standard Conv2d + BatchNorm2d + ReLU block (100% OpenCV DNN ONNX safe)."""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class FootJumpNet(_ModuleBase):
    """Self-designed dual-head CNN for foot localization & jump classification.

    Input shape: (B, 3, 256, 128) [RGB normalized]
    Feature map after 5 downsampling stages: (B, 256, 8, 4)
      - Head 1 (Foot Regression): preserves 8x4 spatial grid -> (B, 2) in [0, 1]
      - Head 2 (Jump Classifier): 2x1 upper/lower body pool -> (B, 1) raw logit
    """

    def __init__(self, dropout: float = 0.2) -> None:
        super().__init__()
        if not _HAS_TORCH:
            raise ImportError("PyTorch is required to instantiate FootJumpNet.")

        self.backbone = nn.Sequential(
            _ConvBNReLU(3, 32, stride=2),      # -> (B, 32, 128, 64)
            _ConvBNReLU(32, 64, stride=2),     # -> (B, 64, 64, 32)
            _ConvBNReLU(64, 64, stride=1),
            _ConvBNReLU(64, 128, stride=2),    # -> (B, 128, 32, 16)
            _ConvBNReLU(128, 128, stride=1),
            _ConvBNReLU(128, 192, stride=2),   # -> (B, 192, 16, 8)
            _ConvBNReLU(192, 192, stride=1),
            _ConvBNReLU(192, 256, stride=2),   # -> (B, 256, 8, 4)
        )

        # Head 1: Spatial-grid coordinate regression -> (x_rel, y_rel)
        self.coord_reduce = nn.Sequential(
            nn.Conv2d(256, 32, kernel_size=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )
        self.coord_head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 8 * 4, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(128, 2),
            nn.Sigmoid(),
        )

        # Head 2: Upper/lower half pooled jump classifier -> jump_logit
        # Fixed AvgPool2d((4, 4), stride=(4, 4)) on (8, 4) produces (2, 1) cleanly in ONNX
        self.jump_head = nn.Sequential(
            nn.AvgPool2d(kernel_size=(4, 4), stride=(4, 4)),
            nn.Flatten(),
            nn.Linear(256 * 2 * 1, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(128, 1),
        )

    def forward(self, x):
        feat = self.backbone(x)
        coords = self.coord_head(self.coord_reduce(feat))
        jump_logit = self.jump_head(feat)
        return coords, jump_logit


class FootJumpNetONNX(_ModuleBase):
    """ONNX-friendly wrapper returning single (B, 3) tensor [x_rel, y_rel, jump_prob]."""

    def __init__(self, model: FootJumpNet) -> None:
        super().__init__()
        self.model = model

    def forward(self, x):
        coords, jump_logit = self.model(x)
        jump_prob = torch.sigmoid(jump_logit)
        return torch.cat([coords, jump_prob], dim=1)


def compute_metrics(
    pred_coords: np.ndarray,
    gt_coords: np.ndarray,
    pred_logits: np.ndarray,
    gt_jump: np.ndarray,
    threshold: float = 0.50,
) -> Dict[str, float]:
    """Compute pixel error on 128x256 input and jump classification accuracy/F1."""
    dx_px = (pred_coords[:, 0] - gt_coords[:, 0]) * float(INPUT_WIDTH)
    dy_px = (pred_coords[:, 1] - gt_coords[:, 1]) * float(INPUT_HEIGHT)
    pixel_err = float(np.mean(np.sqrt(dx_px**2 + dy_px**2)))

    probs = 1.0 / (1.0 + np.exp(-pred_logits.reshape(-1)))
    preds = (probs >= threshold).astype(np.int32)
    targets = gt_jump.reshape(-1).astype(np.int32)

    acc = float(np.mean(preds == targets))
    tp = int(np.sum((preds == 1) & (targets == 1)))
    fp = int(np.sum((preds == 1) & (targets == 0)))
    fn = int(np.sum((preds == 0) & (targets == 1)))
    denom = 2 * tp + fp + fn
    f1 = float((2 * tp) / denom) if denom > 0 else 0.0
    return {"pixel_err": pixel_err, "jump_acc": acc, "jump_f1": f1}


def plot_training_curves(history: Dict[str, List[float]], save_path: str) -> None:
    """Plot Train/Val losses, Pixel Error, and Jump Accuracy/F1."""
    os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
    epochs = list(range(1, len(history["train_loss"]) + 1))

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    axes[0].plot(epochs, history["train_loss"], label="Train Total Loss", linewidth=2)
    axes[0].plot(epochs, history["val_loss"], label="Val Total Loss", linewidth=2)
    axes[0].plot(epochs, history["val_coord_loss"], "--", label="Val Coord SmoothL1")
    axes[0].plot(epochs, history["val_jump_loss"], "--", label="Val Jump BCE")
    axes[0].set_title("Loss Curves")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].grid(alpha=0.3)
    axes[0].legend(fontsize=8)

    axes[1].plot(epochs, history["val_pixel_err"], color="tab:orange", linewidth=2, label="Val Pixel Err (128x256)")
    axes[1].set_title("Foot Localization Pixel Error")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Mean Euclidean Error (px)")
    axes[1].grid(alpha=0.3)
    axes[1].legend(fontsize=8)

    axes[2].plot(epochs, history["val_jump_acc"], color="tab:green", linewidth=2, label="Val Jump Accuracy")
    axes[2].plot(epochs, history["val_jump_f1"], color="tab:red", linewidth=2, label="Val Jump F1")
    axes[2].set_title("Jump Classification Metrics")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("Score")
    axes[2].set_ylim(0.0, 1.05)
    axes[2].grid(alpha=0.3)
    axes[2].legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)


def export_onnx_and_verify(
    model: FootJumpNet, onnx_path: str, input_width: int = INPUT_WIDTH, input_height: int = INPUT_HEIGHT
) -> float:
    """Export FootJumpNet to ONNX and verify output parity with cv2.dnn.readNetFromONNX."""
    os.makedirs(os.path.dirname(os.path.abspath(onnx_path)), exist_ok=True)
    model_cpu = model.to("cpu").eval()
    wrapper = FootJumpNetONNX(model_cpu).eval()
    dummy = torch.randn(1, 3, input_height, input_width, dtype=torch.float32)

    torch.onnx.export(
        wrapper,
        dummy,
        onnx_path,
        export_params=True,
        opset_version=12,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["output"],
    )

    with torch.no_grad():
        pt_out = wrapper(dummy).numpy()

    net = cv2.dnn.readNetFromONNX(onnx_path)
    net.setInput(dummy.numpy())
    cv_out = net.forward()
    max_diff = float(np.max(np.abs(pt_out - cv_out)))
    print(f"Exported ONNX -> {onnx_path} | PyTorch vs cv2.dnn max abs diff: {max_diff:.6f}")
    return max_diff


def train_and_export(
    train_samples: List[Dict],
    val_samples: List[Dict],
    epochs: int = 40,
    batch_size: int = 32,
    lr: float = 1e-3,
    coord_weight: float = 10.0,
    jump_weight: float = 1.0,
    pt_out: str = "models/foot_jump_v2.pt",
    onnx_out: str = "models/foot_jump_v2.onnx",
    plot_out: str = "outputs/tv4_training_curves.png",
) -> Dict[str, List[float]]:
    if not _HAS_TORCH:
        raise RuntimeError(
            "PyTorch is not installed in this environment. Run training on Google Colab / Kaggle GPU."
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training FootJumpNet on {device} | Train={len(train_samples)} | Val={len(val_samples)}")

    train_ds = FootJumpDataset(train_samples, augment=True)
    val_ds = FootJumpDataset(val_samples, augment=False)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    model = FootJumpNet().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))

    n_pos = sum(1 for s in train_samples if s["is_jumping"] == 1)
    n_neg = max(1, len(train_samples) - n_pos)
    pos_weight_val = min(5.0, float(n_neg) / float(max(1, n_pos)))
    pos_weight_tensor = torch.tensor([pos_weight_val], dtype=torch.float32, device=device)

    coord_criterion = nn.SmoothL1Loss(beta=0.02)
    jump_criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight_tensor)

    history: Dict[str, List[float]] = {
        "train_loss": [],
        "val_loss": [],
        "val_coord_loss": [],
        "val_jump_loss": [],
        "val_pixel_err": [],
        "val_jump_acc": [],
        "val_jump_f1": [],
    }
    best_val_loss = float("inf")

    os.makedirs(os.path.dirname(os.path.abspath(pt_out)), exist_ok=True)

    for epoch in range(1, epochs + 1):
        model.train()
        tr_loss_sum = 0.0
        for x, y_coords, y_jump in train_loader:
            x = x.to(device)
            y_coords = y_coords.to(device)
            y_jump = y_jump.to(device)

            optimizer.zero_grad()
            pred_coords, pred_logit = model(x)
            l_coord = coord_criterion(pred_coords, y_coords)
            l_jump = jump_criterion(pred_logit, y_jump)
            loss = coord_weight * l_coord + jump_weight * l_jump
            loss.backward()
            optimizer.step()
            tr_loss_sum += float(loss.item()) * x.size(0)

        scheduler.step()
        tr_loss = tr_loss_sum / float(max(1, len(train_ds)))

        model.eval()
        va_loss_sum = 0.0
        va_coord_sum = 0.0
        va_jump_sum = 0.0
        all_p_coords, all_g_coords = [], []
        all_p_logits, all_g_jump = [], []

        with torch.no_grad():
            for x, y_coords, y_jump in val_loader:
                x = x.to(device)
                y_coords = y_coords.to(device)
                y_jump = y_jump.to(device)
                pred_coords, pred_logit = model(x)
                l_coord = coord_criterion(pred_coords, y_coords)
                l_jump = jump_criterion(pred_logit, y_jump)
                loss = coord_weight * l_coord + jump_weight * l_jump

                bs = x.size(0)
                va_loss_sum += float(loss.item()) * bs
                va_coord_sum += float(l_coord.item()) * bs
                va_jump_sum += float(l_jump.item()) * bs

                all_p_coords.append(pred_coords.cpu().numpy())
                all_g_coords.append(y_coords.cpu().numpy())
                all_p_logits.append(pred_logit.cpu().numpy())
                all_g_jump.append(y_jump.cpu().numpy())

        n_va = float(max(1, len(val_ds)))
        va_loss = va_loss_sum / n_va
        va_coord = va_coord_sum / n_va
        va_jump = va_jump_sum / n_va

        metrics = compute_metrics(
            np.vstack(all_p_coords),
            np.vstack(all_g_coords),
            np.vstack(all_p_logits),
            np.vstack(all_g_jump),
        )

        history["train_loss"].append(tr_loss)
        history["val_loss"].append(va_loss)
        history["val_coord_loss"].append(va_coord)
        history["val_jump_loss"].append(va_jump)
        history["val_pixel_err"].append(metrics["pixel_err"])
        history["val_jump_acc"].append(metrics["jump_acc"])
        history["val_jump_f1"].append(metrics["jump_f1"])

        print(
            f"Epoch {epoch:02d}/{epochs:02d} | "
            f"tr_loss={tr_loss:.4f} | va_loss={va_loss:.4f} | "
            f"px_err={metrics['pixel_err']:.2f}px | "
            f"jump_acc={metrics['jump_acc']:.3f} | jump_f1={metrics['jump_f1']:.3f}"
        )

        if va_loss < best_val_loss:
            best_val_loss = va_loss
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "val_loss": va_loss,
                    "metrics": metrics,
                    "input_width": INPUT_WIDTH,
                    "input_height": INPUT_HEIGHT,
                },
                pt_out,
            )

    best_ckpt = torch.load(pt_out, map_location="cpu", weights_only=False)
    best_model = FootJumpNet()
    best_model.load_state_dict(best_ckpt["model_state_dict"])
    export_onnx_and_verify(best_model, onnx_out)
    plot_training_curves(history, plot_out)
    print(f"Saved best PyTorch weights -> {pt_out}")
    print(f"Saved training curves      -> {plot_out}")
    return history


def _build_synthetic_samples(n: int = 40) -> List[Dict]:
    """Generate synthetic court+player crops for pipeline smoke-testing."""
    rng = np.random.default_rng(42)
    samples: List[Dict] = []
    for i in range(n):
        img = np.full((256, 128, 3), (70, 130, 50), dtype=np.uint8)
        is_jump = int(i % 3 == 0)
        x_rel = float(rng.uniform(0.30, 0.70))
        y_rel = float(rng.uniform(0.65, 0.76)) if is_jump else float(rng.uniform(0.84, 0.94))
        cx = int(round(x_rel * 128))
        cy = int(round(y_rel * 256))
        cv2.rectangle(img, (cx - 18, cy - 110), (cx + 18, cy - 10), (240, 240, 240), -1)
        cv2.circle(img, (cx - 10, cy), 8, (30, 40, 220), -1)
        cv2.circle(img, (cx + 10, cy), 8, (30, 40, 220), -1)
        samples.append(
            {
                "synthetic_img": img,
                "filename": f"syn_{i:03d}.jpg",
                "x_rel": x_rel,
                "y_rel": y_rel,
                "is_jumping": is_jump,
            }
        )
    return samples


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Stage 2 FootJumpNet (TV4)")
    parser.add_argument("--crops-dir", default="data/crops")
    parser.add_argument("--csv", default="data/crops/annotations.csv")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--coord-weight", type=float, default=10.0)
    parser.add_argument("--jump-weight", type=float, default=1.0)
    parser.add_argument("--pt-out", default="models/foot_jump_v2.pt")
    parser.add_argument("--onnx-out", default="models/foot_jump_v2.onnx")
    parser.add_argument("--plot-out", default="outputs/tv4_training_curves.png")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--synthetic-smoke-test",
        action="store_true",
        help="Run a quick 2-epoch synthetic training & ONNX export test",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)

    if not _HAS_TORCH:
        raise RuntimeError(
            "PyTorch is not installed locally. Please run this script or "
            "`notebooks/train_foot_jump_colab.ipynb` on Google Colab / Kaggle GPU."
        )

    if args.synthetic_smoke_test:
        samples = _build_synthetic_samples(40)
        epochs = min(args.epochs, 3)
    else:
        samples = load_samples_from_csv(args.crops_dir, args.csv)
        if len(samples) < 10:
            raise RuntimeError(
                f"Need at least 10 labeled crops to train (found {len(samples)}). "
                "Use scripts/annotate_crops.py first."
            )
        epochs = args.epochs

    train_samples, val_samples = stratified_split(samples, val_ratio=args.val_ratio, seed=args.seed)
    train_and_export(
        train_samples=train_samples,
        val_samples=val_samples,
        epochs=epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        coord_weight=args.coord_weight,
        jump_weight=args.jump_weight,
        pt_out=args.pt_out,
        onnx_out=args.onnx_out,
        plot_out=args.plot_out,
    )


if __name__ == "__main__":
    main()
