import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    roc_auc_score,
    roc_curve,
    auc,
)
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from model import DualBranchNet


@torch.inference_mode()
def collect(model, loader, device):
    probs, labels = [], []
    for x, y in loader:
        logits = model(x.to(device, non_blocking=True))
        probs.append(torch.softmax(logits.float(), dim=1).cpu())
        labels.extend(y.tolist())
    return torch.cat(probs).numpy(), np.array(labels)


def load_model(ckpt_path: str, device):
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    class_names = ckpt["class_names"]
    a = ckpt["args"]
    model = DualBranchNet(
        n_classes=len(class_names),
        backbone=a.get("backbone", "convnext_tiny"),
        pretrained=False,
        use_spatial=a.get("branch", "both") != "freq",
        use_freq=a.get("branch", "both") != "spatial",
        freq_mode=a.get("freq_mode", "legacy"),
        fusion=a.get("fusion", "concat"),
        use_aux=a.get("aux_weight", 0.0) > 0,
        freq_l2=a.get("freq_l2", False),
    ).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, class_names


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--known-dir", required=True)
    ap.add_argument("--unknown-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, class_names = load_model(args.ckpt, device)
    real_idx = class_names.index("real")

    tf = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
    ])
    known_ds = datasets.ImageFolder(args.known_dir, transform=tf)
    unknown_ds = datasets.ImageFolder(args.unknown_dir, transform=tf)
    if known_ds.classes != class_names:
        raise RuntimeError(f"class mismatch: {known_ds.classes} vs {class_names}")

    known_loader = DataLoader(
        known_ds, batch_size=args.batch, shuffle=False,
        num_workers=args.workers, pin_memory=True,
    )
    unknown_loader = DataLoader(
        unknown_ds, batch_size=args.batch, shuffle=False,
        num_workers=args.workers, pin_memory=True,
    )

    known_probs, known_labels = collect(model, known_loader, device)
    unknown_probs, _ = collect(model, unknown_loader, device)
    known_pred = known_probs.argmax(1)

    closed_acc = accuracy_score(known_labels, known_pred)
    closed_f1 = f1_score(known_labels, known_pred, average="macro")

    known_max = known_probs.max(1)
    unknown_max = unknown_probs.max(1)

    # 未知生成器检测：score 越高越像未知
    y_unknown = np.concatenate([np.zeros(len(known_max)), np.ones(len(unknown_max))])
    unknown_score = np.concatenate([1 - known_max, 1 - unknown_max])
    unknown_auc = float(roc_auc_score(y_unknown, unknown_score))
    unknown_ap = float(average_precision_score(y_unknown, unknown_score))

    # OSCR：known 正确识别率 vs unknown 被接受的假正率
    thresholds = np.linspace(0.0, 1.0, 201)
    ccr, fpr = [], []
    correct = known_pred == known_labels
    for t in thresholds:
        ccr.append(float(np.mean(correct & (known_max >= t))))
        fpr.append(float(np.mean(unknown_max >= t)))
    ccr = np.array(ccr)
    fpr = np.array(fpr)
    order = np.argsort(fpr)
    oscr = float(auc(fpr[order], ccr[order]))

    mask = fpr <= 0.05
    ccr_at_fpr5 = float(ccr[mask].max()) if mask.any() else 0.0

    # 未知生成器 vs 真实图：真伪二分类
    real_mask = known_labels == real_idx
    real_fake_scores = np.concatenate([
        1 - known_probs[real_mask, real_idx],
        1 - unknown_probs[:, real_idx],
    ])
    real_fake_labels = np.concatenate([
        np.zeros(real_mask.sum()),
        np.ones(len(unknown_probs)),
    ])
    real_fake_auc = float(roc_auc_score(real_fake_labels, real_fake_scores))
    real_fake_ap = float(average_precision_score(real_fake_labels, real_fake_scores))

    metrics = {
        "checkpoint": str(Path(args.ckpt).resolve()),
        "known_dir": str(Path(args.known_dir).resolve()),
        "unknown_dir": str(Path(args.unknown_dir).resolve()),
        "class_names": class_names,
        "closed_set": {
            "accuracy": float(closed_acc),
            "macro_f1": float(closed_f1),
            "n": int(len(known_labels)),
        },
        "open_set": {
            "unknown_auc": unknown_auc,
            "unknown_ap": unknown_ap,
            "oscr": oscr,
            "ccr_at_fpr_5": ccr_at_fpr5,
            "n_known": int(len(known_max)),
            "n_unknown": int(len(unknown_max)),
        },
        "real_vs_unknown": {
            "auc": real_fake_auc,
            "ap": real_fake_ap,
        },
    }

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.plot(fpr, ccr, label=f"OSCR={oscr:.4f}")
    ax.set_xlabel("FPR (unknown accepted)")
    ax.set_ylabel("CCR (known correct)")
    ax.set_title("Open-set attribution curve")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "oscr.png", dpi=180)
    plt.close(fig)

    print(
        f"closed acc {closed_acc:.4f} | macro-F1 {closed_f1:.4f} | "
        f"unknown AUC {unknown_auc:.4f} | AP {unknown_ap:.4f} | "
        f"OSCR {oscr:.4f} | CCR@FPR5 {ccr_at_fpr5:.4f}"
    )
    print(
        f"real vs unknown AUC {real_fake_auc:.4f} | AP {real_fake_ap:.4f}"
    )
    print(f"outputs: {out}")


if __name__ == "__main__":
    main()
