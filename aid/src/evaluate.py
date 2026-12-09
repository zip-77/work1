import argparse
import csv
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
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from model import DualBranchNet


@torch.inference_mode()
def collect(model, loader, device):
    model.eval()
    probs, labels, paths = [], [], []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        logits = model(x)
        probs.append(torch.softmax(logits.float(), dim=1).cpu())
        labels.extend(y.tolist())
    return torch.cat(probs).numpy(), np.array(labels)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=r"D:\0毕设\aid\data\processed_2k")
    ap.add_argument("--ckpt", default=r"D:\0毕设\aid\runs\dual_2k\best.pt")
    ap.add_argument("--out", default=r"D:\0毕设\aid\runs\dual_2k\test")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    class_names = ckpt["class_names"]
    model_args = ckpt["args"]

    model = DualBranchNet(
        n_classes=len(class_names),
        backbone=model_args.get("backbone", "convnext_tiny"),
        pretrained=False,
        use_spatial=model_args.get("branch", "both") != "freq",
        use_freq=model_args.get("branch", "both") != "spatial",
        freq_mode=model_args.get("freq_mode", "legacy"),
        fusion=model_args.get("fusion", "concat"),
        use_aux=model_args.get("aux_weight", 0.0) > 0,
        freq_l2=model_args.get("freq_l2", False),
    ).to(device)
    model.load_state_dict(ckpt["model_state"])

    eval_tf = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
    ])
    test_ds = datasets.ImageFolder(Path(args.data) / "test", transform=eval_tf)
    if test_ds.classes != class_names:
        raise RuntimeError(f"class mismatch: {test_ds.classes} vs {class_names}")
    loader = DataLoader(
        test_ds, batch_size=args.batch, shuffle=False,
        num_workers=args.workers, pin_memory=True,
    )

    probs, y_true = collect(model, loader, device)
    y_pred = probs.argmax(1)
    real_idx = class_names.index("real")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    acc = accuracy_score(y_true, y_pred)
    balanced_acc = balanced_accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro")
    weighted_f1 = f1_score(y_true, y_pred, average="weighted")
    macro_p, macro_r, _, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    report = classification_report(
        y_true, y_pred, target_names=class_names, digits=4, zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))

    y_bin = (y_true != real_idx).astype(int)
    p_fake = 1.0 - probs[:, real_idx]
    binary_auc = float(roc_auc_score(y_bin, p_fake))
    binary_ap = float(average_precision_score(y_bin, p_fake))
    binary_pred = (p_fake >= 0.5).astype(int)
    b_prec, b_rec, b_f1, _ = precision_recall_fscore_support(
        y_bin, binary_pred, average="binary", zero_division=0
    )
    b_acc = accuracy_score(y_bin, binary_pred)

    per_class = {}
    p, r, f, s = precision_recall_fscore_support(
        y_true, y_pred, labels=list(range(len(class_names))), zero_division=0
    )
    for i, name in enumerate(class_names):
        per_class[name] = {
            "precision": float(p[i]),
            "recall": float(r[i]),
            "f1": float(f[i]),
            "support": int(s[i]),
        }

    metrics = {
        "checkpoint": str(Path(args.ckpt).resolve()),
        "test_dir": str((Path(args.data) / "test").resolve()),
        "n_test": int(len(y_true)),
        "class_names": class_names,
        "accuracy": float(acc),
        "balanced_accuracy": float(balanced_acc),
        "macro_precision": float(macro_p),
        "macro_recall": float(macro_r),
        "macro_f1": float(macro_f1),
        "weighted_f1": float(weighted_f1),
        "per_class": per_class,
        "binary_real_vs_fake": {
            "auc": binary_auc,
            "ap": binary_ap,
            "accuracy": float(b_acc),
            "precision_fake": float(b_prec),
            "recall_fake": float(b_rec),
            "f1_fake": float(b_f1),
        },
        "confusion_matrix": cm.tolist(),
    }
    with open(out / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    with open(out / "classification_report.txt", "w", encoding="utf-8") as f:
        f.write(report)

    with open(out / "predictions.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["path", "true", "pred", "p_real", "p_fake", "correct"])
        for path, t, pv, pr in zip(test_ds.samples, y_true, y_pred, probs[:, real_idx]):
            writer.writerow([
                path[0], class_names[t], class_names[pv],
                f"{pr:.6f}", f"{1 - pr:.6f}", int(t == pv),
            ])

    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(class_names, rotation=30, ha="right")
    ax.set_yticklabels(class_names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(f"Confusion matrix (acc={acc:.4f}, macro-F1={macro_f1:.4f})")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=9)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(out / "confusion_matrix.png", dpi=180)
    plt.close(fig)

    print(f"test samples: {len(y_true)}")
    print(
        f"accuracy: {acc:.4f} | balanced acc: {balanced_acc:.4f} | "
        f"macro-F1: {macro_f1:.4f} | weighted-F1: {weighted_f1:.4f}"
    )
    print(
        f"binary real-vs-fake AUC: {binary_auc:.4f} | AP: {binary_ap:.4f} | "
        f"acc: {b_acc:.4f} | F1: {b_f1:.4f}"
    )
    print(report)
    print(f"outputs: {out}")


if __name__ == "__main__":
    main()
