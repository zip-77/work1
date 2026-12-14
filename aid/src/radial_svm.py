import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from torchvision import datasets, transforms

EVAL_TF = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
])


def radial_spectrum(path: str, bins: int) -> np.ndarray:
    # 与 CNN 完全一致的输入：Resize(256) + CenterCrop(224)
    img = EVAL_TF(Image.open(path).convert("RGB"))
    rgb = np.asarray(img, dtype=np.float32) / 255.0
    gray = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]

    h, w = gray.shape
    spec = np.fft.fftshift(np.fft.fft2(gray))
    power = np.abs(spec) ** 2

    cy, cx = h // 2, w // 2
    yy, xx = np.ogrid[:h, :w]
    radius = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    # 角部最大半径是 sqrt(cy^2+cx^2)，不能用 min(cy,cx) 丢掉 r > 112 的频点
    rmax = float(np.hypot(h / 2.0, w / 2.0))
    edges = np.linspace(0, rmax, bins + 1)
    idx = np.clip(np.digitize(radius.ravel(), edges) - 1, 0, bins - 1)

    sums = np.bincount(idx, weights=power.ravel(), minlength=bins)
    counts = np.bincount(idx, minlength=bins)
    curve = sums / np.maximum(counts, 1)
    curve = np.log1p(curve)
    curve = curve - curve.mean()
    return curve.astype(np.float32)


def extract(root: Path, bins: int):
    ds = datasets.ImageFolder(root)
    feats, labels = [], []
    for i, (path, label) in enumerate(ds.samples):
        feats.append(radial_spectrum(path, bins))
        labels.append(label)
        if (i + 1) % 1000 == 0:
            print(f"  {root.name}: {i + 1}/{len(ds.samples)}", flush=True)
    return np.stack(feats), np.array(labels), ds.classes


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/processed_2k")
    ap.add_argument("--out", default="runs/radial_svm")
    ap.add_argument("--bins", type=int, default=64)
    ap.add_argument("--kernel", default="rbf", choices=["rbf", "linear"])
    ap.add_argument("--c", type=float, default=10.0)
    args = ap.parse_args()

    root = Path(args.data)
    print("extracting train ...", flush=True)
    x_train, y_train, classes = extract(root / "train", args.bins)
    print("extracting test ...", flush=True)
    x_test, y_test, _ = extract(root / "test", args.bins)
    print(f"train {x_train.shape}, test {x_test.shape}, classes {classes}", flush=True)

    clf = make_pipeline(
        StandardScaler(),
        SVC(kernel=args.kernel, C=args.c, gamma="scale"),
    )
    clf.fit(x_train, y_train)
    y_pred = clf.predict(x_test)

    acc = accuracy_score(y_test, y_pred)
    bal_acc = balanced_accuracy_score(y_test, y_pred)
    macro_f1 = f1_score(y_test, y_pred, average="macro")
    report = classification_report(
        y_test, y_pred, target_names=classes, digits=4, zero_division=0
    )
    cm = confusion_matrix(y_test, y_pred, labels=list(range(len(classes))))

    real_idx = classes.index("real")
    y_bin = (y_test != real_idx).astype(int)
    scores = clf.decision_function(x_test)
    if scores.ndim == 1:
        fake_score = scores
    else:
        fake_score = 1.0 - scores[:, real_idx]
    binary_auc = float(roc_auc_score(y_bin, fake_score))
    binary_ap = float(average_precision_score(y_bin, fake_score))

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    metrics = {
        "data": str(root.resolve()),
        "bins": args.bins,
        "kernel": args.kernel,
        "C": args.c,
        "class_names": classes,
        "n_train": int(len(y_train)),
        "n_test": int(len(y_test)),
        "accuracy": float(acc),
        "balanced_accuracy": float(bal_acc),
        "macro_f1": float(macro_f1),
        "binary_real_vs_fake": {"auc": binary_auc, "ap": binary_ap},
        "confusion_matrix": cm.tolist(),
        "per_class": {},
    }
    for i, name in enumerate(classes):
        tp = cm[i, i]
        support = cm[i].sum()
        pred = cm[:, i].sum()
        metrics["per_class"][name] = {
            "recall": float(tp / support) if support else 0.0,
            "precision": float(tp / pred) if pred else 0.0,
        }
    (out / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (out / "classification_report.txt").write_text(report, encoding="utf-8")

    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(classes)))
    ax.set_yticks(range(len(classes)))
    ax.set_xticklabels(classes, rotation=30, ha="right")
    ax.set_yticklabels(classes)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(f"Radial spectrum + SVM (acc={acc:.4f}, macro-F1={macro_f1:.4f})")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=9)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(out / "confusion_matrix.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    # 224x224 图像的对角最大归一化频率为 sqrt(0.5^2+0.5^2)
    freqs = np.linspace(0, np.sqrt(0.5), args.bins)
    for i, name in enumerate(classes):
        curve = x_train[y_train == i].mean(axis=0)
        ax.plot(freqs, curve, label=name)
    ax.set_xlabel("normalized frequency (cycles/pixel)")
    ax.set_ylabel("mean log radial power (centered)")
    ax.set_title("Per-class mean radial spectrum")
    ax.grid(alpha=0.3)
    ax.legend(ncol=2)
    fig.tight_layout()
    fig.savefig(out / "radial_spectra.png", dpi=180)
    plt.close(fig)

    print(
        f"radial+SVM: acc {acc:.4f} | balanced acc {bal_acc:.4f} | "
        f"macro-F1 {macro_f1:.4f} | real/fake AUC {binary_auc:.4f} | AP {binary_ap:.4f}"
    )
    print(report)
    print(f"outputs: {out}")


if __name__ == "__main__":
    main()
