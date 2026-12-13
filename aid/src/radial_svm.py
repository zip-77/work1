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
from torchvision import datasets


def radial_spectrum(path: str, bins: int) -> np.ndarray:
    img = Image.open(path).convert("L")
    arr = np.asarray(img, dtype=np.float32) / 255.0
    h, w = arr.shape
    spec = np.fft.fftshift(np.fft.fft2(arr))
    power = np.abs(spec) ** 2

    cy, cx = h // 2, w // 2
    yy, xx = np.ogrid[:h, :w]
    radius = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    rmax = min(cy, cx)
    edges = np.linspace(0, rmax, bins + 1)
    idx = np.digitize(radius.ravel(), edges) - 1

    valid = (idx >= 0) & (idx < bins)
    sums = np.bincount(idx[valid], weights=power.ravel()[valid], minlength=bins)
    counts = np.bincount(idx[valid], minlength=bins)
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
    freqs = np.linspace(0, 0.5, args.bins)
    for i, name in enumerate(classes):
        curve = x_train[y_train == i].mean(axis=0)
        ax.plot(freqs, curve, label=name)
    ax.set_xlabel("normalized frequency")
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
