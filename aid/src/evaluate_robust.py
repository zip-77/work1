import argparse
import io
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image, ImageFilter
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms

from model import DualBranchNet

CONDITIONS = ["clean", "jpeg90", "jpeg70", "jpeg50", "resize75", "resize50", "blur1.0"]


class PerturbedDataset(Dataset):
    def __init__(self, root: Path, tf, kind: str):
        self.base = datasets.ImageFolder(root, transform=None)
        self.samples = self.base.samples
        self.tf = tf
        self.kind = kind

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        path, label = self.samples[index]
        img = Image.open(path).convert("RGB")

        if self.kind.startswith("jpeg"):
            quality = int(self.kind[4:])
            buf = io.BytesIO()
            img.save(buf, "JPEG", quality=quality)
            buf.seek(0)
            img = Image.open(buf).convert("RGB")
        elif self.kind.startswith("resize"):
            scale = float(self.kind[6:]) / 100.0
            w, h = img.size
            img = img.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.BICUBIC)
        elif self.kind.startswith("blur"):
            img = img.filter(ImageFilter.GaussianBlur(float(self.kind[4:])))

        return self.tf(img), label


@torch.inference_mode()
def evaluate_condition(model, loader, device, real_idx):
    model.eval()
    probs, labels = [], []
    for x, y in loader:
        logits = model(x.to(device, non_blocking=True))
        probs.append(torch.softmax(logits.float(), dim=1).cpu())
        labels.extend(y.tolist())
    probs = torch.cat(probs).numpy()
    labels = np.array(labels)
    pred = probs.argmax(1)
    return {
        "accuracy": float(accuracy_score(labels, pred)),
        "macro_f1": float(f1_score(labels, pred, average="macro")),
        "auc": float(roc_auc_score((labels != real_idx).astype(int), 1 - probs[:, real_idx])),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=r"D:\0毕设\aid\data\processed_2k")
    ap.add_argument("--ckpt", default=r"D:\0毕设\aid\runs\convnext_both\best.pt")
    ap.add_argument("--out", default=r"D:\0毕设\aid\runs\convnext_both\robustness")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    class_names = ckpt["class_names"]
    model_args = ckpt["args"]
    real_idx = class_names.index("real")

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

    tf = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
    ])
    test_root = Path(args.data) / "test"

    results = {}
    for condition in CONDITIONS:
        ds = PerturbedDataset(test_root, tf, condition)
        loader = DataLoader(
            ds, batch_size=args.batch, shuffle=False,
            num_workers=args.workers, pin_memory=True,
        )
        metrics = evaluate_condition(model, loader, device, real_idx)
        results[condition] = metrics
        print(
            f"{condition:9s} acc {metrics['accuracy']:.4f} "
            f"macro-F1 {metrics['macro_f1']:.4f} AUC {metrics['auc']:.4f}",
            flush=True,
        )

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "robustness.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    labels = list(results.keys())
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for key, style in [("accuracy", "o-"), ("macro_f1", "s-"), ("auc", "^-")]:
        ax.plot(labels, [results[c][key] for c in labels], style, label=key)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("score")
    ax.set_title("Robustness to post-processing")
    ax.tick_params(axis="x", rotation=20)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "robustness.png", dpi=180)
    plt.close(fig)
    print(f"outputs: {out}")


if __name__ == "__main__":
    main()
