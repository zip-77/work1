import argparse
import io
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageFilter
from sklearn.metrics import accuracy_score, average_precision_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from model import DualBranchNet

RESAMPLE = getattr(Image, "Resampling", Image).LANCZOS


class GenImageDataset(Dataset):
    def __init__(self, root: Path, tf, condition: str, max_per_class: int = 0,
                 balance_classes: bool = False):
        self.tf = tf
        self.condition = condition
        self.samples = []
        per_class = {}
        for cls, label in [("ai", 1), ("nature", 0)]:
            files = []
            for p in sorted((root / cls).iterdir()):
                if not p.is_file() or p.stat().st_size == 0:
                    continue
                with open(p, "rb") as f:
                    head = f.read(12)
                if head.startswith(b"\x89PNG") or head[:2] == b"\xff\xd8":
                    files.append(p)
            per_class[cls] = files
        if balance_classes:
            n = min(len(per_class["ai"]), len(per_class["nature"]))
            if max_per_class > 0:
                n = min(n, max_per_class)
            per_class["ai"] = per_class["ai"][:n]
            per_class["nature"] = per_class["nature"][:n]
        else:
            for cls in per_class:
                if max_per_class > 0:
                    per_class[cls] = per_class[cls][:max_per_class]
        for cls, label in [("ai", 1), ("nature", 0)]:
            self.samples.extend((p, label) for p in per_class[cls])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, label = self.samples[index]
        img = Image.open(path).convert("RGB")
        if self.condition.startswith("jpeg"):
            q = int(self.condition[4:])
            buf = io.BytesIO()
            img.save(buf, "JPEG", quality=q)
            buf.seek(0)
            img = Image.open(buf).convert("RGB")
        elif self.condition.startswith("resize"):
            scale = float(self.condition[6:]) / 100.0
            w, h = img.size
            img = img.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.BICUBIC)
        elif self.condition.startswith("blur"):
            img = img.filter(ImageFilter.GaussianBlur(float(self.condition[4:])))
        return self.tf(img), label


@torch.inference_mode()
def evaluate(model, loader, device, real_idx):
    probs, labels = [], []
    for x, y in loader:
        logits = model(x.to(device, non_blocking=True))
        probs.append(torch.softmax(logits.float(), dim=1).cpu())
        labels.extend(y.tolist())
    probs = torch.cat(probs).numpy()
    labels = np.array(labels)
    p_fake = 1.0 - probs[:, real_idx]
    pred = (p_fake >= 0.5).astype(int)
    return {
        "n": int(len(labels)),
        "n_fake": int(labels.sum()),
        "auc": float(roc_auc_score(labels, p_fake)),
        "ap": float(average_precision_score(labels, p_fake)),
        "accuracy": float(accuracy_score(labels, pred)),
        "mean_p_fake_ai": float(p_fake[labels == 1].mean()),
        "mean_p_fake_nature": float(p_fake[labels == 0].mean()),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--root", default="data/genimage")
    ap.add_argument("--out", required=True)
    ap.add_argument("--generators", nargs="+", default=None)
    ap.add_argument("--conditions", nargs="+", default=["clean"])
    ap.add_argument("--max-per-class", type=int, default=2000)
    ap.add_argument("--balance-classes", action="store_true")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    class_names = ckpt["class_names"]
    a = ckpt["args"]
    real_idx = class_names.index("real")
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

    tf = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
    ])

    root = Path(args.root)
    gens = args.generators or sorted(p.name for p in root.iterdir() if p.is_dir())
    results = {}
    for gen in gens:
        for cond in args.conditions:
            ds = GenImageDataset(
                root / gen, tf, cond, args.max_per_class, args.balance_classes
            )
            loader = DataLoader(
                ds, batch_size=args.batch, shuffle=False,
                num_workers=args.workers, pin_memory=True,
            )
            m = evaluate(model, loader, device, real_idx)
            results.setdefault(gen, {})[cond] = m
            print(
                f"{gen:26s} {cond:8s} n={m['n']:5d} "
                f"AUC {m['auc']:.4f} AP {m['ap']:.4f} acc {m['accuracy']:.4f}",
                flush=True,
            )

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    payload = {
        "checkpoint": str(Path(args.ckpt).resolve()),
        "args": a,
        "max_per_class": args.max_per_class,
        "results": results,
    }
    (out / "metrics.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"outputs: {out}")


if __name__ == "__main__":
    main()
