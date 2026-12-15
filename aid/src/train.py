import argparse
import csv
import io
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from model import DualBranchNet


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class JPEGCompression:
    def __init__(self, quality=(30, 100), p: float = 0.5):
        self.quality = quality
        self.p = p

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() >= self.p:
            return img
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=random.randint(*self.quality))
        buf.seek(0)
        return Image.open(buf).convert("RGB")


def build_loaders(data_dir: Path, batch: int, workers: int, aug: str = "basic"):
    if aug == "robust":
        train_tf = transforms.Compose([
            transforms.RandomResizedCrop(224, scale=(0.6, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomApply(
                [transforms.GaussianBlur(3, sigma=(0.1, 2.0))], p=0.3
            ),
            JPEGCompression(quality=(30, 100), p=0.5),
            transforms.ToTensor(),
        ])
    else:
        train_tf = transforms.Compose([
            transforms.RandomResizedCrop(224, scale=(0.7, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(0.2, 0.2, 0.2),
            transforms.ToTensor(),
        ])
    eval_tf = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
    ])

    train_ds = datasets.ImageFolder(data_dir / "train", transform=train_tf)
    val_ds = datasets.ImageFolder(data_dir / "val", transform=eval_tf)

    train_loader = DataLoader(
        train_ds, batch_size=batch, shuffle=True, num_workers=workers,
        pin_memory=True, drop_last=True, persistent_workers=workers > 0,
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch, shuffle=False, num_workers=workers,
        pin_memory=True, persistent_workers=workers > 0,
    )
    return train_ds, val_ds, train_loader, val_loader


@torch.inference_mode()
def evaluate(model, loader, criterion, device):
    model.eval()
    losses, y_true, y_pred = [], [], []
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        logits = model(x)
        losses.append(criterion(logits, y).item() * y.size(0))
        y_true.extend(y.cpu().tolist())
        y_pred.extend(logits.argmax(1).cpu().tolist())
    n = len(y_true)
    return (
        sum(losses) / max(n, 1),
        accuracy_score(y_true, y_pred),
        f1_score(y_true, y_pred, average="macro"),
        y_true,
        y_pred,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=r"D:\0毕设\aid\data\processed_2k")
    ap.add_argument("--out", default=r"D:\0毕设\aid\runs\dual_2k")
    ap.add_argument("--backbone", default="convnext_tiny", choices=["convnext_tiny", "resnet18"])
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--branch", default="both", choices=["both", "spatial", "freq"])
    ap.add_argument("--aug", default="basic", choices=["basic", "robust"])
    ap.add_argument(
        "--freq-mode", default="legacy",
        choices=["legacy", "laplacian", "laplacian_srm", "guided", "block_dct"],
    )
    ap.add_argument("--fusion", default="concat", choices=["concat", "gated"])
    ap.add_argument("--aux-weight", type=float, default=0.0)
    ap.add_argument("--freq-l2", action="store_true")
    args = ap.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}")
    if device.type == "cuda":
        print(f"gpu: {torch.cuda.get_device_name(0)}")

    data_dir = Path(args.data)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_ds, val_ds, train_loader, val_loader = build_loaders(
        data_dir, args.batch, args.workers, aug=args.aug
    )
    print(f"classes: {train_ds.class_to_idx}")
    print(f"train: {len(train_ds)}, val: {len(val_ds)}")
    print(
        f"model: backbone={args.backbone} branch={args.branch} "
        f"freq_mode={args.freq_mode} fusion={args.fusion} "
        f"aux_weight={args.aux_weight} freq_l2={args.freq_l2} aug={args.aug}"
    )

    model = DualBranchNet(
        n_classes=len(train_ds.classes),
        backbone=args.backbone,
        pretrained=not args.no_pretrained,
        use_spatial=args.branch != "freq",
        use_freq=args.branch != "spatial",
        freq_mode=args.freq_mode,
        fusion=args.fusion,
        use_aux=args.aux_weight > 0,
        freq_l2=args.freq_l2,
    ).to(device)

    backbone_params = [p for n, p in model.named_parameters() if n.startswith("spatial.")]
    other_params = [p for n, p in model.named_parameters() if not n.startswith("spatial.")]
    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": args.lr * 0.1},
            {"params": other_params, "lr": args.lr},
        ],
        weight_decay=0.05,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)

    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)

    with open(out_dir / "args.json", "w", encoding="utf-8") as f:
        json.dump(vars(args), f, ensure_ascii=False, indent=2)
    with open(out_dir / "classes.json", "w", encoding="utf-8") as f:
        json.dump(train_ds.class_to_idx, f, ensure_ascii=False, indent=2)

    log_path = out_dir / "log.csv"
    with open(log_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "epoch", "lr", "train_loss", "train_acc",
            "val_loss", "val_acc", "val_macro_f1", "seconds",
        ])

    best_f1 = -1.0
    best_epoch = -1
    bad_epochs = 0

    for epoch in range(1, args.epochs + 1):
        model.train()
        start = time.time()
        losses, y_true, y_pred = [], [], []

        for x, y in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                if model.use_aux:
                    logits, aux_logits = model(x, return_aux=True)
                    loss_main = criterion(logits, y)
                    loss = loss_main + args.aux_weight * criterion(aux_logits, y)
                else:
                    logits = model(x)
                    loss_main = criterion(logits, y)
                    loss = loss_main
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()

            losses.append(loss_main.item() * y.size(0))
            y_true.extend(y.detach().cpu().tolist())
            y_pred.extend(logits.argmax(1).detach().cpu().tolist())

        train_loss = sum(losses) / len(y_true)
        train_acc = accuracy_score(y_true, y_pred)
        val_loss, val_acc, val_f1, _, _ = evaluate(model, val_loader, criterion, device)
        scheduler.step()

        elapsed = time.time() - start
        lr = optimizer.param_groups[0]["lr"]
        with open(log_path, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([
                epoch, f"{lr:.8f}", f"{train_loss:.5f}", f"{train_acc:.5f}",
                f"{val_loss:.5f}", f"{val_acc:.5f}", f"{val_f1:.5f}", f"{elapsed:.1f}",
            ])

        print(
            f"epoch {epoch:02d}/{args.epochs} | train loss {train_loss:.4f} acc {train_acc:.4f} "
            f"| val loss {val_loss:.4f} acc {val_acc:.4f} f1 {val_f1:.4f} | {elapsed:.1f}s"
        )

        if val_f1 > best_f1:
            best_f1 = val_f1
            best_epoch = epoch
            bad_epochs = 0
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "class_names": train_ds.classes,
                    "class_to_idx": train_ds.class_to_idx,
                    "args": vars(args),
                    "epoch": epoch,
                    "val_acc": val_acc,
                    "val_macro_f1": val_f1,
                },
                out_dir / "best.pt",
            )
            print(f"  saved best.pt (val macro-F1 {val_f1:.4f})")
        else:
            bad_epochs += 1
            if bad_epochs >= args.patience:
                print(f"early stopping at epoch {epoch}")
                break

    torch.save(
        {
            "model_state": model.state_dict(),
            "class_names": train_ds.classes,
            "class_to_idx": train_ds.class_to_idx,
            "args": vars(args),
            "epoch": epoch,
            "val_acc": val_acc,
            "val_macro_f1": val_f1,
        },
        out_dir / "last.pt",
    )
    print(f"done. best epoch {best_epoch}, best val macro-F1 {best_f1:.4f}")
    print(f"outputs: {out_dir}")


if __name__ == "__main__":
    main()
