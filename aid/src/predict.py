import argparse
import json
from pathlib import Path

import matplotlib.cm as cm
import numpy as np
import torch
from PIL import Image
from torchvision import transforms

from model import DualBranchNet

RESAMPLE = getattr(Image, "Resampling", Image).LANCZOS


def fft_heatmap(img: Image.Image) -> Image.Image:
    gray = np.asarray(img.convert("L"), dtype=np.float32)
    spec = np.fft.fftshift(np.fft.fft2(gray))
    amp = np.log1p(np.abs(spec))
    amp = (amp - amp.min()) / (amp.max() - amp.min() + 1e-8)
    heat = (cm.jet(amp)[..., :3] * 255).astype(np.uint8)
    heat = np.asarray(Image.fromarray(heat).resize(img.size, RESAMPLE))
    base = np.asarray(img.convert("RGB"), dtype=np.float32)
    return Image.fromarray((0.55 * base + 0.45 * heat).astype(np.uint8))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=r"D:\0毕设\aid\runs\dual_2k\best.pt")
    ap.add_argument("--image", required=True)
    ap.add_argument("--out", default=r"D:\0毕设\aid\runs\predict")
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
    model.eval()

    image = Image.open(args.image).convert("RGB")
    tf = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
    ])
    x = tf(image).unsqueeze(0).to(device)

    with torch.inference_mode():
        probs = torch.softmax(model(x).float(), dim=1)[0].cpu().numpy()

    real_idx = class_names.index("real")
    top = probs.argsort()[::-1]
    result = {
        "image": str(Path(args.image).resolve()),
        "is_fake": bool(probs[real_idx] < 0.5),
        "real_probability": float(probs[real_idx]),
        "fake_probability": float(1.0 - probs[real_idx]),
        "predicted": class_names[int(top[0])],
        "top3": [
            {"class": class_names[int(i)], "probability": float(probs[i])}
            for i in top[:3]
        ],
    }

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "prediction.json", "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    fft_heatmap(image).save(out / "heatmap.png")

    print(json.dumps(result, ensure_ascii=False, indent=2))
    print(f"outputs: {out}")


if __name__ == "__main__":
    main()
