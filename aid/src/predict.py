import argparse
import json
from pathlib import Path

import matplotlib.cm as cm
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

from model import DualBranchNet

RESAMPLE = getattr(Image, "Resampling", Image).LANCZOS
EVAL_TF = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
])


def spectrum_overlay(img: Image.Image) -> Image.Image:
    """Input spectrum, NOT a model explanation."""
    gray = np.asarray(img.convert("L"), dtype=np.float32) / 255.0
    spec = np.fft.fftshift(np.fft.fft2(gray))
    amp = np.log1p(np.abs(spec))
    amp = (amp - amp.min()) / (amp.max() - amp.min() + 1e-8)
    heat = (cm.jet(amp)[..., :3] * 255).astype(np.uint8)
    heat = np.asarray(Image.fromarray(heat).resize(img.size, RESAMPLE))
    base = np.asarray(img.convert("RGB"), dtype=np.float32)
    return Image.fromarray((0.55 * base + 0.45 * heat).astype(np.uint8))


def overlay_cam(img: Image.Image, cam: np.ndarray) -> Image.Image:
    heat = (cm.jet(cam)[..., :3] * 255).astype(np.uint8)
    base = np.asarray(img.resize((224, 224), RESAMPLE), dtype=np.float32)
    return Image.fromarray((0.55 * base + 0.45 * heat).astype(np.uint8))


def predict_with_cam(model, x: torch.Tensor, target: str):
    if target == "freq" and model.use_freq:
        layer = model.freq.net[9]
        layer_name = "freq_branch_last_conv"
    else:
        layer = model.spatial[-1]
        layer_name = "spatial_branch_last_block"

    store = {}

    def forward_hook(_module, _inputs, output):
        store["act"] = output.detach()

    def backward_hook(_module, _grad_input, grad_output):
        store["grad"] = grad_output[0].detach()

    h1 = layer.register_forward_hook(forward_hook)
    h2 = layer.register_full_backward_hook(backward_hook)
    try:
        model.zero_grad(set_to_none=True)
        logits = model(x)
        probs = torch.softmax(logits.float(), dim=1)[0].detach()
        pred = int(probs.argmax())
        logits[0, pred].backward()
        act = store["act"]
        grad = store["grad"]
        weights = grad.mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((weights * act).sum(dim=1))[0]
        cam = F.interpolate(
            cam[None, None], size=(224, 224), mode="bilinear", align_corners=False
        )[0, 0]
        cam = cam.cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    finally:
        h1.remove()
        h2.remove()
    return probs.cpu().numpy(), cam, layer_name


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=r"D:\0毕设\aid\runs\convnext_legacy_robust\best.pt")
    ap.add_argument("--image", required=True)
    ap.add_argument("--out", default=r"D:\0毕设\aid\runs\predict")
    ap.add_argument(
        "--cam-target", default="auto", choices=["auto", "freq", "spatial"],
        help="Grad-CAM target branch; auto uses frequency when available",
    )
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
    base = EVAL_TF(image)
    x = transforms.ToTensor()(base).unsqueeze(0).to(device)

    target = args.cam_target
    if target == "auto":
        target = "freq" if model.use_freq else "spatial"
    with torch.enable_grad():
        probs, cam, layer_name = predict_with_cam(model, x, target)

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
        "explanation": {
            "method": "grad_cam",
            "target": target,
            "layer": layer_name,
            "image": "gradcam.png",
        },
        "spectrum": "spectrum.png",
    }

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "prediction.json", "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    overlay_cam(base, cam).save(out / "gradcam.png")
    spectrum_overlay(base).save(out / "spectrum.png")

    print(json.dumps(result, ensure_ascii=False, indent=2))
    print(f"outputs: {out}")


if __name__ == "__main__":
    main()
