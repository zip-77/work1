import torch

from model import DualBranchNet

for backbone in ["convnext_tiny", "resnet18"]:
    model = DualBranchNet(n_classes=6, backbone=backbone, pretrained=False)
    model.eval()
    x = torch.rand(2, 3, 224, 224)
    with torch.inference_mode():
        y = model(x)
    print(backbone, tuple(y.shape), float(y.sum()))

for branch in ["both", "spatial", "freq"]:
    model = DualBranchNet(
        n_classes=6, backbone="resnet18", pretrained=False,
        use_spatial=branch != "freq", use_freq=branch != "spatial",
    )
    model.eval()
    with torch.inference_mode():
        y = model(torch.rand(2, 3, 224, 224))
    print(branch, tuple(y.shape))

for freq_mode in ["legacy", "laplacian", "laplacian_srm", "guided", "block_dct"]:
    model = DualBranchNet(
        n_classes=6, backbone="resnet18", pretrained=False,
        freq_mode=freq_mode, fusion="gated", use_aux=True, freq_l2=True,
    )
    model.eval()
    with torch.inference_mode():
        y, aux = model(torch.rand(2, 3, 224, 224), return_aux=True)
    print(freq_mode, tuple(y.shape), tuple(aux.shape))
