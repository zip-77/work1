import math

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def _standardize(x: torch.Tensor) -> torch.Tensor:
    mean = x.mean(dim=(-2, -1), keepdim=True)
    std = x.std(dim=(-2, -1), keepdim=True)
    return (x - mean) / (std + 1e-6)


def _dct_matrix(n: int, device, dtype) -> torch.Tensor:
    k = torch.arange(n, device=device, dtype=dtype).view(-1, 1)
    x = torch.arange(n, device=device, dtype=dtype).view(1, -1)
    mat = torch.cos(math.pi * (2 * x + 1) * k / (2 * n))
    mat[0] = mat[0] / math.sqrt(2)
    return mat * math.sqrt(2.0 / n)


class FreqBranch(nn.Module):
    """FFT log-amplitude + high-pass residual + DCT high-frequency map."""

    def __init__(self, out_dim: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, 3, 2, 1), nn.BatchNorm2d(32), nn.SiLU(),
            nn.Conv2d(32, 64, 3, 2, 1), nn.BatchNorm2d(64), nn.SiLU(),
            nn.Conv2d(64, 128, 3, 2, 1), nn.BatchNorm2d(128), nn.SiLU(),
            nn.Conv2d(128, out_dim, 3, 2, 1), nn.BatchNorm2d(out_dim), nn.SiLU(),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
        )
        self._dct_cache: dict = {}

    def _dct2(self, x: torch.Tensor) -> torch.Tensor:
        n = x.shape[-1]
        key = (n, x.device, x.dtype)
        if key not in self._dct_cache:
            self._dct_cache[key] = _dct_matrix(n, x.device, x.dtype)
        mat = self._dct_cache[key]
        return mat @ x @ mat.t()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, 3, H, W] in [0, 1]
        gray = 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]

        spec = torch.fft.fftshift(torch.fft.fft2(gray, norm="ortho"), dim=(-2, -1))
        amp = _standardize(torch.log1p(spec.abs()))

        high_pass = gray - F.avg_pool2d(gray, 5, 1, 2)
        high_pass = _standardize(high_pass)

        dct = self._dct2(gray)
        h, w = gray.shape[-2:]
        dct = dct[:, :, h // 2:, w // 2:]
        dct = F.interpolate(dct, size=(h, w), mode="bilinear", align_corners=False)
        dct = _standardize(dct)

        return self.net(torch.cat([amp, high_pass, dct], dim=1))


class DualBranchNet(nn.Module):
    def __init__(
        self,
        n_classes: int = 6,
        backbone: str = "convnext_tiny",
        feat_dim: int = 256,
        pretrained: bool = True,
        use_spatial: bool = True,
        use_freq: bool = True,
    ):
        super().__init__()
        self.use_spatial = use_spatial
        self.use_freq = use_freq
        self.feat_dim = feat_dim
        weights = "IMAGENET1K_V1" if pretrained else None

        if backbone == "convnext_tiny":
            net = torchvision.models.convnext_tiny(weights=weights)
            self.spatial = net.features
            spatial_dim = net.classifier[2].in_features
        elif backbone == "resnet18":
            net = torchvision.models.resnet18(weights=weights)
            self.spatial = nn.Sequential(*list(net.children())[:-2])
            spatial_dim = net.fc.in_features
        else:
            raise ValueError(f"unsupported backbone: {backbone}")

        self.spatial_dim = spatial_dim
        self.freq = FreqBranch(feat_dim)
        self.fuse = nn.Sequential(
            nn.Linear(spatial_dim + feat_dim, 512),
            nn.LayerNorm(512),
            nn.SiLU(),
            nn.Dropout(0.3),
        )
        self.head = nn.Linear(512, n_classes)

        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.float()
        if self.use_spatial:
            spatial_in = (x - self.mean) / self.std
            spatial_feat = self.spatial(spatial_in).mean(dim=(-2, -1))
        else:
            spatial_feat = x.new_zeros(x.size(0), self.spatial_dim)

        if self.use_freq:
            # torch.fft / dct are not reliably supported in fp16, keep this branch fp32.
            with torch.autocast(device_type=x.device.type, enabled=False):
                freq_feat = self.freq(x)
        else:
            freq_feat = x.new_zeros(x.size(0), self.feat_dim)

        feat = torch.cat([spatial_feat, freq_feat.to(spatial_feat.dtype)], dim=1)
        return self.head(self.fuse(feat))
