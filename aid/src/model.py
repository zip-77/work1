import math

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

LAPLACIAN_4 = (0.0, -1.0, 0.0, -1.0, 4.0, -1.0, 0.0, -1.0, 0.0)

SRM_KERNELS = (
    0, 0, 0, 0, 0,
    0, 0, 0, 0, 0,
    0, 1, -2, 1, 0,
    0, 0, 0, 0, 0,
    0, 0, 0, 0, 0,

    0, 0, 0, 0, 0,
    0, 0, 1, 0, 0,
    0, 0, -2, 0, 0,
    0, 0, 1, 0, 0,
    0, 0, 0, 0, 0,

    0, 0, 0, 0, 0,
    0, -1, 2, -1, 0,
    0, 2, -4, 2, 0,
    0, -1, 2, -1, 0,
    0, 0, 0, 0, 0,
)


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
    """FFT log-amplitude + high-pass residual + DCT high-frequency map.

    freq_mode:
      legacy        FFT + box high-pass + global DCT (original implementation)
      laplacian     FFT + 4-neighbour Laplacian + global DCT
      laplacian_srm FFT + Laplacian + global DCT + 3 SRM high-pass filters
      guided        FFT + self-guided-filter detail + global DCT
      block_dct     FFT + Laplacian + AIDE-style block-level DCT low/high maps
    """

    IN_CHANNELS = {
        "legacy": 3,
        "laplacian": 3,
        "laplacian_srm": 6,
        "guided": 3,
        "block_dct": 4,
    }

    def __init__(self, out_dim: int = 256, freq_mode: str = "legacy"):
        super().__init__()
        if freq_mode not in self.IN_CHANNELS:
            raise ValueError(f"unsupported freq_mode: {freq_mode}")
        self.freq_mode = freq_mode

        in_ch = self.IN_CHANNELS[freq_mode]
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, 32, 3, 2, 1), nn.BatchNorm2d(32), nn.SiLU(),
            nn.Conv2d(32, 64, 3, 2, 1), nn.BatchNorm2d(64), nn.SiLU(),
            nn.Conv2d(64, 128, 3, 2, 1), nn.BatchNorm2d(128), nn.SiLU(),
            nn.Conv2d(128, out_dim, 3, 2, 1), nn.BatchNorm2d(out_dim), nn.SiLU(),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
        )
        self.register_buffer(
            "lap_kernel",
            torch.tensor(LAPLACIAN_4, dtype=torch.float32).view(1, 1, 3, 3),
            persistent=False,
        )
        self.register_buffer(
            "srm_kernel",
            torch.tensor(SRM_KERNELS, dtype=torch.float32).view(3, 1, 5, 5),
            persistent=False,
        )
        self._dct_cache: dict = {}

    def _dct2(self, x: torch.Tensor) -> torch.Tensor:
        n = x.shape[-1]
        key = (n, x.device, x.dtype)
        if key not in self._dct_cache:
            self._dct_cache[key] = _dct_matrix(n, x.device, x.dtype)
        mat = self._dct_cache[key]
        return mat @ x @ mat.t()

    def _block_dct_maps(self, gray: torch.Tensor, patch: int = 16):
        b, _, h, w = gray.shape
        gh, gw = h // patch, w // patch
        x = gray[:, :, :gh * patch, :gw * patch]
        patches = F.unfold(x, kernel_size=patch, stride=patch).transpose(1, 2)
        patches = patches.view(b, -1, patch, patch)
        key = (patch, gray.device, gray.dtype)
        if key not in self._dct_cache:
            self._dct_cache[key] = _dct_matrix(patch, gray.device, gray.dtype)
        mat = self._dct_cache[key]
        coeff = mat @ patches @ mat.t()
        energy = torch.log1p(coeff.abs())
        idx = torch.arange(patch, device=gray.device)
        s = idx[:, None] + idx[None, :]
        low_mask = (s < patch // 2).to(energy.dtype)
        high_mask = (s >= patch).to(energy.dtype)
        low = (energy * low_mask).sum((-2, -1)) / low_mask.sum()
        high = (energy * high_mask).sum((-2, -1)) / high_mask.sum()
        low = F.interpolate(
            low.view(b, 1, gh, gw), size=(h, w), mode="bilinear", align_corners=False
        )
        high = F.interpolate(
            high.view(b, 1, gh, gw), size=(h, w), mode="bilinear", align_corners=False
        )
        return _standardize(low), _standardize(high)

    def _guided_filter(self, x: torch.Tensor, radius: int = 4, eps: float = 1e-2):
        kernel = 2 * radius + 1
        mean = F.avg_pool2d(x, kernel, 1, radius)
        mean_sq = F.avg_pool2d(x * x, kernel, 1, radius)
        var = mean_sq - mean * mean
        a = var / (var + eps)
        b = mean - a * mean
        return F.avg_pool2d(a * x + b, kernel, 1, radius)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, 3, H, W] in [0, 1]
        gray = 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]

        spec = torch.fft.fftshift(torch.fft.fft2(gray, norm="ortho"), dim=(-2, -1))
        amp = _standardize(torch.log1p(spec.abs()))

        if self.freq_mode == "block_dct":
            high_pass = _standardize(F.conv2d(gray, self.lap_kernel, padding=1))
            block_low, block_high = self._block_dct_maps(gray)
            return self.net(torch.cat([amp, high_pass, block_low, block_high], dim=1))

        if self.freq_mode == "legacy":
            high_pass = gray - F.avg_pool2d(gray, 5, 1, 2)
        elif self.freq_mode == "guided":
            high_pass = gray - self._guided_filter(gray)
        else:
            high_pass = F.conv2d(gray, self.lap_kernel, padding=1)
        high_pass = _standardize(high_pass)

        dct = self._dct2(gray)
        h, w = gray.shape[-2:]
        dct = dct[:, :, h // 2:, w // 2:]
        dct = F.interpolate(dct, size=(h, w), mode="bilinear", align_corners=False)
        dct = _standardize(dct)

        parts = [amp, high_pass, dct]
        if self.freq_mode == "laplacian_srm":
            srm = F.conv2d(gray, self.srm_kernel, padding=2)
            parts.append(_standardize(srm))

        return self.net(torch.cat(parts, dim=1))


class DualBranchNet(nn.Module):
    def __init__(
        self,
        n_classes: int = 6,
        backbone: str = "convnext_tiny",
        feat_dim: int = 256,
        pretrained: bool = True,
        use_spatial: bool = True,
        use_freq: bool = True,
        freq_mode: str = "legacy",
        fusion: str = "concat",
        use_aux: bool = False,
        freq_l2: bool = False,
    ):
        super().__init__()
        if fusion not in ("concat", "gated"):
            raise ValueError(f"unsupported fusion: {fusion}")
        self.use_spatial = use_spatial
        self.use_freq = use_freq
        self.feat_dim = feat_dim
        self.fusion = fusion
        self.use_aux = use_aux and use_freq
        self.freq_l2 = freq_l2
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
        self.freq = FreqBranch(feat_dim, freq_mode=freq_mode)

        if fusion == "gated":
            self.proj_s = nn.Linear(spatial_dim, feat_dim)
            self.proj_f = nn.Linear(feat_dim, feat_dim)
            self.gate = nn.Sequential(
                nn.Linear(feat_dim * 2, feat_dim),
                nn.SiLU(),
                nn.Linear(feat_dim, feat_dim),
                nn.Sigmoid(),
            )
            self.fuse = nn.Sequential(
                nn.LayerNorm(feat_dim),
                nn.SiLU(),
                nn.Dropout(0.3),
            )
            self.head = nn.Linear(feat_dim, n_classes)
        else:
            self.fuse = nn.Sequential(
                nn.Linear(spatial_dim + feat_dim, 512),
                nn.LayerNorm(512),
                nn.SiLU(),
                nn.Dropout(0.3),
            )
            self.head = nn.Linear(512, n_classes)

        self.aux_head = nn.Linear(feat_dim, n_classes) if self.use_aux else None

        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))

    def forward(self, x: torch.Tensor, return_aux: bool = False):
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
            if self.freq_l2:
                freq_feat = F.normalize(freq_feat, dim=1)
        else:
            freq_feat = x.new_zeros(x.size(0), self.feat_dim)

        aux_logits = self.aux_head(freq_feat) if self.use_aux else None

        if self.fusion == "gated":
            if self.use_spatial and self.use_freq:
                s = self.proj_s(spatial_feat)
                f = self.proj_f(freq_feat)
                gate = self.gate(torch.cat([s, f], dim=1))
                feat = gate * s + (1.0 - gate) * f
            elif self.use_spatial:
                feat = self.proj_s(spatial_feat)
            else:
                feat = self.proj_f(freq_feat)
        else:
            feat = torch.cat([spatial_feat, freq_feat.to(spatial_feat.dtype)], dim=1)

        logits = self.head(self.fuse(feat))
        if return_aux:
            return logits, aux_logits
        return logits
