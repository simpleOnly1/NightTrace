"""FourierDepth: frozen NightTrace DAV2-L with directional and spectral residuals.
Shift inspiration: Dilizlr/Fourier-RWKV. Local FFT inspiration: kkkls/fftformer.
"""
import os
import sys
from pathlib import Path

import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("NIGHTTRACE", HERE.parent)).resolve()
sys.path.insert(0, str(ROOT))
from models.depth_net import DepthNet, preprocess, inverse_to_depth


def zero(layer):
    nn.init.zeros_(layer.weight)
    if layer.bias is not None:
        nn.init.zeros_(layer.bias)
    return layer


class DGM(nn.Module):
    """Symmetric deformable axes yield paired first and second differences."""
    def __init__(self, c=1024, d=64):
        super().__init__()
        self.reduce = nn.Sequential(nn.LayerNorm(c), nn.Linear(c, d))
        self.offsets = zero(nn.Conv2d(d, 4, 3, padding=1))
        self.mix = nn.Sequential(nn.Conv2d(5*d, d, 1), nn.GELU(),
                                 zero(nn.Conv2d(d, c, 1)))

    def forward(self, tokens, h, w):
        b, _, c = tokens.shape
        z = self.reduce(tokens).transpose(1, 2).reshape(b, -1, h, w)
        delta = self.offsets(z)
        with torch.autocast("cuda", enabled=False):
            yy, xx = torch.meshgrid(torch.arange(h, device=z.device),
                                    torch.arange(w, device=z.device), indexing="ij")
            p = torch.stack((xx, yy), -1).float() + 0.5
            scale = p.new_tensor([2./w, 2./h])
            dx, dy = (0.75 * delta.float().tanh()).permute(0, 2, 3, 1).chunk(2, -1)
            dx = dx + p.new_tensor([1., 0.])
            dy = dy + p.new_tensor([0., 1.])
            f = z.float()
            def sample(v):
                return F.grid_sample(f, (p + v)*scale - 1, padding_mode="border",
                                     align_corners=False)
            r, l, u, v = map(sample, (dx, -dx, -dy, dy))
            features = torch.cat((f, r-l, v-u, r+l-2*f, u+v-2*f), 1)
        return tokens + self.mix(features.to(z.dtype)).flatten(2).transpose(1, 2)


class CSR(nn.Module):
    """Cross-layer spectral coherence pooled across channel groups per window."""
    def __init__(self, c=256, d=32, window=8):
        super().__init__()
        self.window = window
        self.q = nn.Conv2d(c, d, 1, bias=False)
        self.kv = nn.Conv2d(c, 2*d, 1, bias=False)
        self.gain = nn.Parameter(torch.ones(1, d, 1, 1, window, window//2+1))
        self.out = zero(nn.Conv2d(d, c, 1))

    def forward(self, deep, skip):
        b, _, h, w = skip.shape
        n = self.window
        q = self.q(deep)
        k, v = self.kv(skip).chunk(2, 1)
        with torch.autocast("cuda", enabled=False):
            def spectrum(x):
                x = F.pad(x.float(), (0, -w % n, 0, -h % n), mode="replicate")
                x = x.unfold(2, n, n).unfold(3, n, n).contiguous()
                return torch.fft.rfft2(x, norm="ortho")
            qf, kf, vf = map(spectrum, (q, k, v))
            cross = (qf * kf.conj()).mean(1, keepdim=True)
            power = qf.abs().square().mean(1, True) * kf.abs().square().mean(1, True)
            coh = (cross.abs().square() / (power + 1e-8)).clamp(0, 1)
            gate = torch.sigmoid(self.gain * (2*coh-1))
            y = torch.fft.irfft2(vf * gate, s=(n,n), norm="ortho")
            y = y.permute(0,1,2,4,3,5).flatten(4,5).flatten(2,3)
        return skip + self.out(y[:, :, :h, :w].to(skip.dtype))


class FourierDepth(nn.Module):
    def __init__(self, weights, input_size=518, inverse_epsilon=1e-3, **kwargs):
        super().__init__()
        self.base = DepthNet(weights=weights, input_size=input_size,
                             freeze_encoder=True, train_dpt=False,
                             inverse_epsilon=inverse_epsilon).requires_grad_(False).eval()
        self.delta = nn.ModuleDict({
            "dgm": nn.ModuleList(DGM() for _ in range(3)),
            "csr": nn.ModuleList(CSR() for _ in range(3)),
        })
        self.size = input_size
        self.eps = inverse_epsilon

    def train(self, mode=True):
        super().train(mode)
        self.base.eval()
        return self

    def forward(self, rgb):
        x = preprocess(rgb, self.size)
        h, w = x.shape[-2]//14, x.shape[-1]//14
        enc = self.base.net.pretrained
        t = enc.prepare_tokens_with_masks(x)
        prefix = 1 + enc.num_register_tokens
        taps = (4, 11, 17, 23)
        assert len(enc.blocks) == 24, "Expected unchunked DAV2 ViT-L"
        head = self.base.net.depth_head
        s = head.scratch
        layers = []
        for i, block in enumerate(enc.blocks):
            if torch.is_grad_enabled() and t.requires_grad:
                t = checkpoint(block, t, use_reentrant=False)
            else:
                t = block(t)
            if i not in taps:
                continue
            j = len(layers)
            if j < 3:
                patches = self.delta["dgm"][j](t[:, prefix:], h, w)
                t = torch.cat((t[:, :prefix], patches), 1)
            f = enc.norm(t)[:, prefix:].transpose(1, 2).reshape(len(rgb), -1, h, w)
            f = head.resize_layers[j](head.projects[j](f))
            layers.append(getattr(s, f"layer{j+1}_rn")(f))
        p = s.refinenet4(layers[3], size=layers[2].shape[-2:])
        for j in (2, 1, 0):
            skip = self.delta["csr"][j](p, layers[j])
            options = {"size": layers[j-1].shape[-2:]} if j else {}
            p = getattr(s, f"refinenet{j+1}")(p, skip, **options)
        p = F.interpolate(s.output_conv1(p), (14*h, 14*w), mode="bilinear",
                          align_corners=True)
        raw = F.interpolate(s.output_conv2(p).float(), rgb.shape[-2:],
                            mode="bilinear", align_corners=False)
        return {"raw_relative": raw, "relative_depth": inverse_to_depth(raw, self.eps)}
