"""Rows that title a section inside a table: a one-dimensional U-Net over the pieces of text of a table, in reading order."""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

IN_TABLE, HEADER, SECTION, FIRST_LINE = range(4)


class Norm(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.w = nn.Parameter(torch.ones(width))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.float().pow(2).mean(1, keepdim=True) + 1e-6).to(x.dtype) * self.w[None, :, None]


class Conv(nn.Module):
    def __init__(self, a: int, b: int, k: int = 5):
        super().__init__()
        self.n1, self.c1 = Norm(a), nn.Conv1d(a, b, k, padding=k // 2)
        self.n2, self.c2 = Norm(b), nn.Conv1d(b, b, k, padding=k // 2)
        self.skip = nn.Conv1d(a, b, 1) if a != b else nn.Identity()

    def forward(self, x: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
        h = self.c1(F.gelu(self.n1(x))) * m
        h = self.c2(F.gelu(self.n2(h))) * m
        return h + self.skip(x) * m


class SectionNet(nn.Module):
    """Of each piece of text: whether it is in the table, in the column header, in a row that titles a section, on the first line."""

    def __init__(self, seen: int = 76, widths: tuple = (128, 160, 192, 256, 256, 320), text: int = 16, attn: int = 0, outs: int = 4,
                 vocab: int = 4096):
        super().__init__()
        w = tuple(widths)
        self.config = {"seen": seen, "widths": w, "text": text, "attn": attn, "outs": outs, "vocab": vocab}
        self.inp = nn.Sequential(nn.Linear(seen + 4, w[0]), nn.GELU(), nn.Linear(w[0], w[0]))
        self.word = nn.ModuleList(nn.Embedding(vocab, text, padding_idx=0) for _ in range(2))
        self.words = nn.Linear(2 * text, w[0])
        self.down = nn.ModuleList(Conv(w[max(0, i - 1)], b) for i, b in enumerate(w))
        self.bottom = Conv(w[-1], w[-1])
        self.wide = None
        if attn:
            layer = nn.TransformerEncoderLayer(w[-1], 8, 2 * w[-1], 0.1, batch_first=True, norm_first=True)
            self.wide = nn.TransformerEncoder(layer, attn, enable_nested_tensor=False)
        self.rise = nn.ModuleList(nn.ConvTranspose1d(w[i + 1], w[i], 2, 2) for i in range(len(w) - 1))
        self.up = nn.ModuleList(Conv(2 * w[i], w[i]) for i in range(len(w) - 1))
        self.out = nn.Sequential(nn.Linear(w[0], w[0]), nn.GELU(), nn.Linear(w[0], outs))
        self.many = 2 ** (len(w) - 1)

    def forward(self, feats: torch.Tensor, line: torch.Tensor, mask: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
        first = torch.ones_like(line, dtype=torch.bool)
        first[:, 1:] = line[:, 1:] != line[:, :-1]
        last = torch.ones_like(first)
        last[:, :-1] = first[:, 1:]
        n = feats.shape[1]
        k = torch.arange(n, device=line.device)[None].expand_as(line)
        start = torch.where(first, k, 0).cummax(1).values
        where = [first[..., None].float(), last[..., None].float(), ((k - start).clamp(max=12) / 12)[..., None], (line.float() / 40)[..., None]]
        x = self.inp(torch.cat([feats, *where], -1)) + self.words(torch.cat([e(ids[..., j]) for j, e in enumerate(self.word)], -1))
        pad = -n % self.many
        x, m = F.pad(x.transpose(1, 2), (0, pad)), F.pad(mask.float(), (0, pad))[:, None]
        x = x * m
        skips, masks = [], []
        for i, conv in enumerate(self.down):
            if i:
                x, m = F.max_pool1d(x, 2), F.max_pool1d(m, 2)
                x = x * m
            x = conv(x, m)
            skips.append(x)
            masks.append(m)
        x = self.bottom(x, m)
        if self.wide is not None:
            x = self.wide(x.transpose(1, 2), src_key_padding_mask=m[:, 0] < 0.5).transpose(1, 2) * m
        for i in reversed(range(len(self.up))):
            x = self.up[i](torch.cat([self.rise[i](x) * masks[i], skips[i]], 1), masks[i])
        return self.out(x.transpose(1, 2)[:, :n])


def load(saved: dict) -> SectionNet:
    net = SectionNet(**saved["config"])
    net.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in saved["state"].items()})
    return net.eval()
