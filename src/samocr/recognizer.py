from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F

from samocr.charlm import align, beam_search, load_counts
from samocr.lexicon import load_lexicon
from samocr.ready import ready
from samocr.words import Glyphs, ink_columns

HEIGHT = 40
STRIDE = 4
LM_BELOW = 0.95
LEXICON_BELOW = 0.97
SECOND_BELOW = 0.97
WIDTH_SPREAD = 1.25
MARGIN = 16
LM_TOP_K = 10


class ConvBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.branch = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, bias=False), nn.BatchNorm2d(channels), nn.GELU(),
            nn.Conv2d(channels, channels, 3, padding=1, bias=False), nn.BatchNorm2d(channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.branch(x)


class ThinBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()

        def separable() -> list[nn.Module]:
            return [nn.Conv2d(channels, channels, 3, padding=1, groups=channels, bias=False), nn.Conv2d(channels, channels, 1, bias=False),
                    nn.BatchNorm2d(channels)]

        self.branch = nn.Sequential(*separable(), nn.GELU(), *separable())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.branch(x)


def rotate(t: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    a, b = t.chunk(2, -1)
    return torch.cat([a * cos - b * sin, a * sin + b * cos], -1)


class TransformerLayer(nn.Module):
    def __init__(self, dim: int, heads: int, dropout: float):
        super().__init__()
        self.heads = heads
        self.dropout = dropout
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.attn_out = nn.Linear(dim, dim)
        self.local = nn.Conv1d(dim, dim, 7, padding=3, groups=dim)
        self.mlp = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(4 * dim, dim))

    def forward(self, x: torch.Tensor, mask: torch.Tensor, rope: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        b, n, d = x.shape
        q, k, v = self.qkv(self.norm1(x)).view(b, n, 3, self.heads, -1).permute(2, 0, 3, 1, 4)
        cos, sin = rope
        y = F.scaled_dot_product_attention(
            rotate(q, cos, sin), rotate(k, cos, sin), v,
            attn_mask=mask[:, None, None, :],
            dropout_p=self.dropout if self.training else 0.0,
        )
        x = x + self.attn_out(y.transpose(1, 2).reshape(b, n, d))
        x = x + self.local((x * mask[..., None]).transpose(1, 2)).transpose(1, 2)
        return x + self.mlp(self.norm2(x))


class LineRecognizer(nn.Module):
    def __init__(self, num_classes: int, dim: int = 320, depth: int = 6, heads: int = 5, dropout: float = 0.1,
                 channels: tuple[int, int, int] = (32, 96, 192), block: str = "full", step: int = STRIDE, high: int = HEIGHT, wide: int = HEIGHT):
        super().__init__()
        self.config = {"num_classes": num_classes, "dim": dim, "depth": depth, "heads": heads, "dropout": dropout,
                       "channels": list(channels), "block": block, "step": step, "high": high, "wide": wide}
        a, b, c = channels
        conv = ThinBlock if block == "thin" else ConvBlock
        self.stem = nn.Sequential(
            nn.Conv2d(1, a, 3, 2, 1), nn.GELU(), conv(a),
            nn.Conv2d(a, b, 3, 2, 1), conv(b), conv(b),
            nn.Conv2d(b, c, 3, (2, step // STRIDE), 1), conv(c),
        )
        self.embed = nn.Linear(c * (high // 8), dim)
        self.layers = nn.ModuleList(TransformerLayer(dim, heads, dropout) for _ in range(depth))
        self.norm = nn.LayerNorm(dim)
        self.classifier = nn.Linear(dim, num_classes + 1)

    def forward(self, x: torch.Tensor, widths: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.stem(x)
        h = self.embed(h.permute(0, 3, 1, 2).flatten(2))
        n = h.shape[1]
        step = self.config["step"]
        steps = ((widths + step - 1) // step).clamp(max=n)
        mask = torch.arange(n, device=x.device)[None] < steps[:, None]
        half = self.config["dim"] // self.config["heads"] // 2
        angle = torch.arange(n, device=x.device)[:, None] / 10000 ** (torch.arange(half, device=x.device) / half)
        rope = (angle.cos().to(h.dtype), angle.sin().to(h.dtype))
        for layer in self.layers:
            h = layer(h, mask, rope)
        return self.classifier(self.norm(h)), steps


def to_batch(images: list[np.ndarray], high: int = HEIGHT, wide: int = HEIGHT) -> tuple[torch.Tensor, torch.Tensor]:
    """Line pictures `high` pixels high, as wide as if they were `wide` pixels high, 0 white to 1 black."""
    up, rows = wide // HEIGHT, []
    for array in images:
        image = Image.fromarray(array).convert("L")
        image = image.resize((up * line_width(array), high), Image.BILINEAR)
        ink = 1 - np.asarray(image, np.float32) / 255
        rows.append(1 - ink if np.median(ink) > 0.55 else ink)
    width = max(r.shape[1] for r in rows) // up + MARGIN
    width = up * (width + -width % 16)
    batch = np.zeros((len(rows), 1, high, width), np.float32)
    for i, r in enumerate(rows):
        batch[i, 0, :, :r.shape[1]] = r
    return torch.from_numpy(batch), torch.tensor([r.shape[1] for r in rows])


def line_width(image: np.ndarray) -> int:
    return max(STRIDE * 2, round(image.shape[1] * HEIGHT / image.shape[0]))


def width_batches(widths: list[int], batch_size: int) -> list[list[int]]:
    batches: list[list[int]] = []
    for i in sorted(range(len(widths)), key=widths.__getitem__):
        if batches and len(batches[-1]) < batch_size and widths[i] <= widths[batches[-1][0]] * WIDTH_SPREAD:
            batches[-1].append(i)
        else:
            batches.append([i])
    return batches


def greedy_decode(best: np.ndarray, prob: np.ndarray, alphabet: str) -> tuple[str, float, np.ndarray]:
    keep = (best != 0) & (best != np.concatenate([[0], best[:-1]]))
    text = "".join(alphabet[i - 1] for i in best[keep])
    confidence = float(prob[keep].mean()) if keep.any() else 0.0
    return text, confidence, np.where(keep)[0]


class Recognizer:
    def __init__(self, path: str | Path, char_counts: str | Path | None = None, lexicon: str | Path | None = None,
                 device: str = "cpu", batch_size: int = 16, second: str | Path | None = None):
        checkpoint = torch.load(path, map_location=device, weights_only=True)
        self.alphabet: str = checkpoint["alphabet"]
        self.model = LineRecognizer(**checkpoint["config"])
        self.model.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in checkpoint["state_dict"].items()})
        self.model = ready(self.model.to(device))
        self.device = device
        self.batch_size = batch_size
        self.lm = load_counts(char_counts) if char_counts and Path(char_counts).exists() else None
        self.lexicon = load_lexicon(lexicon) if lexicon and Path(lexicon).exists() else None
        self.second = Recognizer(second, device=device, batch_size=batch_size) if second else None

    def _with_lm(self, logp: torch.Tensor, plain: tuple[str, float, np.ndarray], alphabet: str) -> tuple[str, float, np.ndarray]:
        top, ids = logp.topk(min(LM_TOP_K, logp.shape[1]), -1)
        text = beam_search(ids.numpy(), top.numpy(), alphabet, self.lm)
        if not text.strip() or text == plain[0]:
            return plain
        full = logp.numpy()
        positions = align(text, full, alphabet)
        confidence = float(np.exp([full[t, alphabet.index(c) + 1] for t, c in zip(positions, text)]).mean())
        return text, confidence, positions

    def _look(self, images: list[np.ndarray], indices: list[int]) -> dict:
        seen = {}
        for part in width_batches([line_width(images[i]) for i in indices], self.batch_size):
            part = [indices[k] for k in part]
            x, widths = to_batch([images[i] for i in part], self.model.config["high"], self.model.config["wide"])
            logits, steps = self.model(x.to(self.device), widths.to(self.device))
            probs = logits.float().softmax(-1)
            prob, best = probs.max(-1)
            probs = probs.cpu().numpy()
            for row, (i, b, p, n) in enumerate(zip(part, best.cpu().numpy(), prob.cpu().numpy(), steps.tolist())):
                line = (probs[row, :n], x[row, 0].numpy(), int(widths[row]), images[i].shape[1])
                seen[i] = (greedy_decode(b[:n], p[:n], self.alphabet), logits[row, :n], line, self)
        return seen

    def recognize(self, images: list[np.ndarray]) -> list[tuple[str, float]]:
        return [(text, confidence) for text, confidence, *_ in self.read(images)]

    @torch.no_grad()
    def read(self, images: list[np.ndarray]) -> list[tuple[str, float, Glyphs]]:
        nothing = Glyphs("", np.zeros(0), np.zeros(0), np.zeros(0, bool))
        results: list[tuple[str, float, Glyphs]] = [("", 0.0, nothing)] * len(images)
        seen = self._look(images, list(range(len(images))))
        unsure = [i for i, look in seen.items() if look[0][1] < SECOND_BELOW] if self.second is not None else []
        if unsure:
            for i, look in self.second._look(images, unsure).items():
                if look[0][1] > seen[i][0][1]:
                    seen[i] = look
        doubtful = []
        for i, (result, logits, line, reader) in seen.items():
            if result[0] and result[1] < max(LM_BELOW if self.lm else 0, LEXICON_BELOW if self.lexicon else 0):
                doubtful.append((i, result, logits.float().log_softmax(-1).cpu(), line, reader))
            results[i] = (result[0], result[1], reader._glyphs(result, *line))
        words = self.lexicon.of(self.lexicon.language([t for t, c, _ in results if c >= LEXICON_BELOW])) if doubtful and self.lexicon else None
        for i, result, logp, line, reader in doubtful:
            if self.lm is not None and result[1] < LM_BELOW:
                result = self._with_lm(logp, result, reader.alphabet)
            if words is not None and result[1] < LEXICON_BELOW:
                result = (words.correct(result[0], logp, reader.alphabet, result[2]), result[1], result[2])
            results[i] = (result[0], result[1], reader._glyphs(result, *line))
        return results

    def _glyphs(self, result: tuple[str, float, np.ndarray], probs: np.ndarray, image: np.ndarray, width: int, crop_width: int) -> Glyphs:
        text, positions = result[0], np.asarray(result[2], int)
        if len(positions) != len(text):
            positions = positions[np.round(np.linspace(0, len(positions) - 1, len(text))).astype(int)] if len(positions) else np.zeros(len(text), int)
        letters = probs[positions, [self.alphabet.find(c) + 1 for c in text]] if len(text) else np.zeros(0)
        step = self.model.config["step"]
        return Glyphs(text, step * positions + step / 2, letters, ink_columns(image[:, :width]), crop_width / width)
