"""
ar_transformer.py — Route 2 autoregressive InkTransformer (EXPERIMENTAL, never trained: no models/route2).
Exports CharVocab, which is also the vocab of the current v1 DiffInk pipeline (generate_route2 uses it).

Text-conditioned, style-conditioned autoregressive online-trajectory Transformer.

Per-step target (matches route2/trajectories 6D): [dx, dy, w, p_down(cont), p_up(lift), p_eos]
  - (dx, dy): mixture of K diagonal Gaussians in signed-log space (invertible, tames pen-lift jumps)
  - w       : Gaussian (pressure / width ratio), trained with Huber on mean
  - pen     : 3-way categorical (0 = keep drawing, 1 = lift after this point, 2 = end of line)

Conditioning memory = [text tokens (char-level LaTeX / zh / en)] + [style reference: a window of another
line from the SAME note, so ink style, slant, size and pressure follow the writer's real hand].
"""
import math
import random
from collections import Counter
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

PAD, BOS, UNK = 0, 1, 2
K_MIX = 10
MAX_STYLE = 256


def slog(x):
    return np.sign(x) * np.log1p(np.abs(x))


def sexp(x):
    return np.sign(x) * np.expm1(np.abs(x))


def seq_to_feat(seq6: np.ndarray) -> np.ndarray:
    """6D raw -> model feature [slog dx, slog dy, w, pen_cls_onehot(3)] (float32, N x 6)."""
    f = np.empty((len(seq6), 6), dtype=np.float32)
    f[:, 0] = slog(seq6[:, 0])
    f[:, 1] = slog(seq6[:, 1])
    f[:, 2] = np.clip(seq6[:, 2], 0.2, 3.0)
    f[:, 3:] = seq6[:, 3:]
    return f


def pen_class(seq6: np.ndarray) -> np.ndarray:
    return np.where(seq6[:, 5] > 0.5, 2, np.where(seq6[:, 4] > 0.5, 1, 0)).astype(np.int64)


class CharVocab:
    def __init__(self, chars: List[str]):
        self.itos = ["<pad>", "<bos>", "<unk>"] + chars
        self.stoi = {c: i for i, c in enumerate(self.itos)}

    @classmethod
    def build(cls, texts: List[str], min_count: int = 2) -> "CharVocab":
        c = Counter("".join(texts))
        return cls(sorted(ch for ch, n in c.items() if n >= min_count))

    def encode(self, s: str, max_len: int = 220) -> List[int]:
        return [BOS] + [self.stoi.get(ch, UNK) for ch in s[: max_len - 1]]

    def to_json(self):
        return self.itos

    @classmethod
    def from_json(cls, itos):
        v = cls([])
        v.itos = itos
        v.stoi = {c: i for i, c in enumerate(itos)}
        return v


class LineDataset(torch.utils.data.Dataset):
    """Labeled lines; style reference = random window of another labeled line from the same note."""

    def __init__(self, rows: List[dict], npz, vocab: CharVocab, max_len: int = 900, train: bool = True):
        self.npz = npz
        keys = set(npz.keys())
        self.rows = [r for r in rows if r["id"] in keys and r.get("label") and r["seq_len"] <= max_len]
        self.vocab = vocab
        self.train = train
        self.by_note: Dict[str, List[int]] = {}
        for i, r in enumerate(self.rows):
            self.by_note.setdefault(r["note"], []).append(i)

    def __len__(self):
        return len(self.rows)

    def _style(self, i: int) -> np.ndarray:
        r = self.rows[i]
        cands = [j for j in self.by_note[r["note"]] if j != i] or [i]
        j = random.choice(cands) if self.train else cands[0]
        f = seq_to_feat(self.npz[self.rows[j]["id"]])
        if len(f) > MAX_STYLE:
            s = random.randint(0, len(f) - MAX_STYLE) if self.train else 0
            f = f[s:s + MAX_STYLE]
        return f

    def __getitem__(self, i):
        r = self.rows[i]
        seq = self.npz[r["id"]]
        return (
            np.array(self.vocab.encode(r["label"]), dtype=np.int64),
            seq_to_feat(seq),
            pen_class(seq),
            self._style(i),
        )


def collate(batch):
    B = len(batch)
    Lt = max(len(b[0]) for b in batch)
    Ls = max(len(b[3]) for b in batch)
    Ly = max(len(b[1]) for b in batch)
    text = torch.zeros(B, Lt, dtype=torch.long)
    style = torch.zeros(B, Ls, 6)
    style_mask = torch.ones(B, Ls, dtype=torch.bool)  # True = pad
    y = torch.zeros(B, Ly, 6)
    pen = torch.full((B, Ly), -100, dtype=torch.long)
    for i, (t, f, p, s) in enumerate(batch):
        text[i, : len(t)] = torch.from_numpy(t)
        style[i, : len(s)] = torch.from_numpy(s)
        style_mask[i, : len(s)] = False
        y[i, : len(f)] = torch.from_numpy(f)
        pen[i, : len(p)] = torch.from_numpy(p)
    return text, style, style_mask, y, pen


class InkTransformer(nn.Module):
    def __init__(self, vocab_size: int, d: int = 256, heads: int = 8, enc_layers: int = 4, dec_layers: int = 6,
                 max_y: int = 1024, max_t: int = 224, drop: float = 0.1):
        super().__init__()
        self.d = d
        self.tok = nn.Embedding(vocab_size, d, padding_idx=PAD)
        self.tpos = nn.Embedding(max_t, d)
        self.sin = nn.Linear(6, d)
        self.spos = nn.Embedding(MAX_STYLE + 8, d)
        self.mtype = nn.Embedding(2, d)  # 0 text, 1 style
        enc = nn.TransformerEncoderLayer(d, heads, 4 * d, drop, batch_first=True, norm_first=True, activation="gelu")
        self.encoder = nn.TransformerEncoder(enc, enc_layers)
        self.yin = nn.Linear(6, d)
        self.ypos = nn.Embedding(max_y, d)
        dec = nn.TransformerDecoderLayer(d, heads, 4 * d, drop, batch_first=True, norm_first=True, activation="gelu")
        self.decoder = nn.TransformerDecoder(dec, dec_layers)
        self.norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, K_MIX * 6 + 2 + 3)  # pi, mux, muy, lsx, lsy, rho | w mean, w logstd | pen logits
        self.max_y = max_y

    def encode(self, text, style, style_mask):
        B, Lt = text.shape
        t = self.tok(text) + self.tpos(torch.arange(Lt, device=text.device))[None] + self.mtype.weight[0]
        Ls = style.shape[1]
        s = self.sin(style) + self.spos(torch.arange(Ls, device=text.device))[None] + self.mtype.weight[1]
        mem = torch.cat([t, s], dim=1)
        pad = torch.cat([text == PAD, style_mask], dim=1)
        return self.encoder(mem, src_key_padding_mask=pad), pad

    def decode(self, y_in, mem, mem_pad):
        B, L, _ = y_in.shape
        x = self.yin(y_in) + self.ypos(torch.arange(L, device=y_in.device))[None]
        causal = torch.triu(torch.ones(L, L, dtype=torch.bool, device=y_in.device), 1)
        h = self.decoder(x, mem, tgt_mask=causal, memory_key_padding_mask=mem_pad)
        return self.head(self.norm(h))

    def forward(self, text, style, style_mask, y):
        mem, pad = self.encode(text, style, style_mask)
        start = torch.zeros(y.shape[0], 1, 6, device=y.device)
        y_in = torch.cat([start, y[:, :-1]], dim=1)
        return self.decode(y_in, mem, pad)


def split_head(o):
    K = K_MIX
    pi = o[..., :K]
    mx, my = o[..., K:2 * K], o[..., 2 * K:3 * K]
    lsx, lsy = o[..., 3 * K:4 * K].clamp(-6, 2), o[..., 4 * K:5 * K].clamp(-6, 2)
    rho = torch.tanh(o[..., 5 * K:6 * K]) * 0.95
    wm, wls = o[..., 6 * K], o[..., 6 * K + 1].clamp(-5, 1)
    pen = o[..., 6 * K + 2:]
    return pi, mx, my, lsx, lsy, rho, wm, wls, pen


def loss_fn(o, y, pen_t, valid):
    pi, mx, my, lsx, lsy, rho, wm, wls, pen = split_head(o)
    dx, dy = y[..., 0:1], y[..., 1:2]
    zx = (dx - mx) / lsx.exp()
    zy = (dy - my) / lsy.exp()
    om = 1 - rho ** 2
    lp = -(zx ** 2 - 2 * rho * zx * zy + zy ** 2) / (2 * om) - lsx - lsy - 0.5 * torch.log(om) - math.log(2 * math.pi)
    nll = -torch.logsumexp(F.log_softmax(pi, -1) + lp, -1)
    w_t = y[..., 2]
    wl = F.huber_loss(wm, w_t, reduction="none", delta=0.5)
    pl = F.cross_entropy(pen.reshape(-1, 3), pen_t.reshape(-1), ignore_index=-100, reduction="none").view_as(nll)
    # pen-lift / eos are rare -> upweight
    pw = torch.where(pen_t == 0, torch.ones_like(pl), torch.full_like(pl, 3.0))
    n = valid.sum().clamp(min=1)
    return (nll * valid).sum() / n, (wl * valid).sum() / n, (pl * pw * valid).sum() / n


@torch.no_grad()
def sample_line(model: InkTransformer, vocab: CharVocab, text: str, style_feat: Optional[np.ndarray],
                device, max_steps: int = 900, temp: float = 0.6, pen_temp: float = 1.0, seed: Optional[int] = None):
    """Autoregressively sample a 6D raw sequence (undo slog) for `text` in the style of `style_feat`."""
    model.eval()
    g = torch.Generator(device="cpu")
    if seed is not None:
        g.manual_seed(seed)
    t = torch.tensor([vocab.encode(text)], device=device)
    if style_feat is None or len(style_feat) == 0:
        style_feat = np.zeros((1, 6), dtype=np.float32)
    s = torch.from_numpy(style_feat[:MAX_STYLE].astype(np.float32))[None].to(device)
    sm = torch.zeros(1, s.shape[1], dtype=torch.bool, device=device)
    mem, pad = model.encode(t, s, sm)
    ys = torch.zeros(1, 1, 6, device=device)
    out = []
    for _ in range(min(max_steps, model.max_y - 1)):
        o = model.decode(ys, mem, pad)[:, -1]
        pi, mx, my, lsx, lsy, rho, wm, wls, pen = split_head(o)
        k = torch.multinomial(F.softmax(pi / temp, -1).cpu(), 1, generator=g).item()
        sx, sy = lsx[0, k].exp().item() * math.sqrt(temp), lsy[0, k].exp().item() * math.sqrt(temp)
        e1, e2 = torch.randn(2, generator=g).tolist()
        x = mx[0, k].item() + sx * e1
        r = rho[0, k].item()
        y = my[0, k].item() + sy * (r * e1 + math.sqrt(1 - r * r) * e2)
        pc = torch.multinomial(F.softmax(pen[0] / pen_temp, -1).cpu(), 1, generator=g).item()
        w = float(np.clip(wm[0].item(), 0.3, 2.4))
        feat = torch.tensor([[[x, y, w, float(pc == 0), float(pc == 1), float(pc == 2)]]], device=device)
        ys = torch.cat([ys, feat], dim=1)
        out.append([float(sexp(x)), float(sexp(y)), w, float(pc == 0), float(pc == 1), float(pc == 2)])
        if pc == 2:
            break
    return np.array(out, dtype=np.float32)
