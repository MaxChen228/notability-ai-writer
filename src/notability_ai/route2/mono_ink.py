"""
mono_ink.py — Route 2 Architecture B (EXPERIMENTAL pretraining, not wired into inference): Monotonic Window-Attention 6D MDN.

Combines Graves's strictly monotonic Gaussian window attention (guaranteed diagonal text-to-ink
alignment even on small ~6.5k-line personal datasets!) with:
  - Contextual LaTeX/English BiGRU text encoder (understands ^, _, \\frac, \\int context)
  - Native 6D Apple Pencil trajectory modeling [dx, dy, pressure_w, p_down, p_up, p_eos]
  - Zero-shot style priming from any real user line + automatic cursor-based stopping.
"""
import math
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class MonoInkMDN(nn.Module):
    def __init__(
        self,
        vocab_size: int = 260,
        d_txt: int = 192,
        d_hid: int = 448,
        k_attn: int = 10,
        k_mix: int = 20,
        drop: float = 0.1,
    ):
        super().__init__()
        self.d_txt = d_txt
        self.d_hid = d_hid
        self.k_attn = k_attn
        self.k_mix = k_mix

        # Contextual LaTeX + English text encoder
        self.tok_emb = nn.Embedding(vocab_size, d_txt, padding_idx=0)
        self.txt_gru = nn.GRU(d_txt, d_txt // 2, num_layers=2, batch_first=True, bidirectional=True, dropout=drop)
        self.txt_norm = nn.LayerNorm(d_txt)

        # 3-layer LSTM with skip connections & monotonic attention between L1 and L2
        self.lstm1 = nn.LSTMCell(6 + d_txt, d_hid)
        self.attn_proj = nn.Linear(d_hid, 3 * k_attn)
        # Initialize kappa step bias slightly negative so initial cursor advances ~0.08 tokens/step
        nn.init.constant_(self.attn_proj.bias[2 * k_attn:], -2.5)

        self.lstm2 = nn.LSTMCell(6 + d_txt + d_hid, d_hid)
        self.lstm3 = nn.LSTMCell(6 + d_txt + d_hid, d_hid)
        self.drop = nn.Dropout(drop)
        self.out_norm = nn.LayerNorm(d_hid)

        # Output head: K_mix * 6 (pi, mux, muy, lsx, lsy, rho) + 2 (w_mu, w_ls) + 3 (pen logits)
        self.head = nn.Linear(d_hid, k_mix * 6 + 2 + 3)

    def encode_text(self, text_ids: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.tok_emb(text_ids)
        c, _ = self.txt_gru(h)
        c = self.txt_norm(c + h)
        mask = (text_ids != 0).float()  # [B, U]
        return c, mask

    def _step(self, x_t, c, c_mask, u_grid, state):
        (h1, c1), (h2, c2), (h3, c3), w_prev, kappa_prev = state
        h1, c1 = self.lstm1(torch.cat([x_t, w_prev], dim=-1), (h1, c1))

        # Strictly monotonic Gaussian attention window (Graves 2013)
        a_hat, b_hat, k_hat = self.attn_proj(h1).chunk(3, dim=-1)  # each [B, K]
        alpha = F.softplus(a_hat) + 1e-6
        beta = F.softplus(b_hat) + 1e-4
        kappa = kappa_prev + F.softplus(k_hat) * 0.20  # strictly monotonic >= 0

        # phi: [B, U]
        diff = kappa.unsqueeze(-1) - u_grid  # [B, K, U]
        phi = (alpha.unsqueeze(-1) * torch.exp(-beta.unsqueeze(-1) * (diff ** 2))).sum(dim=1)
        phi = phi * c_mask
        w_t = torch.bmm(phi.unsqueeze(1), c).squeeze(1)  # [B, d_txt]

        h2, c2 = self.lstm2(torch.cat([x_t, w_t, self.drop(h1)], dim=-1), (h2, c2))
        h3, c3 = self.lstm3(torch.cat([x_t, w_t, self.drop(h2)], dim=-1), (h3, c3))
        out = self.head(self.out_norm(h1 + h2 + h3))
        return out, ((h1, c1), (h2, c2), (h3, c3), w_t, kappa), phi

    def init_state(self, B: int, dev: torch.device):
        z_h = lambda: torch.zeros(B, self.d_hid, device=dev)
        w0 = torch.zeros(B, self.d_txt, device=dev)
        k0 = torch.zeros(B, self.k_attn, device=dev)
        return ((z_h(), z_h()), (z_h(), z_h()), (z_h(), z_h()), w0, k0)

    def forward(self, y: torch.Tensor, text_ids: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Teacher-forced forward over y [B, T, 6]. Returns (head_out [B, T, D_out], last_kappa [B, K])."""
        B, T, _ = y.shape
        dev = y.device
        c, c_mask = self.encode_text(text_ids)
        U = text_ids.shape[1]
        u_grid = torch.arange(U, device=dev, dtype=torch.float32).view(1, 1, U)

        start = torch.zeros(B, 1, 6, device=dev)
        y_in = torch.cat([start, y[:, :-1]], dim=1)

        state = self.init_state(B, dev)
        outs = []
        for t in range(T):
            o_t, state, _ = self._step(y_in[:, t], c, c_mask, u_grid, state)
            outs.append(o_t)
        return torch.stack(outs, dim=1), state[4]

    def split_head(self, o: torch.Tensor):
        K = self.k_mix
        pi = o[..., :K]
        mx, my = o[..., K:2 * K], o[..., 2 * K:3 * K]
        lsx, lsy = o[..., 3 * K:4 * K].clamp(-5.5, 2.0), o[..., 4 * K:5 * K].clamp(-5.5, 2.0)
        rho = torch.tanh(o[..., 5 * K:6 * K]) * 0.95
        wm, wls = o[..., 6 * K], o[..., 6 * K + 1].clamp(-4.0, 1.0)
        pen = o[..., 6 * K + 2:]
        return pi, mx, my, lsx, lsy, rho, wm, wls, pen

    def loss(self, o: torch.Tensor, y: torch.Tensor, pen_t: torch.Tensor, valid: torch.Tensor):
        pi, mx, my, lsx, lsy, rho, wm, wls, pen = self.split_head(o)
        dx, dy = y[..., 0:1], y[..., 1:2]
        zx = (dx - mx) / lsx.exp()
        zy = (dy - my) / lsy.exp()
        om = 1.0 - rho ** 2
        lp = -(zx ** 2 - 2 * rho * zx * zy + zy ** 2) / (2 * om) - lsx - lsy - 0.5 * torch.log(om) - math.log(2 * math.pi)
        nll = -torch.logsumexp(F.log_softmax(pi, -1) + lp, -1)

        w_t = y[..., 2]
        wl = F.huber_loss(wm, w_t, reduction="none", delta=0.4)
        pl = F.cross_entropy(pen.reshape(-1, 3), pen_t.reshape(-1), ignore_index=-100, reduction="none").view_as(nll)
        pw = torch.where(pen_t == 0, torch.ones_like(pl), torch.full_like(pl, 2.5))

        n = valid.sum().clamp(min=1.0)
        return (nll * valid).sum() / n, (wl * valid).sum() / n, (pl * pw * valid).sum() / n

    @torch.no_grad()
    def sample(
        self,
        text_ids: torch.Tensor,            # [1, U]
        prime_seq: Optional[torch.Tensor] = None,  # [1, T_p, 6] optional style primer (matching prefix of text_ids)
        bias: float = 1.5,                 # Graves sampling bias: higher = cleaner/neater handwriting!
        max_steps: int = 850,
        seed: int = 0,
    ) -> np.ndarray:
        self.eval()
        dev = text_ids.device
        g = torch.Generator(device="cpu").manual_seed(seed)
        c, c_mask = self.encode_text(text_ids)
        U = int(c_mask.sum().item())
        u_grid = torch.arange(text_ids.shape[1], device=dev, dtype=torch.float32).view(1, 1, -1)

        state = self.init_state(1, dev)
        x_cur = torch.zeros(1, 6, device=dev)

        # Optional zero-shot style priming
        if prime_seq is not None and prime_seq.shape[1] > 0:
            for t in range(prime_seq.shape[1]):
                _, state, _ = self._step(x_cur, c, c_mask, u_grid, state)
                x_cur = prime_seq[:, t]

        out = []
        for step in range(max_steps):
            o_t, state, phi = self._step(x_cur, c, c_mask, u_grid, state)
            pi, mx, my, lsx, lsy, rho, wm, _, pen = self.split_head(o_t)

            # Graves bias: sharpens pi and shrinks sigma by exp(-bias)
            probs = F.softmax(pi * (1.0 + bias), dim=-1).cpu()
            k = torch.multinomial(probs, 1, generator=g).item()
            sx = (lsx[0, k] - bias).exp().item()
            sy = (lsy[0, k] - bias).exp().item()
            r = rho[0, k].item()
            e1, e2 = torch.randn(2, generator=g).tolist()
            dx = mx[0, k].item() + sx * e1
            dy = my[0, k].item() + sy * (r * e1 + math.sqrt(max(1e-6, 1.0 - r * r)) * e2)
            w = float(np.clip(wm[0].item(), 0.45, 2.2))

            p_probs = F.softmax(pen[0], dim=-1).cpu()
            pc = torch.multinomial(p_probs, 1, generator=g).item()
            # Force stop once monotonic cursor has passed the end of the text!
            kappa_mean = float(state[4].mean().item())
            if step > 16 and (pc == 2 or kappa_mean > U - 0.5):
                out.append([dx, dy, w, 0.0, 0.0, 1.0])
                break
            if pc == 2:
                pc = 1
            x_cur = torch.tensor([[dx, dy, w, float(pc == 0), float(pc == 1), 0.0]], device=dev, dtype=torch.float32)
            out.append([dx, dy, w, float(pc == 0), float(pc == 1), 0.0])

        return np.array(out, dtype=np.float32)
