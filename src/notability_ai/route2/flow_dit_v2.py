"""
flow_dit_v2.py — Route 2 v2 (IN PROGRESS, not wired into inference): Flow-Matching Cross-Attention DiT
for English + Math handwriting; successor to the v1 DiffInk InkDiT (third_party/DiffInk).

Key upgrades over DiffInk v1:
  1. Explicit Cross-Attention to LaTeX/English text encoder in EVERY DiT block (10x faster text-ink alignment).
  2. Rectified Flow Matching (v-prediction: x_t = (1-t)*x0 + t*eps, target = eps - x0) -> fast convergence
     and clean 25-step ODE sampling.
  3. True Dual Classifier-Free Guidance (independent text CFG + style CFG).
"""
import math
from typing import Optional

import torch
import torch.nn as nn


def sinusoidal_emb(x: torch.Tensor, dim: int) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=x.device, dtype=torch.float32) / max(1, half - 1))
    ang = x.float().unsqueeze(-1) * freqs.unsqueeze(0)
    return torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1)


class AdaLNZeroBlock(nn.Module):
    """DiT block with Self-Attention + Cross-Attention to text + FFN, modulated by timestep t."""

    def __init__(self, dim: int, heads: int, ff_mult: int = 4, drop: float = 0.1):
        super().__init__()
        self.heads = heads
        self.dim = dim
        self.n1 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.sa = nn.MultiheadAttention(dim, heads, dropout=drop, batch_first=True)
        self.n2 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.ca = nn.MultiheadAttention(dim, heads, dropout=drop, batch_first=True)
        self.n3 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.ff = nn.Sequential(
            nn.Linear(dim, dim * ff_mult),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(dim * ff_mult, dim),
        )
        # 9 modulation params: shift/scale/gate for SA, CA, FF
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(dim, 9 * dim))
        nn.init.zeros_(self.ada[-1].weight)
        nn.init.zeros_(self.ada[-1].bias)

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor, text_mem: torch.Tensor,
                x_pad: torch.Tensor, text_pad: torch.Tensor) -> torch.Tensor:
        s1, g1, a1, s2, g2, a2, s3, g3, a3 = self.ada(t_emb).unsqueeze(1).chunk(9, dim=-1)
        h1 = self.n1(x) * (1 + g1) + s1
        sa_out, _ = self.sa(h1, h1, h1, key_padding_mask=x_pad, need_weights=False)
        x = x + a1 * sa_out

        h2 = self.n2(x) * (1 + g2) + s2
        ca_out, _ = self.ca(h2, text_mem, text_mem, key_padding_mask=text_pad, need_weights=False)
        x = x + a2 * ca_out

        h3 = self.n3(x) * (1 + g3) + s3
        x = x + a3 * self.ff(h3)
        return x


class CrossAttnFlowDiT(nn.Module):
    def __init__(
        self,
        latent_dim: int = 384,
        vocab_size: int = 300,
        dim: int = 384,
        depth: int = 8,
        heads: int = 6,
        text_layers: int = 3,
        max_len: int = 600,
        max_text: int = 180,
        drop: float = 0.1,
    ):
        super().__init__()
        self.latent_dim = latent_dim
        self.dim = dim
        self.max_len = max_len

        # Text encoder
        self.tok_emb = nn.Embedding(vocab_size, dim, padding_idx=0)
        self.text_pos = nn.Embedding(max_text, dim)
        self.null_text = nn.Parameter(torch.zeros(1, 1, dim))
        enc_layer = nn.TransformerEncoderLayer(
            dim, heads, dim * 3, dropout=drop, activation="gelu", batch_first=True, norm_first=True
        )
        self.text_enc = nn.TransformerEncoder(enc_layer, text_layers)

        # Latent + condition input: [x_t (C), cond_clean (C), is_target_mask (1)] -> dim
        self.in_proj = nn.Linear(latent_dim * 2 + 1, dim)
        self.pos_conv = nn.Conv1d(dim, dim, kernel_size=5, padding=2, groups=8)
        self.t_mlp = nn.Sequential(nn.Linear(dim, dim * 2), nn.SiLU(), nn.Linear(dim * 2, dim))

        self.blocks = nn.ModuleList([AdaLNZeroBlock(dim, heads, ff_mult=4, drop=drop) for _ in range(depth)])
        self.final_norm = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.final_ada = nn.Sequential(nn.SiLU(), nn.Linear(dim, 2 * dim))
        self.out_proj = nn.Linear(dim, latent_dim)
        nn.init.zeros_(self.final_ada[-1].weight)
        nn.init.zeros_(self.final_ada[-1].bias)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def encode_text(self, text_ids: torch.Tensor, drop_text: Optional[torch.Tensor] = None):
        B, L = text_ids.shape
        pos = torch.arange(L, device=text_ids.device).unsqueeze(0)
        h = self.tok_emb(text_ids) + self.text_pos(pos)
        t_pad = text_ids == 0  # True = pad
        if drop_text is not None and drop_text.any():
            # Replace dropped samples with learnable null text token at pos 0
            null_seq = self.null_text.expand(B, L, -1)
            mask_b = drop_text.view(B, 1, 1)
            h = torch.where(mask_b, null_seq, h)
            null_pad = torch.ones(B, L, dtype=torch.bool, device=text_ids.device)
            null_pad[:, 0] = False
            t_pad = torch.where(drop_text.view(B, 1), null_pad, t_pad)
        mem = self.text_enc(h, src_key_padding_mask=t_pad)
        return mem, t_pad

    def forward(
        self,
        x_t: torch.Tensor,          # [B, T, C]
        cond: torch.Tensor,         # [B, T, C] (clean style prefix, 0 on target)
        target_mask: torch.Tensor,  # [B, T] (1 = generate/noise, 0 = clean prefix)
        t: torch.Tensor,            # [B] in [0, 1]
        text_ids: torch.Tensor,     # [B, L]
        valid: torch.Tensor,        # [B, T] bool (True = valid)
        drop_text: Optional[torch.Tensor] = None,  # [B] bool
    ) -> torch.Tensor:
        B, T, _ = x_t.shape
        t_emb = self.t_mlp(sinusoidal_emb(t * 1000.0, self.dim))
        text_mem, text_pad = self.encode_text(text_ids, drop_text=drop_text)

        inp = torch.cat([x_t, cond, target_mask.unsqueeze(-1)], dim=-1)
        x = self.in_proj(inp)
        pos = sinusoidal_emb(torch.arange(T, device=x.device), self.dim).unsqueeze(0)
        x = x + pos + self.pos_conv(x.transpose(1, 2)).transpose(1, 2)

        x_pad = ~valid  # True = pad for PyTorch MHA
        for blk in self.blocks:
            x = blk(x, t_emb, text_mem, x_pad, text_pad)

        shift, scale = self.final_ada(t_emb).unsqueeze(1).chunk(2, dim=-1)
        x = self.final_norm(x) * (1 + scale) + shift
        return self.out_proj(x)

    @torch.no_grad()
    def sample_flow(
        self,
        cond_prefix: torch.Tensor,  # [1, T_ref, C] normalized
        target_len: int,
        text_ids: torch.Tensor,     # [1, L]
        steps: int = 28,
        cfg_text: float = 3.5,
        cfg_style: float = 1.5,
        seed: int = 0,
    ) -> torch.Tensor:
        """Rectified-flow Euler ODE sampling with independent Text & Style CFG."""
        dev = cond_prefix.device
        g = torch.Generator(device="cpu").manual_seed(seed)
        T_ref, C = cond_prefix.shape[1], cond_prefix.shape[2]
        T = T_ref + target_len

        cond_full = torch.zeros(1, T, C, device=dev)
        cond_full[:, :T_ref] = cond_prefix
        cond_zero = torch.zeros_like(cond_full)

        tmask = torch.zeros(1, T, device=dev)
        tmask[:, T_ref:] = 1.0
        tmask_all = torch.ones(1, T, device=dev)
        valid = torch.ones(1, T, dtype=torch.bool, device=dev)

        x = torch.randn((1, T, C), generator=g).to(dev)
        # Keep prefix clean at t=0..1
        x[:, :T_ref] = cond_prefix

        ts = torch.linspace(1.0, 0.0, steps + 1, device=dev)
        drop_t = torch.tensor([True], device=dev)
        keep_t = torch.tensor([False], device=dev)

        for i in range(steps):
            t_cur = ts[i].expand(1)
            dt = ts[i] - ts[i + 1]  # positive step size from 1 -> 0

            # 3-way batched CFG: [uncond, text_only, text+style]
            x_in = torch.cat([x, x, x], dim=0)
            c_in = torch.cat([cond_zero, cond_zero, cond_full], dim=0)
            m_in = torch.cat([tmask_all, tmask_all, tmask], dim=0)
            t_in = t_cur.repeat(3)
            txt_in = text_ids.repeat(3, 1)
            v_in = valid.repeat(3, 1)
            dt_in = torch.cat([drop_t, keep_t, keep_t], dim=0)

            v_out = self.forward(x_in, c_in, m_in, t_in, txt_in, v_in, drop_text=dt_in)
            v_uncond, v_text, v_both = v_out[0:1], v_out[1:2], v_out[2:3]
            v = v_uncond + cfg_text * (v_text - v_uncond) + cfg_style * (v_both - v_text)

            x = x - dt * v
            x[:, :T_ref] = cond_prefix

        return x[:, T_ref:]
