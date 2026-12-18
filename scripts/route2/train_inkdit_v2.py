#!/usr/bin/env python3
"""
train_inkdit_v2.py — Train Route 2 v2 (IN PROGRESS, not wired into inference): Flow-Matching Cross-Attention DiT on Pure English+Math.

Reuses the proven InkVAE 4x latents (`models/inkdit/latents.npz`), filters to pure English+Math
(zero CJK), tokenizes LaTeX commands atomically, and trains CrossAttnFlowDiT with periodic
visual sample checkpoints so we can verify readability live!
"""

import os

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
import argparse
import json
import random
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from notability_ai.paths import DIFFINK, MODELS

sys.path.insert(0, str(DIFFINK))

from model.gmm import get_mixture_coef_max  # noqa: E402
from model.vae import VAE  # noqa: E402
from train_inkvae import load_corpus, pick_device  # noqa: E402
from utils.utils import ModelConfig  # noqa: E402

from notability_ai.handwriting.route2.flow_dit_v2 import CrossAttnFlowDiT  # noqa: E402
from notability_ai.handwriting.route2.latex_tokenizer import LatexTokenizer, is_en_math, tokenize_latex  # noqa: E402


def draw_seq5(seq5, W=860, H=96, color=(0, 70, 190)):
    if len(seq5) < 2:
        return Image.new("RGB", (W, H), (255, 255, 255))
    xs = np.cumsum(seq5[:, 0])
    ys = np.cumsum(seq5[:, 1])
    x0, x1 = float(xs.min()), float(xs.max())
    y0, y1 = float(ys.min()), float(ys.max())
    bw, bh = max(2.0, x1 - x0), max(2.0, y1 - y0)
    pad = 8.0
    sc = min((W - 2 * pad) / bw, (H - 2 * pad) / bh)
    img = Image.new("RGB", (W, H), (255, 255, 255))
    d = ImageDraw.Draw(img)
    ox, oy = pad, (H - bh * sc) * 0.5
    for i in range(len(seq5) - 1):
        if seq5[i, 3] > 0.5 or seq5[i, 4] > 0.5:
            continue
        d.line(
            [(ox + (xs[i] - x0) * sc, oy + (ys[i] - y0) * sc), (ox + (xs[i + 1] - x0) * sc, oy + (ys[i + 1] - y0) * sc)],
            fill=color,
            width=2,
        )
    return img


@torch.no_grad()
def save_preview(model, vae, tok, ref_lat, ref_label, mean, std, fpt, dev, out_png):
    model.eval()
    prompts = [
        r"y' + 2y = e^{-x}",
        r"L\{e^{at}\} = \frac{1}{s-a}",
        r"\int_0^\infty e^{-st} f(t) dt",
        r"y_c = C_1 e^{2x} + C_2 e^{-x}",
    ]
    ref_norm = torch.from_numpy(((ref_lat - mean) / std).astype(np.float32))[None].to(dev)
    panels = []
    for i, p in enumerate(prompts):
        full_text = ref_label + " " + p
        ids = torch.tensor([tok.encode(full_text)], dtype=torch.long, device=dev)
        n_tok = max(4, len(tokenize_latex(p)))
        t_len = max(12, min(220, int(round(n_tok * fpt))))
        z_gen = model.sample_flow(ref_norm, t_len, ids, steps=25, cfg_text=3.5, cfg_style=1.5, seed=100 + i)
        z_raw = z_gen[0].cpu().numpy() * std + mean
        out = vae.decode(torch.from_numpy(z_raw).to(dev).T[None].float())
        pi, m1, m2, _, _, _, pen, _ = get_mixture_coef_max(out, 20)
        seq = np.zeros((out.shape[-1], 5), dtype=np.float32)
        for t in range(out.shape[-1]):
            k = int(pi[0, :, t].argmax().item())
            cls = int(pen[0, :, t].argmax().item())
            seq[t] = [m1[0, k, t].item(), m2[0, k, t].item(), float(cls == 0), float(cls == 1), float(cls == 2)]
            if cls == 2 and t > 16:
                seq = seq[: t + 1]
                break
        im = draw_seq5(seq)
        pan = Image.new("RGB", (876, 118), (248, 248, 248))
        ImageDraw.Draw(pan).text((8, 3), f"[{i + 1}] {p}  ({len(seq)} pts, {t_len} lat)", fill=(20, 60, 160))
        pan.paste(im, (8, 18))
        panels.append(pan)
    canvas = Image.new("RGB", (876, sum(p.height + 4 for p in panels) + 4), (225, 225, 225))
    y = 2
    for p in panels:
        canvas.paste(p, (0, y))
        y += p.height + 4
    canvas.save(out_png)
    model.train()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vae", default=str(MODELS / "inkvae"))
    ap.add_argument("--latents", default=str(MODELS / "inkdit" / "latents.npz"))
    ap.add_argument("--out", default=str(MODELS / "inkdit_v2"))
    ap.add_argument("--dim", type=int, default=384)
    ap.add_argument("--depth", type=int, default=8)
    ap.add_argument("--heads", type=int, default=6)
    ap.add_argument("--bs", type=int, default=24)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--steps", type=int, default=12000)
    ap.add_argument("--time-budget-min", type=float, default=45)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--preview-every", type=int, default=2000)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    dev = pick_device()
    print("device", dev, flush=True)

    rows, _ = load_corpus(1100, 48)
    lat = dict(np.load(args.latents))
    # Pure English + Math only (zero CJK!)
    rows = [r for r in rows if r["id"] in lat and is_en_math(r["label"])]
    tr = [r for r in rows if zlib.crc32(r["note"].encode()) % 12 != 0]
    va = [r for r in rows if zlib.crc32(r["note"].encode()) % 12 == 0]

    tok_p = out / "tokenizer.json"
    if tok_p.exists():
        tok = LatexTokenizer.from_json(json.loads(tok_p.read_text(encoding="utf-8")))
    else:
        tok = LatexTokenizer.build([r["label"] for r in tr], min_count=3)
        tok_p.write_text(json.dumps(tok.to_json(), ensure_ascii=False), encoding="utf-8")

    allz = np.concatenate([lat[r["id"]] for r in tr])
    mean, std = allz.mean(0).astype(np.float32), (allz.std(0) + 1e-5).astype(np.float32)
    fpt = float(np.median([len(lat[r["id"]]) / max(1, len(tokenize_latex(r["label"]))) for r in tr]))
    (out / "meta.json").write_text(
        json.dumps(
            {
                "mean": mean.tolist(),
                "std": std.tolist(),
                "fpt": fpt,
                "vae": args.vae,
                "train_lines": len(tr),
                "val_lines": len(va),
                "vocab_size": len(tok.itos),
            }
        )
    )
    print(f"Pure En+Math: train={len(tr)} val={len(va)} vocab={len(tok.itos)} fpt={fpt:.2f}", flush=True)

    lat_dim = allz.shape[1]
    cfg = dict(latent_dim=lat_dim, vocab_size=len(tok.itos), dim=args.dim, depth=args.depth, heads=args.heads)
    (out / "config.json").write_text(json.dumps(cfg))
    model = CrossAttnFlowDiT(**cfg).to(dev)
    print(f"CrossAttnFlowDiT params: {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M", flush=True)

    # Load frozen VAE for periodic visual previews
    vcfg = json.loads((Path(args.vae) / "config.json").read_text())
    vae = VAE(ModelConfig(vcfg)).to(dev)
    vae.load_state_dict(torch.load(Path(args.vae) / "vae.pt", map_location=dev, weights_only=False)["model"])
    vae.eval()
    ref_row = next((r for r in va if 35 <= len(lat[r["id"]]) <= 70 and r.get("kind") == "math"), va[0])

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.98), weight_decay=1e-4)
    ck = out / "dit_v2.pt"
    step = 0
    if ck.exists():
        st = torch.load(ck, map_location=dev, weights_only=False)
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        step = st["step"]
        print("resumed at step", step, flush=True)

    def make_batch(rs, train: bool):
        B = len(rs)
        zs = [(lat[r["id"]] - mean) / std for r in rs]
        T = max(len(z) for z in zs)
        x0 = torch.zeros(B, T, lat_dim)
        valid = torch.zeros(B, T, dtype=torch.bool)
        tmask = torch.zeros(B, T)
        for i, z in enumerate(zs):
            L = len(z)
            x0[i, :L] = torch.from_numpy(z.astype(np.float32))
            valid[i, :L] = True
            if train:
                # 18% drop style prefix completely (for style CFG), else 15-40% clean prefix
                if random.random() < 0.18:
                    p = 0
                else:
                    p = int(L * random.uniform(0.15, 0.40))
            else:
                p = int(L * 0.30)
            tmask[i, p:L] = 1.0

        encs = [tok.encode(r["label"]) for r in rs]
        Lt = max(len(e) for e in encs)
        text_ids = torch.zeros(B, Lt, dtype=torch.long)
        for i, e in enumerate(encs):
            text_ids[i, : len(e)] = torch.tensor(e, dtype=torch.long)

        drop_text = torch.tensor([random.random() < 0.15 if train else False for _ in range(B)], dtype=torch.bool)
        return x0.to(dev), valid.to(dev), tmask.to(dev), text_ids.to(dev), drop_text.to(dev)

    def flow_loss(rs, train: bool):
        x0, valid, tmask, text_ids, drop_text = make_batch(rs, train)
        B = len(rs)
        # Logit-normal timestep sampling (SD3 / Flux recipe: focuses on mid-noise structure)
        t = torch.sigmoid(torch.randn(B, device=dev) * 0.8) if train else torch.rand(B, device=dev)
        eps = torch.randn_like(x0)
        t_v = t.view(B, 1, 1)
        x_t = (1.0 - t_v) * x0 + t_v * eps
        cond = x0 * (1.0 - tmask.unsqueeze(-1))
        # Keep prefix clean in x_t as well
        x_in = cond + x_t * tmask.unsqueeze(-1)
        v_target = eps - x0
        v_pred = model(x_in, cond, tmask, t, text_ids, valid, drop_text=drop_text)
        w = (tmask * valid.float()).unsqueeze(-1)
        return (((v_pred - v_target) ** 2) * w).sum() / (w.sum() * lat_dim).clamp(min=1.0)

    def buckets(rs, shuffle: bool):
        idx = sorted(range(len(rs)), key=lambda i: len(lat[rs[i]["id"]]))
        bl = [idx[i : i + args.bs] for i in range(0, len(idx), args.bs)]
        if shuffle:
            random.shuffle(bl)
        return bl

    t0 = time.time()
    model.train()
    ema = None
    logf = open(out / "log.jsonl", "a")
    while step < args.steps:
        for b in buckets(tr, True):
            lr = args.lr * min(1.0, (step + 1) / 300) * (0.5 * (1 + np.cos(np.pi * min(1.0, step / args.steps))) * 0.95 + 0.05)
            for g in opt.param_groups:
                g["lr"] = lr
            loss = flow_loss([tr[i] for i in b], True)
            if not torch.isfinite(loss):
                continue
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            step += 1
            ema = loss.item() if ema is None else 0.98 * ema + 0.02 * loss.item()
            if step % 100 == 0:
                print(f"step {step} loss {ema:.4f} lr {lr:.2e} {(time.time() - t0) / 60:.1f}min", flush=True)
            done = step >= args.steps or (args.time_budget_min and (time.time() - t0) / 60 > args.time_budget_min)
            if step % args.eval_every == 0 or done:
                model.eval()
                vs = []
                with torch.no_grad():
                    for bb in buckets(va, False)[:15]:
                        vs.append(flow_loss([va[i] for i in bb], False).item())
                model.train()
                rec = {"step": step, "train_ema": ema, "val": float(np.mean(vs))}
                logf.write(json.dumps(rec) + "\n")
                logf.flush()
                print("EVAL", rec, flush=True)
                torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": step}, ck)
            if (args.preview_every and step % args.preview_every == 0) or done:
                save_preview(model, vae, tok, lat[ref_row["id"]], ref_row["label"], mean, std, fpt, dev, str(out / f"preview_step{step}.png"))
                print(f"PREVIEW saved -> {out / f'preview_step{step}.png'}", flush=True)
            if done:
                print("done", flush=True)
                return


if __name__ == "__main__":
    main()
