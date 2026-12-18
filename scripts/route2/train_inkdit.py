#!/usr/bin/env python3
"""
train_inkdit.py — Stage B of Route 2 v1 DiffInk recipe (CURRENT): latent diffusion transformer (InkDiT).

  1. Encode every labeled line with the frozen InkVAE (posterior mean) -> cached latents.
  2. Train a (shrunk) F5-TTS-style DiT with x0-prediction + prefix infilling:
       the first ~20-50% of the line's latent is kept clean as the *style prompt*, the rest is noised;
       the loss is on the noised region only; full line text is the content condition.
     Batch-level dropout of text / style prompt enables classifier-free guidance at inference.
Uses MIT DiffInk modules (third_party/DiffInk). Runs on MPS/CUDA/CPU.
"""

import os

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

from notability_ai.paths import DIFFINK, MODELS

sys.path.insert(0, str(DIFFINK))

from model.diffusion import Diffusion  # noqa: E402
from model.dit import DiT  # noqa: E402
from model.vae import VAE  # noqa: E402
from train_inkvae import COMP, load_corpus, pick_device  # noqa: E402
from utils.utils import ModelConfig  # noqa: E402

from notability_ai.handwriting.route2.ar_transformer import CharVocab  # noqa: E402


@torch.no_grad()
def encode_latents(vae_dir: Path, dev, rows, data, bs=32):
    cfg = json.loads((vae_dir / "config.json").read_text())
    vae = VAE(ModelConfig(cfg)).to(dev)
    vae.load_state_dict(torch.load(vae_dir / "vae.pt", map_location=dev)["model"])
    vae.eval()
    vocab = CharVocab.from_json(json.loads((vae_dir / "vocab.json").read_text(encoding="utf-8")))
    order = sorted(range(len(rows)), key=lambda i: len(data[rows[i]["id"]]))
    out = {}
    for i in range(0, len(order), bs):
        idx = order[i : i + bs]
        seqs = [data[rows[j]["id"]] for j in idx]
        T = ((max(len(s) for s in seqs) + COMP - 1) // COMP) * COMP
        pad = np.array([0, 0, 0, 0, 1], dtype=np.float32)
        b = np.stack([np.concatenate([s, np.tile(pad, (T - len(s), 1))]) for s in seqs])
        x = torch.from_numpy(b).to(dev).permute(0, 2, 1)
        _, mu, _ = vae.encode(x)  # [B, C, T/COMP]
        mu = mu.permute(0, 2, 1).cpu().numpy()
        for k, j in enumerate(idx):
            n = (len(seqs[k]) + COMP - 1) // COMP
            out[rows[j]["id"]] = mu[k, :n].astype(np.float32)
    return out, vocab, cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vae", type=str, default=str(MODELS / "inkvae"))
    ap.add_argument("--out", type=str, default=str(MODELS / "inkdit"))
    ap.add_argument("--dim", type=int, default=384)
    ap.add_argument("--depth", type=int, default=8)
    ap.add_argument("--heads", type=int, default=6)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--max-len", type=int, default=1100)
    ap.add_argument("--min-len", type=int, default=48)
    ap.add_argument("--time-budget-min", type=float, default=0)
    ap.add_argument("--eval-every", type=int, default=250)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    dev = pick_device()
    print("device", dev, flush=True)
    rows, data = load_corpus(args.max_len, args.min_len)
    lat_p = out / "latents.npz"
    vae_dir = Path(args.vae)
    if lat_p.exists() and (out / "meta.json").exists():
        lat = dict(np.load(lat_p))
        vocab = CharVocab.from_json(json.loads((vae_dir / "vocab.json").read_text(encoding="utf-8")))
        rows = [r for r in rows if r["id"] in lat]
    else:
        lat, vocab, _ = encode_latents(vae_dir, dev, rows, data)
        np.savez_compressed(lat_p, **lat)
    allz = np.concatenate([lat[r["id"]] for r in rows])
    mean, std = allz.mean(0), allz.std(0) + 1e-5
    (out / "meta.json").write_text(json.dumps({"mean": mean.tolist(), "std": std.tolist(), "vae": str(vae_dir)}))
    print(f"lines {len(rows)} | latent mean|std {np.abs(mean).mean():.3f}|{std.mean():.3f}", flush=True)

    notes = sorted({r["note"] for r in rows})
    rng = random.Random(11)
    rng.shuffle(notes)
    val_notes = set(notes[: max(2, len(notes) // 12)])
    tr = [r for r in rows if r["note"] not in val_notes]
    va = [r for r in rows if r["note"] in val_notes]

    lat_dim = lat[rows[0]["id"]].shape[1]
    cfg = dict(
        latent_dim=lat_dim,
        num_text_embedding=len(vocab.itos) + 2,
        text_dim=256,
        text_mask_padding=True,
        conv_layers=2,
        dim=args.dim,
        depth=args.depth,
        heads=args.heads,
        dim_head=64,
        dropout=0.1,
        ff_mult=4,
        long_skip_connection=False,
    )
    (out / "config.json").write_text(json.dumps(cfg))
    dit = DiT(ModelConfig(cfg)).to(dev)
    print("DiT params %.1fM" % (sum(p.numel() for p in dit.parameters()) / 1e6), flush=True)
    diff = Diffusion(noise_steps=1000, device=dev, schedule_type="cosine")
    opt = torch.optim.AdamW(dit.parameters(), lr=args.lr, betas=(0.9, 0.99), weight_decay=1e-4)
    ck = out / "dit.pt"
    step = 0
    if ck.exists():
        st = torch.load(ck, map_location=dev)
        dit.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        step = st["step"]
        print("resumed step", step, flush=True)

    def batch_of(rs, train):
        zs = [(lat[r["id"]] - mean) / std for r in rs]
        T = max(len(z) for z in zs)
        x0 = torch.zeros(len(rs), T, lat_dim)
        valid = torch.zeros(len(rs), T, dtype=torch.bool)
        for i, z in enumerate(zs):
            x0[i, : len(z)] = torch.from_numpy(z.astype(np.float32))
            valid[i, : len(z)] = True
        txt = [np.array(vocab.encode(r["label"])[1:], dtype=np.int64) - 1 for r in rs]  # 0-based; TextEmbedding adds +1
        L = max(len(t) for t in txt)
        text = torch.full((len(rs), L), -1, dtype=torch.long)
        for i, t in enumerate(txt):
            text[i, : len(t)] = torch.from_numpy(t)
        # prefix (style prompt) length: 20-50% of each line, clean; the rest is generated
        cm = torch.zeros(len(rs), T)
        for i, z in enumerate(zs):
            p = int(len(z) * (random.uniform(0.2, 0.5) if train else 0.35))
            cm[i, p : len(z)] = 1.0
        return x0.to(dev), valid.to(dev), text.to(dev), cm.to(dev)

    def loss_on(rs, train, drop_text=False, drop_cond=False):
        x0, valid, text, cm = batch_of(rs, train)
        t = diff.sample_timesteps(len(rs)).to(dev)
        sa = diff.alpha_hat[t].sqrt()[:, None, None]
        so = (1 - diff.alpha_hat[t]).sqrt()[:, None, None]
        xt = sa * x0 + so * torch.randn_like(x0)
        x_in = x0 * (1 - cm[..., None]) + xt * cm[..., None]
        pred = dit(x=x_in, noise=xt, text=text, time=t, mask=valid, drop_text=drop_text, drop_cond=drop_cond)
        w = (cm * valid.float())[..., None]
        return (((pred - x0) ** 2) * w).sum() / (w.sum() * lat_dim).clamp(min=1)

    def buckets(rs, shuffle):
        idx = sorted(range(len(rs)), key=lambda i: len(lat[rs[i]["id"]]))
        bl = [idx[i : i + args.bs] for i in range(0, len(idx), args.bs)]
        if shuffle:
            random.shuffle(bl)
        return bl

    t0 = time.time()
    dit.train()
    ema = None
    logf = open(out / "log.jsonl", "a")
    while step < args.steps:
        for b in buckets(tr, True):
            lr = args.lr * min(1.0, (step + 1) / 300) * (0.5 * (1 + np.cos(np.pi * min(1.0, step / args.steps))) * 0.95 + 0.05)
            for g in opt.param_groups:
                g["lr"] = lr
            r = random.random()
            loss = loss_on([tr[i] for i in b], True, drop_text=r < 0.1, drop_cond=0.1 <= r < 0.2)
            if not torch.isfinite(loss):
                continue
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(dit.parameters(), 1.0)
            opt.step()
            step += 1
            ema = loss.item() if ema is None else 0.98 * ema + 0.02 * loss.item()
            if step % 50 == 0:
                print(f"step {step} loss {ema:.4f} lr {lr:.2e} {(time.time() - t0) / 60:.1f}min", flush=True)
            done = step >= args.steps or (args.time_budget_min and (time.time() - t0) / 60 > args.time_budget_min)
            if step % args.eval_every == 0 or done:
                dit.eval()
                vs = []
                with torch.no_grad():
                    for bb in buckets(va, False)[:15]:
                        vs.append(loss_on([va[i] for i in bb], False).item())
                dit.train()
                rec = {"step": step, "train_ema": ema, "val": float(np.mean(vs))}
                logf.write(json.dumps(rec) + "\n")
                logf.flush()
                print("EVAL", rec, flush=True)
                torch.save({"model": dit.state_dict(), "opt": opt.state_dict(), "step": step}, ck)
            if done:
                print("done", flush=True)
                return


if __name__ == "__main__":
    main()
