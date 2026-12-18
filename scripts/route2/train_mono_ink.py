#!/usr/bin/env python3
"""
train_mono_ink.py — Train Route 2 Architecture B (EXPERIMENTAL pretraining; MonoInkMDN: Monotonic Window Attention 6D).

Trains on pure English+Math 6D Apple Pencil trajectories (with real pressure w!) and saves
visual readability previews every 500 steps so we can compare directly against InkDiT-v2.
"""

import os

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
import argparse
import json
import random
import time
import zlib
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from train_inkvae import pick_device  # noqa: E402

from notability_ai.handwriting.route2.latex_tokenizer import LatexTokenizer, is_en_math  # noqa: E402
from notability_ai.handwriting.route2.mono_ink import MonoInkMDN  # noqa: E402
from notability_ai.paths import DATA, MODELS


def draw_seq6(seq6, W=860, H=96, color=(0, 80, 180)):
    if len(seq6) < 2:
        return Image.new("RGB", (W, H), (255, 255, 255))
    xs = np.cumsum(seq6[:, 0])
    ys = np.cumsum(seq6[:, 1])
    ws = np.clip(seq6[:, 2], 0.45, 2.2)
    x0, x1 = float(xs.min()), float(xs.max())
    y0, y1 = float(ys.min()), float(ys.max())
    bw, bh = max(2.0, x1 - x0), max(2.0, y1 - y0)
    pad = 8.0
    sc = min((W - 2 * pad) / bw, (H - 2 * pad) / bh)
    img = Image.new("RGB", (W, H), (255, 255, 255))
    d = ImageDraw.Draw(img)
    ox, oy = pad, (H - bh * sc) * 0.5
    for i in range(len(seq6) - 1):
        if seq6[i, 4] > 0.5 or seq6[i, 5] > 0.5:
            continue
        lw = max(1, int(round(1.6 * 0.5 * (ws[i] + ws[i + 1]))))
        d.line(
            [(ox + (xs[i] - x0) * sc, oy + (ys[i] - y0) * sc), (ox + (xs[i + 1] - x0) * sc, oy + (ys[i + 1] - y0) * sc)],
            fill=color,
            width=lw,
        )
    return img


def clip_seq6(a: np.ndarray, clip: float = 8.0) -> np.ndarray:
    out = a.astype(np.float32).copy()
    out[:, :2] = np.clip(out[:, :2], -clip, clip)
    out[:, 2] = np.clip(out[:, 2], 0.35, 2.5)
    return out


def pen_cls(a: np.ndarray) -> np.ndarray:
    return np.where(a[:, 5] > 0.5, 2, np.where(a[:, 4] > 0.5, 1, 0)).astype(np.int64)


@torch.no_grad()
def save_preview(model, tok, prime_seq, prime_text, dev, out_png):
    prompts = [
        r"y' + 2y = e^{-x}",
        r"L\{e^{at}\} = \frac{1}{s-a}",
        r"\int_0^\infty e^{-st} f(t) dt",
        r"y_c = C_1 e^{2x} + C_2 e^{-x}",
    ]
    panels = []
    pt_t = torch.from_numpy(prime_seq)[None].to(dev)
    for i, p in enumerate(prompts):
        ids = torch.tensor([tok.encode(prime_text + " " + p)], dtype=torch.long, device=dev)
        seq = model.sample(ids, prime_seq=pt_t, bias=1.8, max_steps=650, seed=42 + i)
        im = draw_seq6(seq)
        pan = Image.new("RGB", (876, 118), (248, 248, 248))
        ImageDraw.Draw(pan).text((8, 3), f"[MonoInk #{i + 1}] {p}  ({len(seq)} pts)", fill=(20, 60, 160))
        pan.paste(im, (8, 18))
        panels.append(pan)
    canvas = Image.new("RGB", (876, sum(p.height + 4 for p in panels) + 4), (225, 225, 225))
    y = 2
    for p in panels:
        canvas.paste(p, (0, y))
        y += p.height + 4
    canvas.save(out_png)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["personal", "pretrain", "finetune"], default="personal")
    ap.add_argument("--init", type=str, default="", help="Pretrained checkpoint path for --stage finetune")
    ap.add_argument("--out", default="", help="default: models/mono_ink_pretrain for --stage pretrain, else models/mono_ink")
    ap.add_argument("--max-len", type=int, default=550)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--steps", type=int, default=8000)
    ap.add_argument("--time-budget-min", type=float, default=40)
    ap.add_argument("--eval-every", type=int, default=400)
    ap.add_argument("--preview-every", type=int, default=800)
    args = ap.parse_args()

    out = Path(args.out or MODELS / ("mono_ink_pretrain" if args.stage == "pretrain" else "mono_ink"))
    out.mkdir(parents=True, exist_ok=True)
    dev = pick_device()
    print(f"stage={args.stage} device={dev}", flush=True)

    # Always load personal En+Math corpus (for tokenizer coverage, val, and fine-tuning)
    npz_me = np.load(DATA / "route2_seq" / "trajectories_6d.npz")
    keys_me = set(npz_me.keys())
    me_rows = {}
    for line in open(DATA / "route2_seq" / "lines_labeled.jsonl", encoding="utf-8"):
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("label") and r.get("kind") != "junk" and r["id"] in keys_me and is_en_math(r["label"]):
            if 40 <= r["seq_len"] <= args.max_len:
                me_rows[r["id"]] = r
    me_list = list(me_rows.values())
    me_tr = [r for r in me_list if zlib.crc32(r["note"].encode()) % 12 != 0]
    me_va = [r for r in me_list if zlib.crc32(r["note"].encode()) % 12 == 0]
    data = {r["id"]: clip_seq6(npz_me[r["id"]]) for r in me_list}

    if args.stage == "pretrain":
        mw_man = DATA / "pretrain" / "mathwriting_human.jsonl"
        mw_npz = np.load(DATA / "pretrain" / "mathwriting_human.npz")
        mw_tr = []
        for line in open(mw_man, encoding="utf-8"):
            r = json.loads(line)
            if 20 <= r["seq_len"] <= args.max_len and is_en_math(r["label"]):
                data[r["id"]] = clip_seq6(mw_npz[r["id"]])
                if r.get("split") == "train":
                    mw_tr.append(r)
        # Pretrain on MathWriting (human) + personal En+Math so both math & English prose are covered
        tr = mw_tr + me_tr
        va = me_va
    else:
        tr = me_tr
        va = me_va

    tok_p = out / "tokenizer.json"
    if args.init and not tok_p.exists():
        init_tok = Path(args.init).parent / "tokenizer.json"
        if init_tok.exists():
            tok_p.write_text(init_tok.read_text(encoding="utf-8"), encoding="utf-8")
    if tok_p.exists():
        tok = LatexTokenizer.from_json(json.loads(tok_p.read_text(encoding="utf-8")))
    else:
        tok = LatexTokenizer.build([r["label"] for r in tr], min_count=3)
        tok_p.write_text(json.dumps(tok.to_json(), ensure_ascii=False), encoding="utf-8")

    print(f"MonoInk [{args.stage}] (len<={args.max_len}): train={len(tr)} val={len(va)} vocab={len(tok.itos)}", flush=True)

    model = MonoInkMDN(vocab_size=len(tok.itos)).to(dev)
    print(f"MonoInkMDN params: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    ck = out / "mono.pt"
    step = 0
    if ck.exists():
        st = torch.load(ck, map_location=dev, weights_only=False)
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        step = st["step"]
        print("resumed step", step, flush=True)
    elif args.init and Path(args.init).exists():
        st = torch.load(args.init, map_location=dev, weights_only=False)
        model.load_state_dict(st["model"])
        print(f"initialized from pretrained {args.init} (step {st.get('step')})", flush=True)

    ref_row = next((r for r in me_va if r.get("kind") == "math" and 120 <= len(data[r["id"]]) <= 260), me_va[0])

    def run_batch(rs, train: bool):
        B = len(rs)
        seqs = [data[r["id"]] for r in rs]
        T = max(len(s) for s in seqs)
        y = torch.zeros(B, T, 6)
        pen = torch.full((B, T), -100, dtype=torch.long)
        valid = torch.zeros(B, T)
        for i, s in enumerate(seqs):
            if train:
                s = s.copy()
                s[:, :2] *= random.uniform(0.93, 1.07)
            L = len(s)
            y[i, :L] = torch.from_numpy(s)
            pen[i, :L] = torch.from_numpy(pen_cls(s))
            valid[i, :L] = 1.0
        encs = [tok.encode(r["label"]) for r in rs]
        U = max(len(e) for e in encs)
        tids = torch.zeros(B, U, dtype=torch.long)
        for i, e in enumerate(encs):
            tids[i, : len(e)] = torch.tensor(e, dtype=torch.long)
        y, pen, valid, tids = y.to(dev), pen.to(dev), valid.to(dev), tids.to(dev)
        o, _ = model(y, tids)
        return model.loss(o, y, pen, valid)

    def buckets(rs, shuffle: bool):
        idx = sorted(range(len(rs)), key=lambda i: len(data[rs[i]["id"]]))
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
            lr = args.lr * min(1.0, (step + 1) / 200) * (0.5 * (1 + np.cos(np.pi * min(1.0, step / args.steps))) * 0.92 + 0.08)
            for g in opt.param_groups:
                g["lr"] = lr
            nll, wl, pl = run_batch([tr[i] for i in b], True)
            loss = nll + 1.5 * wl + pl
            if not torch.isfinite(loss):
                continue
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            step += 1
            ema = loss.item() if ema is None else 0.97 * ema + 0.03 * loss.item()
            if step % 50 == 0:
                print(f"step {step} loss {ema:.3f} (nll {nll.item():.2f} w {wl.item():.3f} pen {pl.item():.3f}) {(time.time() - t0) / 60:.1f}min", flush=True)
            done = step >= args.steps or (args.time_budget_min and (time.time() - t0) / 60 > args.time_budget_min)
            if step % args.eval_every == 0 or done:
                model.eval()
                vn = vw = vp = 0.0
                nb = 0
                with torch.no_grad():
                    for bb in buckets(va, False)[:15]:
                        a, b_, c_ = run_batch([va[i] for i in bb], False)
                        vn += a.item()
                        vw += b_.item()
                        vp += c_.item()
                        nb += 1
                model.train()
                rec = {"step": step, "train_ema": ema, "val_nll": vn / nb, "val_w": vw / nb, "val_pen": vp / nb}
                logf.write(json.dumps(rec) + "\n")
                logf.flush()
                print("EVAL", rec, flush=True)
                torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": step}, ck)
            if (args.preview_every and step % args.preview_every == 0) or done:
                save_preview(model, tok, data[ref_row["id"]], ref_row["label"], dev, str(out / f"preview_step{step}.png"))
                print(f"PREVIEW -> {out / f'preview_step{step}.png'}", flush=True)
            if done:
                print("done", flush=True)
                return


if __name__ == "__main__":
    main()
