#!/usr/bin/env python3
"""
train_route2.py — train the Route 2 InkTransformer on auto-labeled lines (resumable, MPS/CUDA/CPU).

Reads data/route2_seq/lines_labeled.jsonl (+ trajectories_6d.npz), splits by NOTE (no style leakage),
writes models/route2/{ckpt.pt,vocab.json,log.jsonl}. Re-run to resume from ckpt.pt.
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from notability_ai.route2_model import (CharVocab, InkTransformer, LineDataset, collate, loss_fn)  # noqa: E402


def pick_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def length_buckets(ds, bs, shuffle=True):
    idx = sorted(range(len(ds)), key=lambda i: ds.rows[i]["seq_len"])
    batches = [idx[i:i + bs] for i in range(0, len(idx), bs)]
    if shuffle:
        random.shuffle(batches)
    return batches


def load_rows(path):
    rows = {}
    for line in open(path, encoding="utf-8"):
        if line.strip():
            r = json.loads(line)
            if r.get("label") and r.get("kind") != "junk":
                rows[r["id"]] = r
    return list(rows.values())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--bs", type=int, default=12)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--max-len", type=int, default=900)
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--out", type=str, default=str(ROOT / "models" / "route2"))
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--time-budget-min", type=float, default=0, help="stop after N minutes (0 = no limit)")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    dev = pick_device()
    print("device", dev, flush=True)

    rows = load_rows(ROOT / "data/route2_seq/lines_labeled.jsonl")
    npz = np.load(ROOT / "data/route2_seq/trajectories_6d.npz")
    notes = sorted({r["note"] for r in rows})
    rng = random.Random(7)
    rng.shuffle(notes)
    val_notes = set(notes[: max(2, len(notes) // 12)])
    tr_rows = [r for r in rows if r["note"] not in val_notes]
    va_rows = [r for r in rows if r["note"] in val_notes]

    vocab_p = out / "vocab.json"
    if vocab_p.exists():
        vocab = CharVocab.from_json(json.loads(vocab_p.read_text(encoding="utf-8")))
    else:
        vocab = CharVocab.build([r["label"] for r in tr_rows])
        vocab_p.write_text(json.dumps(vocab.to_json(), ensure_ascii=False), encoding="utf-8")
    tr = LineDataset(tr_rows, npz, vocab, args.max_len, train=True)
    va = LineDataset(va_rows, npz, vocab, args.max_len, train=False)
    print(f"train lines {len(tr)} | val lines {len(va)} | vocab {len(vocab.itos)} | notes {len(notes)}", flush=True)

    model = InkTransformer(len(vocab.itos), d=args.d).to(dev)
    print("params %.1fM" % (sum(p.numel() for p in model.parameters()) / 1e6), flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01, betas=(0.9, 0.98))
    step = 0
    ck = out / "ckpt.pt"
    if ck.exists():
        st = torch.load(ck, map_location=dev)
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        step = st["step"]
        print("resumed at step", step, flush=True)

    def lr_at(s):
        warm = 300
        return args.lr * min(1.0, (s + 1) / warm) * (0.5 * (1 + np.cos(np.pi * min(1.0, s / args.steps))) * 0.9 + 0.1)

    def run_batch(b, ds):
        text, style, sm, y, pen = collate([ds[i] for i in b])
        text, style, sm, y, pen = (t.to(dev) for t in (text, style, sm, y, pen))
        o = model(text, style, sm, y)
        valid = (pen != -100).float()
        nll, wl, pl = loss_fn(o, y, pen, valid)
        return nll, wl, pl

    @torch.no_grad()
    def evaluate():
        model.eval()
        tot = np.zeros(3)
        n = 0
        for b in length_buckets(va, args.bs, shuffle=False)[:40]:
            nll, wl, pl = run_batch(b, va)
            tot += np.array([nll.item(), wl.item(), pl.item()])
            n += 1
        model.train()
        return (tot / max(n, 1)).tolist()

    t0 = time.time()
    model.train()
    logf = open(out / "log.jsonl", "a")
    ema = None
    while step < args.steps:
        for b in length_buckets(tr, args.bs):
            for g in opt.param_groups:
                g["lr"] = lr_at(step)
            nll, wl, pl = run_batch(b, tr)
            loss = nll + 2.0 * wl + pl
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            step += 1
            ema = loss.item() if ema is None else 0.98 * ema + 0.02 * loss.item()
            if step % 50 == 0:
                print(f"step {step} loss {ema:.3f} (nll {nll.item():.2f} w {wl.item():.3f} pen {pl.item():.3f}) "
                      f"{(time.time() - t0) / 60:.1f}min", flush=True)
            if step % args.eval_every == 0 or step >= args.steps:
                ev = evaluate()
                rec = {"step": step, "train_ema": ema, "val_nll": ev[0], "val_w": ev[1], "val_pen": ev[2]}
                logf.write(json.dumps(rec) + "\n"); logf.flush()
                print("EVAL", rec, flush=True)
                torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": step, "d": args.d}, ck)
            if step >= args.steps or (args.time_budget_min and (time.time() - t0) / 60 > args.time_budget_min):
                torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": step, "d": args.d}, ck)
                print("done at step", step, flush=True)
                return


if __name__ == "__main__":
    main()
