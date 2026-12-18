#!/usr/bin/env python3
"""
train_inkvae.py — Stage A of Route 2 v1 DiffInk recipe (CURRENT): train InkVAE on the user's own ink.

InkVAE = conv encoder -> latent z (4x compressed) -> conv+Transformer decoder with GMM/pen head,
regularised by (i) CTC OCR loss on z (keeps glyph/content info in the latent)
and (ii) a style classifier loss on z (note/session id as pseudo-writer -> keeps pen-hand dynamics).

Uses the MIT-licensed DiffInk modules vendored in third_party/DiffInk. Runs on MPS/CUDA/CPU.
"""

import os

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")  # CTC loss falls back to CPU on MPS
import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

from notability_ai.paths import DATA, DIFFINK, MODELS

sys.path.insert(0, str(DIFFINK))

from model.gmm import get_loss, get_mixture_coef_max  # noqa: E402
from model.vae import VAE  # noqa: E402
from utils.mask import downsample_mask  # noqa: E402
from utils.utils import ModelConfig  # noqa: E402

from notability_ai.handwriting.route2.ar_transformer import CharVocab  # noqa: E402

STRIDES = (2, 2, 1)  # total compression 4x (8x makes CTC infeasible for dense LaTeX lines)
COMP = int(np.prod(STRIDES))
CLIP = 12.0


def pick_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def seq5(seq6: np.ndarray) -> np.ndarray:
    """6D raw [dx,dy,w,p_down,p_up,p_eos] -> DiffInk 5D [dx,dy,p_down,p_up,p_eos] (clipped deltas)."""
    a = seq6[:, [0, 1, 3, 4, 5]].astype(np.float32).copy()
    a[:, :2] = np.clip(a[:, :2], -CLIP, CLIP)
    return a


def load_corpus(max_len, min_len):
    npz = np.load(DATA / "route2_seq" / "trajectories_6d.npz")
    keys = set(npz.keys())
    rows = {}
    for line in open(DATA / "route2_seq" / "lines_labeled.jsonl", encoding="utf-8"):
        if line.strip():
            r = json.loads(line)
            if r.get("label") and r.get("kind") != "junk" and r["id"] in keys and min_len <= r["seq_len"] <= max_len:
                rows[r["id"]] = r
    rows = list(rows.values())
    data = {r["id"]: seq5(npz[r["id"]]) for r in rows}
    return rows, data


def make_batch(items, vocab, note2id, train):
    seqs, texts, wr = [], [], []
    for r, a in items:
        a = a.copy()
        if train:
            a[:, :2] *= random.uniform(0.92, 1.08)
        seqs.append(torch.from_numpy(a))
        texts.append(torch.tensor(vocab.encode(r["label"])[1:], dtype=torch.long))  # drop <bos>; ids >= 1 (0 = pad)
        wr.append(note2id[r["note"]])
    T = max(len(s) for s in seqs)
    T = ((T + COMP - 1) // COMP) * COMP
    pad_val = torch.tensor([0, 0, 0, 0, 1], dtype=torch.float32)
    batch = torch.stack([torch.cat([s, pad_val.repeat(T - len(s), 1)], 0) for s in seqs])
    mask = torch.zeros(len(seqs), T)
    for i, s in enumerate(seqs):
        mask[i, : len(s)] = 1.0
    L = max(len(t) for t in texts)
    text = torch.full((len(texts), L), -1, dtype=torch.long)
    for i, t in enumerate(texts):
        text[i, : len(t)] = t - 1  # vae adds +1 back so blank(0) stays free; ids are 0-based here
    return batch, mask, text, torch.tensor(wr)


def buckets(items, bs, shuffle):
    idx = sorted(range(len(items)), key=lambda i: len(items[i][1]))
    bl = [idx[i : i + bs] for i in range(0, len(idx), bs)]
    if shuffle:
        random.shuffle(bl)
    return bl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--bs", type=int, default=24)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--max-len", type=int, default=1100)
    ap.add_argument("--min-len", type=int, default=48)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--time-budget-min", type=float, default=0)
    ap.add_argument("--out", type=str, default=str(MODELS / "inkvae"))
    ap.add_argument("--w-ctc", type=float, default=1.0)
    ap.add_argument("--w-style", type=float, default=0.1)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    dev = pick_device()
    print("device", dev, flush=True)
    import zlib

    notes_p = out / "notes.json"
    note2id = json.loads(notes_p.read_text(encoding="utf-8")) if notes_p.exists() else {}
    MAX_WRITERS = 600

    def refresh():
        """Re-read the (growing) labeled corpus; stable val split by note hash; stable note->style ids."""
        rows, data = load_corpus(args.max_len, args.min_len)
        for n in sorted({r["note"] for r in rows}):
            if n not in note2id and len(note2id) < MAX_WRITERS:
                note2id[n] = len(note2id)
        notes_p.write_text(json.dumps(note2id, ensure_ascii=False), encoding="utf-8")
        rows = [r for r in rows if r["note"] in note2id]
        is_val = lambda r: zlib.crc32(r["note"].encode()) % 12 == 0
        tr_ = [(r, data[r["id"]]) for r in rows if not is_val(r)]
        va_ = [(r, data[r["id"]]) for r in rows if is_val(r)]
        return tr_, va_, len({r["note"] for r in rows})

    tr, va, n_notes = refresh()
    vp = out / "vocab.json"
    if vp.exists():
        vocab = CharVocab.from_json(json.loads(vp.read_text(encoding="utf-8")))
    else:
        vocab = CharVocab.build([r["label"] for r, _ in tr], min_count=1)
        vp.write_text(json.dumps(vocab.to_json(), ensure_ascii=False), encoding="utf-8")
    print(f"train {len(tr)} val {len(va)} notes {n_notes} vocab {len(vocab.itos)}", flush=True)

    cfg = dict(
        in_channels=5,
        latent_dim=384,
        hidden_dims=[128, 256, 384],
        decoder_dims=[384, 256, 128],
        decoder_output_dim=123,
        num_text_embedding=len(vocab.itos) + 2,
        trans_hidden_dim=256,
        trans_num_heads=4,
        trans_num_layers=3,
        ocr_hidden_dim=384,
        ocr_num_heads=4,
        ocr_num_layers=3,
        num_writer=MAX_WRITERS,
        style_classifier_dim=384,
        strides=list(STRIDES),
    )
    vae = VAE(ModelConfig(cfg)).to(dev)
    print("params %.1fM" % (sum(p.numel() for p in vae.parameters()) / 1e6), flush=True)
    opt = torch.optim.AdamW(vae.parameters(), lr=args.lr, betas=(0.9, 0.99), weight_decay=1e-4)
    ck = out / "vae.pt"
    step = 0
    ep0 = 0
    if ck.exists():
        st = torch.load(ck, map_location=dev)
        vae.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        step = st["step"]
        ep0 = st["epoch"] + 1
        print("resumed epoch", ep0, "step", step, flush=True)
    (out / "config.json").write_text(json.dumps(cfg), encoding="utf-8")

    def compute(batch, mask, text, wr, train):
        batch, mask, text, wr = batch.to(dev), mask.to(dev), text.to(dev), wr.to(dev)
        pad_mask = downsample_mask(mask, COMP)
        data_ = batch.permute(0, 2, 1)
        output, ctc, kl, sty = vae(data_, pad_mask, text.clone(), wr, args.w_ctc > 0, args.w_style > 0)
        pi, m1, m2, s1, s2, corr, pen, pen_logits = get_mixture_coef_max(output, num_mixture=20)
        ld, lc = get_loss(pi, m1, m2, s1, s2, corr, pen, pen_logits, data_[:, :1], data_[:, 1:2], data_[:, 2:])
        gmm = (ld * mask).sum() / mask.sum()
        total = 0.1 * gmm + 1.0 * lc + 1e-7 * kl + args.w_ctc * ctc + args.w_style * sty
        return total, dict(gmm=gmm.item(), pen=lc.item(), kl=kl.item(), ctc=float(ctc), sty=float(sty))

    t0 = time.time()
    vae.train()
    stop = False
    log = open(out / "log.jsonl", "a")
    for ep in range(ep0, args.epochs):
        if ep > ep0:
            tr, va, n_notes = refresh()
            print(f"[refresh] train {len(tr)} val {len(va)} notes {n_notes}", flush=True)
        agg = {}
        nb = 0
        for b in buckets(tr, args.bs, True):
            batch = make_batch([tr[i] for i in b], vocab, note2id, True)
            loss, m = compute(*batch, True)
            if not torch.isfinite(loss):
                continue
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(vae.parameters(), 10.0)
            opt.step()
            step += 1
            nb += 1
            for k, v in m.items():
                agg[k] = agg.get(k, 0) + v
            if step % 25 == 0:
                print(f"ep {ep} step {step} " + " ".join(f"{k} {v:.3f}" for k, v in m.items()) + f" | {(time.time() - t0) / 60:.1f}min", flush=True)
            if (args.max_steps and step >= args.max_steps) or (args.time_budget_min and (time.time() - t0) / 60 > args.time_budget_min):
                stop = True
                break
        vae.eval()
        vm = {}
        vn = 0
        with torch.no_grad():
            for b in buckets(va, args.bs, False)[:25]:
                _, m = compute(*make_batch([va[i] for i in b], vocab, note2id, False), False)
                for k, v in m.items():
                    vm[k] = vm.get(k, 0) + v
                vn += 1
        vae.train()
        rec = {"epoch": ep, "step": step, "train": {k: v / max(nb, 1) for k, v in agg.items()}, "val": {k: v / max(vn, 1) for k, v in vm.items()}}
        log.write(json.dumps(rec) + "\n")
        log.flush()
        print("EPOCH", json.dumps(rec), flush=True)
        torch.save({"model": vae.state_dict(), "opt": opt.state_dict(), "step": step, "epoch": ep}, ck)
        if stop:
            break
    print("done", flush=True)


if __name__ == "__main__":
    main()
