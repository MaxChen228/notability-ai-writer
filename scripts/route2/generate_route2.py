#!/usr/bin/env python3
"""
generate_route2.py — Route 2 CURRENT inference (v1 DiffInk: models/inkvae + models/inkdit): text (+ a style-reference
line) -> editable Notability strokes.

  1. Style prompt  = latent of a real line of yours (same note/session preferred); content = ref_text + target_text
  2. InkDiT DDIM sampling in latent space with prefix infilling + classifier-free guidance
  3. InkVAE decode -> GMM sampling -> 5D trajectory
  4. Pressure from pen speed -> 6D -> Savitzky-Golay + Schneider cubic Bezier (route2/trajectories) -> Type 15 strokes
"""

import os

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

from notability_ai.paths import DATA, DIFFINK, MODELS, OUTPUTS

sys.path.insert(0, str(DIFFINK))

from model.diffusion import Diffusion  # noqa: E402
from model.dit import DiT  # noqa: E402
from model.gmm import get_mixture_coef_max  # noqa: E402
from model.vae import VAE  # noqa: E402
from train_inkvae import pick_device  # noqa: E402
from utils.utils import ModelConfig  # noqa: E402

from notability_ai.handwriting.route2.ar_transformer import CharVocab  # noqa: E402
from notability_ai.handwriting.route2.trajectories import sequence_6d_to_notability_strokes  # noqa: E402


class InkGenerator:
    def __init__(self, vae_dir, dit_dir, dev=None, num_mixture=20):
        self.dev = dev or pick_device()
        vae_dir, dit_dir = Path(vae_dir), Path(dit_dir)
        cfg = json.loads((vae_dir / "config.json").read_text())
        self.vae = VAE(ModelConfig(cfg)).to(self.dev)
        self.vae.load_state_dict(torch.load(vae_dir / "vae.pt", map_location=self.dev, weights_only=False)["model"])
        self.vae.eval()
        dcfg = json.loads((dit_dir / "config.json").read_text())
        self.dit = DiT(ModelConfig(dcfg)).to(self.dev)
        self.dit.load_state_dict(torch.load(dit_dir / "dit.pt", map_location=self.dev, weights_only=False)["model"])
        self.dit.eval()
        meta = json.loads((dit_dir / "meta.json").read_text())
        self.mean = np.array(meta["mean"], dtype=np.float32)
        self.std = np.array(meta["std"], dtype=np.float32)
        self.vocab = CharVocab.from_json(json.loads((vae_dir / "vocab.json").read_text(encoding="utf-8")))
        self.diff = Diffusion(noise_steps=1000, device=self.dev, schedule_type="cosine")
        self.nm = num_mixture
        self.lat_dir = dit_dir

    def frames_per_char(self, lat, rows):
        r = [len(lat[x["id"]]) / max(1, len(x["label"])) for x in rows if x["id"] in lat]
        return float(np.median(r))

    @torch.no_grad()
    def generate(self, ref_lat, ref_text, target_text, fpc, steps=12, cfg=2.0, temp=0.3, seed=0):
        torch.manual_seed(seed)
        np.random.seed(seed)
        n_new = max(8, int(round(len(target_text) * fpc)))
        ref = torch.from_numpy(((ref_lat - self.mean) / self.std).astype(np.float32))
        T = len(ref) + n_new
        cond = torch.zeros(1, T, ref.shape[1])
        cond[0, : len(ref)] = ref
        cm = torch.zeros(1, T)
        cm[0, len(ref) :] = 1.0
        ids = np.array(self.vocab.encode(ref_text + target_text)[1:], dtype=np.int64) - 1
        text = torch.from_numpy(ids)[None].to(self.dev)
        pad = torch.ones(1, T, dtype=torch.bool, device=self.dev)
        z = self.diff.ddim_sample(self.dit, 1, cond.to(self.dev), text, cm.to(self.dev), pad, sampling_timesteps=steps, eta=0.0, cfg_scale=cfg)
        z = z[0, len(ref) :].cpu().numpy() * self.std + self.mean  # [n_new, C]
        out = self.vae.decode(torch.from_numpy(z).to(self.dev).T[None].float())  # [1, 123, T']
        pi, m1, m2, s1, s2, corr, pen, _ = get_mixture_coef_max(out, self.nm)
        seq = []
        for t in range(out.shape[-1]):
            k = torch.distributions.Categorical(pi[0, :, t]).sample().item()
            mu = np.array([m1[0, k, t].item(), m2[0, k, t].item()])
            sg = np.array([s1[0, k, t].item(), s2[0, k, t].item()]) * np.sqrt(temp)
            r = corr[0, k, t].item()
            cov = np.array([[sg[0] ** 2, r * sg[0] * sg[1]], [r * sg[0] * sg[1], sg[1] ** 2]])
            dx, dy = np.random.multivariate_normal(mu, cov)
            cls = int(pen[0, :, t].argmax().item())
            seq.append([dx, dy, float(cls == 0), float(cls == 1), float(cls == 2)])
            if cls == 2 and t > 8:
                break
        return np.array(seq, dtype=np.float32)


def seq5_to_seq6(seq5: np.ndarray) -> np.ndarray:
    """Add pressure/width from pen speed (fast = light, slow = heavy), mean ≈ your corpus (1.17)."""
    sp = np.hypot(seq5[:, 0], seq5[:, 1])
    pen_down = seq5[:, 2] > 0.5
    med = np.median(sp[pen_down]) if pen_down.any() else 1.0
    w = 1.17 + 0.28 * np.clip((med - sp) / max(med, 1e-3), -1.0, 1.0)
    k = np.ones(5) / 5
    w = np.convolve(np.pad(w, 2, mode="edge"), k, mode="valid")
    out = np.zeros((len(seq5), 6), dtype=np.float32)
    out[:, 0:2] = seq5[:, 0:2]
    out[:, 2] = np.clip(w, 0.7, 1.7)
    out[:, 3:] = seq5[:, 2:]
    return out


def load_rows(lat, max_len=1100, min_len=48):
    """Labeled lines that have an InkVAE latent (the DiT's training set). Needs no trajectory npz."""
    rows = {}
    for line in open(DATA / "route2_seq" / "lines_labeled.jsonl", encoding="utf-8"):
        if line.strip():
            r = json.loads(line)
            if r.get("label") and r.get("kind") != "junk" and r["id"] in lat and min_len <= r["seq_len"] <= max_len:
                rows[r["id"]] = r
    return list(rows.values())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vae", default=str(MODELS / "inkvae"))
    ap.add_argument("--dit", default=str(MODELS / "inkdit"))
    ap.add_argument("--text", required=True, help="target LaTeX / text")
    ap.add_argument("--ref-id", default="", help="reference line id (defaults to a random val-note line)")
    ap.add_argument("--steps", type=int, default=12)
    ap.add_argument("--cfg", type=float, default=2.0)
    ap.add_argument("--temp", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(OUTPUTS / "route2_sample.npz"))
    a = ap.parse_args()

    g = InkGenerator(a.vae, a.dit)
    lat = dict(np.load(Path(a.dit) / "latents.npz"))
    rows = load_rows(lat)
    ref = next((r for r in rows if r["id"] == a.ref_id), None) or rows[len(rows) // 2]
    fpc = g.frames_per_char(lat, rows)
    s5 = g.generate(lat[ref["id"]], ref["label"], a.text, fpc, steps=a.steps, cfg=a.cfg, temp=a.temp, seed=a.seed)
    s6 = seq5_to_seq6(s5)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez(a.out, seq6=s6, scale_y=ref["norm"]["scale_y"], ref_id=ref["id"], text=a.text)
    strokes = sequence_6d_to_notability_strokes(s6, 60.0, 80.0, float(ref["norm"]["scale_y"]))
    print(f"ref={ref['id']} ref_text={ref['label'][:60]!r} | generated {len(s6)} pts -> {len(strokes)} strokes -> {a.out}")


if __name__ == "__main__":
    main()
