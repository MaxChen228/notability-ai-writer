"""Route 2 smoke test: current v1 DiffInk checkpoint (models/inkvae + models/inkdit) -> one sample -> Notability strokes."""
import re
import subprocess
import sys

import numpy as np
import pytest

from notability_ai.paths import DIFFINK, MODELS, SCRIPTS

pytest.importorskip("torch")
pytest.importorskip("x_transformers")

CKPT = [MODELS / "inkvae" / "vae.pt", MODELS / "inkdit" / "dit.pt", MODELS / "inkdit" / "latents.npz"]
GEN = SCRIPTS / "route2" / "generate_route2.py"

if not all(p.exists() for p in CKPT) or not (DIFFINK / "model" / "dit.py").exists():
    pytest.skip("Route 2 checkpoint or third_party/DiffInk missing", allow_module_level=True)


def test_route2_generates_one_sample(tmp_path):
    out = tmp_path / "sample.npz"
    r = subprocess.run([sys.executable, str(GEN), "--text", "x+1", "--out", str(out)],
                       capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr[-2000:]
    m = re.search(r"generated (\d+) pts -> (\d+) strokes", r.stdout)
    assert m, r.stdout[-500:]
    assert int(m.group(1)) > 0 and int(m.group(2)) > 0
    seq6 = np.load(out)["seq6"]
    assert seq6.ndim == 2 and seq6.shape[1] == 6
