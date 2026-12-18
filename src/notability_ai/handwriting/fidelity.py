"""Line-level fidelity gate: does the written LaTeX still read correctly to a human under a knob config?

`nbw score` rewards looking like the user's ink; nothing there punishes ink that reads wrongly (a fraction bar with
an end hook reads as an arrow, prose letters dropped below the line split a word, a vector arrow collides with its
letter). This gate renders a fixed probe set (fidelity_probes.json: ~100 stratified opt-split lines + hand-written
stress lines; LaTeX only) under the baseline (shipped defaults) and under a config, with the same per-line CRN keys as
`nbw score` (f"{seed}:{id}"), and judges every line two ways:

  vision   an OpenAI vision model gets each line image with its target LaTeX and returns a strict verdict
           {read, ok, misread:[{cat, what}]}; `votes` independent runs (batches reshuffled per vote) -> majority.
           Responses are cached by (prompt version, model, effort, vote, image sha, target) in outputs/_fidelity/.
  legib    base-level glyph classifier (card + accepted wild variants, augmented) top-1 agreement with the intended
           symbol; blind to rules, line structure and prose layout, so it is a secondary signal only.

misread_rate = lines the majority verdict rejects; defect_rate = lines with a layout/structure category (DEFECT_CATS:
bar-as-arrow, split/merged words, script level, collision, structure); render failures count as both. Ship rule: see
THRESHOLD (paired non-inferiority vs the baseline on the same keys, 3 seeds = 348 lines by default).

Blind export (`--export-blind DIR --configs NAME=KNOBS ...`, export_blind): the same CRN renders for several configs,
all (config, seed, probe) rows shuffled together with a fixed RNG onto sheets of row-id + ink only (no target, no
config), plus DIR/key.json mapping each row id back; for readers (people, agents) when the vision API is unavailable.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import logging
import math
import random
import re
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from notability_ai.handwriting import engine_knobs
from notability_ai.paths import CARD, OUTPUTS

PROBES = Path(__file__).with_name("fidelity_probes.json")
CACHE = OUTPUTS / "_fidelity"
PROMPT_VERSION = "v2"
FONT_PT = 13.0
PX_PER_PT = 5.0
PEN_PT = 0.55
LEGIB_TOL = 0.005
MAX_MISREAD_DELTA = 0.03  # hard cap on a rate increase, whatever the SE (few lines must not buy a pass)
THRESHOLD = (
    "PASS iff, paired over the same (seed, line) keys vs the baseline: misread_rate delta <= min(1 SE, "
    f"{MAX_MISREAD_DELTA}) and "
    f"defect_rate delta <= min(1 SE, {MAX_MISREAD_DELTA}) and legib_top1 >= baseline - {LEGIB_TOL}"
)
CATS = (
    "rule_as_arrow",  # fraction bar / overline / minus / '=' bar reads as an arrow, or '=' as '≈'
    "word_split",  # a word reads as two or more words (letter dropped, shrunk or spaced out)
    "word_merge",  # two words read as one
    "letter_misread",  # a letter/digit reads as a different one
    "symbol_misread",  # an operator/arrow/greek/accent reads as a different symbol
    "script_level",  # base-level reads as sub/superscript or the reverse
    "collision",  # strokes overlap so a symbol is obscured
    "structure",  # fraction/radical/vector grouping unclear or wrong
    "missing_extra",  # a mark is missing or a stray mark adds meaning
    "illegible",  # cannot be read at all
    "render_fail",  # engine could not write the line (missing glyph / error); set by the gate, not the model
)
# layout/structure categories (what knob configs break; letter-shape slips are mostly the reader's noise)
DEFECT_CATS = frozenset({"rule_as_arrow", "word_split", "word_merge", "script_level", "collision", "structure", "render_fail"})
STRATA = ("vec", "sqrt", "frac", "arrow", "prose", "mixed", "script", "eq", "math", "stress")
log = logging.getLogger(__name__)


# ------------------------------------------------------------------ probe set
def load_probes(n: int | None = None) -> list[dict]:
    """Stress lines first, then opt lines in stratified round-robin order, so any prefix stays stratified."""
    d = json.loads(PROBES.read_text(encoding="utf-8"))
    probes = d["probes"]
    return probes[:n] if n else probes


def tags_of(latex: str, kind: str) -> list[str]:
    t = []
    for tag, pat in (
        ("frac", r"\\[dt]?frac"),
        ("sqrt", r"\\sqrt"),
        ("vec", r"\\vec|\\overrightarrow"),
        ("eq", r"="),
        ("arrow", r"arrow|\\to(?![a-z])|\\mapsto"),
        ("prose", r"\\text\{[^}]*[A-Za-z]{3}"),
        ("script", r"[_^]"),
    ):
        if re.search(pat, latex):
            t.append(tag)
    return [kind, *t]


def select_probes(per_stratum: dict[str, int], seed: int = 2026) -> list[dict]:
    """Draw the opt-split probe lines (used once to write fidelity_probes.json; kept for regeneration).
    Each line goes to its first matching stratum; it must render at baseline with no missing glyph."""
    from notability_ai.handwriting.naturalness import universe

    rows, _ = universe("opt", None, True, 1)
    rows = [r for r in rows if 8 <= len(r["latex"]) <= 70]
    random.Random(seed).shuffle(rows)
    bank = _bank()
    picked: dict[str, list[dict]] = {s: [] for s in per_stratum}
    for r in rows:
        tg = set(tags_of(r["latex"], r["kind"]))
        # the prose stratum is pure \text (en) lines; mixed lines have their own
        stratum = next((s for s in per_stratum if s in tg and (s != "prose" or r["kind"] == "en")), None)
        if stratum is None or len(picked[stratum]) >= per_stratum[stratum]:
            continue
        if render_strokes(r["latex"], f"0:{r['id']}", bank)[0] is None:
            continue
        picked[stratum].append({"id": r["id"], "latex": r["latex"], "kind": r["kind"], "stratum": stratum, "tags": sorted(tg)})
    out = []
    for i in range(max(per_stratum.values())):
        out += [picked[s][i] for s in per_stratum if i < len(picked[s])]
    return out


# ------------------------------------------------------------------ rendering
def _bank():
    from notability_ai.handwriting.route1_bank import LosslessPersonalBank

    return LosslessPersonalBank(str(CARD), seed=0)


def _layout(var: float | None):
    if var is None:
        return None
    from notability_ai.handwriting.layout_stats import BANK, LayoutBank

    lb = LayoutBank.load(BANK)
    lb.variability = var
    return lb


def render_strokes(latex: str, key: str, bank, layout=None) -> tuple[list[dict] | None, str]:
    """One line through the engine with the score's CRN key -> (strokes | None, failure reason)."""
    from notability_ai.handwriting.layout_fit import _reset_bank
    from notability_ai.handwriting.tex_box_engine import layout_latex_line_texbox

    _reset_bank(bank, key)
    before = sum(bank.missing.values())
    try:
        sts, _, _ = layout_latex_line_texbox(latex, 0.0, 0.0, bank, random.Random(key), fontsize=FONT_PT, max_width=1e9, layout=layout)
    except Exception:
        log.warning("render failed for %r", latex, exc_info=True)
        return None, "render_error"
    if sum(bank.missing.values()) > before:
        return None, "missing_glyph"
    return (sts, "") if sts else (None, "render_error")


def stroke_polys(sts: list[dict], step_pt: float = 0.25) -> list[np.ndarray]:
    from notability_ai.handwriting.route2.trajectories import sample_bezier_stroke_dense
    from notability_ai.handwriting.strokes import stroke_as_segs

    out = []
    for st in sts:
        a = sample_bezier_stroke_dense(stroke_as_segs(st), step_pt=step_pt)
        if len(a) >= 2:
            out.append(a[:, :2])
    return out


def line_image(polys: list[np.ndarray], px_per_pt: float = PX_PER_PT, pad_pt: float = 4.0) -> Image.Image:
    """Ink at a fixed physical scale (engine y grows downward, like the image), black on white."""
    if not polys:
        return Image.new("L", (64, 32), 255)
    pts = np.concatenate(polys)
    x0, y0 = pts.min(0) - pad_pt
    x1, y1 = pts.max(0) + pad_pt
    im = Image.new("L", (int(math.ceil((x1 - x0) * px_per_pt)), int(math.ceil((y1 - y0) * px_per_pt))), 255)
    d = ImageDraw.Draw(im)
    w = max(1, round(PEN_PT * px_per_pt))
    for p in polys:
        d.line([(float((x - x0) * px_per_pt), float((y - y0) * px_per_pt)) for x, y in p], fill=0, width=w, joint="curve")
    return im


def png_bytes(im: Image.Image) -> bytes:
    b = io.BytesIO()
    im.save(b, format="PNG", optimize=True)
    return b.getvalue()


def render_set(probes: list[dict], knobs: dict, seeds: list[int], layout_var: float | None, images: bool = True) -> list[dict]:
    """Every (seed, probe) under `knobs`: {key, probe, seed, strokes|None, reason, png|None, sha}."""
    out = []
    with engine_knobs.use(knobs):
        bank, layout = _bank(), _layout(layout_var)
        for sd in seeds:
            for p in probes:
                key = f"{sd}:{p['id']}"
                sts, why = render_strokes(p["latex"], key, bank, layout)
                png = png_bytes(line_image(stroke_polys(sts))) if sts and images else None
                out.append(
                    {"key": key, "probe": p, "seed": sd, "strokes": sts, "reason": why, "png": png, "sha": hashlib.sha1(png).hexdigest()[:16] if png else None}
                )
    return out


# ------------------------------------------------------------------ vision verdicts
BLIND_INSTRUCTIONS = """Transcribe each numbered handwritten line EXACTLY as a reader who has no idea what it is supposed to say
would read it. Do not correct and do not guess intended words: if letters are spaced or positioned so they look like
separate words, write them separated (e.g. "equ at ion"); if a letter sits lower/higher and smaller like a subscript or
superscript, write it as _x / ^x; if a bar ends in a hook or arrowhead, write an arrow; if '=' looks like '≈', write ≈;
if an accent or arrow touches the letter under it so the letter is unclear, write what you see. Use light LaTeX for
math, plain text for prose. One entry per line, i = the line number."""

INSTRUCTIONS = """You proofread handwritten math/physics notes written by a handwriting synthesizer in a real person's hand.
Each numbered image is one handwritten line. You get the LaTeX it is supposed to say (it may contain the author's own
typos or odd OCR-style LaTeX: judge against it as written; ignore pure formatting such as \\text vs math font, upright
vs italic, \\quad / \\, spacing, \\left/\\right sizes) and `blind`: how an independent reader who did NOT know the
target transcribed the ink.

For every line write `read` = what you read in the ink, then decide `ok`: true only if a human reader would read exactly
the target content. Where `blind` differs from the target, look closely at that spot: if the ink itself invites that
reading (a hooked or barbed bar, a dropped, raised or shrunken letter, a gap inside a word, an accent or arrow running
into its letter, a stray or missing mark), flag it; if the ink there is normal, recognizable handwriting and the blind
reader simply slipped, do not flag. Also flag problems the blind reader missed.
Natural handwriting variation is FINE and must NOT be flagged: slant, wobble, uneven letter sizes or spacing that still
reads as one word, quick cursive, messy but recognizable letters, a slightly long or curved bar.

Flag (ok=false, one `misread` item each) anything a reader would actually read wrongly or could not read:
- rule_as_arrow: a horizontal rule (fraction bar, overline, vinculum, minus, a bar of '=') ends in a hook, curl or
  barb so it reads as an arrow (->, <-), or '=' reads as '≈' / '~' / '⇌'
- word_split: inside a word, letters drop below/rise above the line, shrink, or gap so the word reads as separate
  pieces (e.g. "equ at ion", "Int egral")
- word_merge: two words run together and read as one
- letter_misread: a letter/digit reads as a different one (s as 3, B as 13, l as 1, a as o)
- symbol_misread: an operator/greek/accent/arrow reads as a different symbol (a stray hook on F reads as an arrow)
- script_level: a base-level symbol reads as a sub/superscript, or a script reads as base level
- collision: strokes overlap so a symbol is obscured (e.g. a vector arrow running into its letter)
- structure: numerator/denominator, radicand, vector/accent target or grouping unclear or wrong
- missing_extra: a mark is missing, or a stray mark adds meaning
- illegible: cannot be read at all
`what` names the problem concretely, e.g. "fraction bar of 1/2 reads as ->", "'equation' reads as 'equ at ion'".
One entry per line, i = the line number."""

BLIND_SCHEMA = {
    "type": "object",
    "properties": {
        "lines": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"i": {"type": "integer"}, "read": {"type": "string"}},
                "required": ["i", "read"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["lines"],
    "additionalProperties": False,
}

SCHEMA = {
    "type": "object",
    "properties": {
        "lines": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "i": {"type": "integer"},
                    "read": {"type": "string"},
                    "ok": {"type": "boolean"},
                    "misread": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {"cat": {"type": "string", "enum": [c for c in CATS if c != "render_fail"]}, "what": {"type": "string"}},
                            "required": ["cat", "what"],
                            "additionalProperties": False,
                        },
                    },
                },
                "required": ["i", "read", "ok", "misread"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["lines"],
    "additionalProperties": False,
}


def parse_verdicts(text: str, n: int) -> list[dict]:
    """Model output -> exactly n verdicts {read, ok, misread:[{cat, what}]} in line order (i = 1..n).
    Tolerates code fences, bare-string misread items (-> symbol_misread) and unknown categories; ok=false with no item
    gets a placeholder item; ok=true drops items. Raises ValueError when a line is missing or the JSON is unusable."""
    s = text.strip()
    s = re.sub(r"^```(?:json)?\s*|\s*```$", "", s)
    d = json.loads(s)
    lines = d["lines"] if isinstance(d, dict) else d
    by_i: dict[int, dict] = {}
    for e in lines:
        i = int(e["i"])
        items = []
        for m in e.get("misread") or []:
            if isinstance(m, str):
                m = {"cat": "symbol_misread", "what": m}
            cat = m.get("cat") if m.get("cat") in CATS else "symbol_misread"
            items.append({"cat": cat, "what": str(m.get("what", ""))[:200]})
        ok = bool(e["ok"])
        if not ok and not items:
            items = [{"cat": "symbol_misread", "what": "(unspecified)"}]
        by_i[i] = {"read": str(e.get("read", ""))[:300], "ok": ok, "misread": [] if ok else items}
    missing = [i for i in range(1, n + 1) if i not in by_i]
    if missing:
        raise ValueError(f"verdicts missing for lines {missing}")
    return [by_i[i] for i in range(1, n + 1)]


def parse_reads(text: str, n: int) -> list[str]:
    """Blind-transcription output -> n reads in line order; raises ValueError when a line is missing."""
    d = json.loads(re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip()))
    by_i = {int(e["i"]): str(e["read"])[:300] for e in (d["lines"] if isinstance(d, dict) else d)}
    missing = [i for i in range(1, n + 1) if i not in by_i]
    if missing:
        raise ValueError(f"reads missing for lines {missing}")
    return [by_i[i] for i in range(1, n + 1)]


class VisionJudge:
    """Batched OpenAI vision verdicts with an append-only cache (outputs/_fidelity/vision_cache.jsonl)."""

    def __init__(self, model: str | None = None, effort: str = "low", batch: int = 8, workers: int = 6):
        from notability_ai.agent.llm import _OpenAIBase

        self._base = _OpenAIBase("openai", model)
        self.model, self.effort, self.batch, self.workers = self._base.name, effort, batch, workers
        CACHE.mkdir(parents=True, exist_ok=True)
        self.path = CACHE / "vision_cache.jsonl"
        self.cache: dict[str, dict] = {}
        if self.path.exists():
            for ln in self.path.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    e = json.loads(ln)
                    self.cache[e["k"]] = e["v"]
        self._lock = threading.Lock()
        self.calls = 0
        self.tokens = {"in": 0, "out": 0}

    def key(self, sha: str, latex: str, vote: int) -> str:
        return hashlib.sha1(f"{PROMPT_VERSION}|{self.model}|{self.effort}|{vote}|{sha}|{latex}".encode()).hexdigest()

    def _call(self, instructions: str, content: list[dict[str, Any]], schema: dict, parse):
        kw: dict[str, Any] = {
            "model": self.model,
            "instructions": instructions,
            "input": [{"role": "user", "content": content}],
            "text": {"format": {"type": "json_schema", "name": "lines", "schema": schema, "strict": True}},
            "reasoning": {"effort": self.effort},
        }
        if self.effort == "none":
            kw["temperature"] = 0
        err: Exception | None = None
        for attempt in range(3):
            try:
                r = self._base._client.responses.create(**kw)
                with self._lock:
                    self.calls += 1
                    if r.usage:
                        self.tokens["in"] += r.usage.input_tokens
                        self.tokens["out"] += r.usage.output_tokens
                return parse(r.output_text or "")
            except Exception as e:  # noqa: BLE001  (API / parse errors: retry, then fail loudly)
                err = e
                log.warning("vision call attempt %d failed: %s", attempt + 1, str(e)[:200])
                time.sleep(2 * (attempt + 1))
        raise RuntimeError(f"vision call failed after retries: {err}")

    def _request(self, items: list[tuple[bytes, str]]) -> list[dict]:
        """Two stages on one batch: a blind transcription (no targets), then the verdict with target + blind read."""
        imgs = [{"type": "input_image", "image_url": "data:image/png;base64," + base64.b64encode(png).decode(), "detail": "high"} for png, _ in items]
        n = len(items)
        content: list[dict[str, Any]] = [{"type": "input_text", "text": f"{n} lines follow."}]
        for j, im in enumerate(imgs, 1):
            content += [{"type": "input_text", "text": f"Line {j}:"}, im]
        blind = self._call(BLIND_INSTRUCTIONS, content, BLIND_SCHEMA, lambda t: parse_reads(t, n))
        content = [{"type": "input_text", "text": f"{n} lines follow."}]
        for j, (im, (_, latex), br) in enumerate(zip(imgs, items, blind), 1):
            content += [{"type": "input_text", "text": f"Line {j} target LaTeX: {latex}\nLine {j} blind: {br}"}, im]
        verdicts = self._call(INSTRUCTIONS, content, SCHEMA, lambda t: parse_verdicts(t, n))
        return [{**v, "blind": br} for v, br in zip(verdicts, blind)]

    def judge(self, lines: list[tuple[str, bytes, str]], votes: int) -> list[list[dict]]:
        """lines = [(sha, png, latex)] -> per line, `votes` verdicts. Each vote batches the uncached lines in a
        vote-specific shuffled order, so batch context does not repeat across votes."""
        out: list[list[dict | None]] = [[None] * votes for _ in lines]
        jobs = []
        for v in range(votes):
            todo = []
            for li, (sha, _, latex) in enumerate(lines):
                hit = self.cache.get(self.key(sha, latex, v))
                if hit is not None:
                    out[li][v] = hit
                else:
                    todo.append(li)
            random.Random(v).shuffle(todo)
            jobs += [(v, todo[b : b + self.batch]) for b in range(0, len(todo), self.batch)]

        def run(job):
            v, idx = job
            res = self._request([(lines[li][1], lines[li][2]) for li in idx])
            with self._lock, self.path.open("a", encoding="utf-8") as f:
                for li, verdict in zip(idx, res):
                    k = self.key(lines[li][0], lines[li][2], v)
                    self.cache[k] = verdict
                    f.write(json.dumps({"k": k, "v": verdict}, ensure_ascii=False) + "\n")
                    out[li][v] = verdict

        if jobs:
            with ThreadPoolExecutor(self.workers) as ex:
                list(ex.map(run, jobs))
        return out  # type: ignore[return-value]


def majority(votes: list[dict]) -> dict:
    """Majority of the vote verdicts: ok if more than half say ok; categories flagged by at least half the votes
    (or, if none reaches that, those of the failing votes)."""
    n = len(votes)
    n_ok = sum(v["ok"] for v in votes)
    ok = n_ok * 2 > n
    cats: Counter = Counter()
    for v in votes:
        cats.update({m["cat"] for m in v["misread"]})
    keep = [c for c, k in cats.items() if 2 * k >= n] or list(cats)
    whats = [m["what"] for v in votes if not v["ok"] for m in v["misread"]]
    return {
        "ok": ok,
        "cats": [] if ok else sorted(keep),
        "what": [] if ok else whats[:3],
        "read": votes[0]["read"],
        "blind": votes[0].get("blind", ""),
        "agree": max(n_ok, n - n_ok) / n,
    }


# ------------------------------------------------------------------ glyph legibility (secondary signal)
LEGIB_VERSION = "legib-v1"


def _legib_net():
    """Glyph classifier over card + accepted wild variants (8x augmented), cached by the card files' content."""
    import torch

    from notability_ai.handwriting import wild_bank as W

    card = json.loads(Path(CARD).read_text(encoding="utf-8"))
    wild_path = Path(engine_knobs.DEFAULT.wild_card)
    wild_path = wild_path if wild_path.is_absolute() else W.PENMARK / wild_path
    h = hashlib.sha1(LEGIB_VERSION.encode())
    for p in (Path(CARD), wild_path):
        h.update(p.read_bytes() if p.exists() else b"-")
    path = CACHE / f"legib_{h.hexdigest()[:12]}.pt"
    classes = sorted(card["symbols"])
    if path.exists():
        st = torch.load(path, map_location="cpu")
        net = W._classifier()(len(st["classes"]))
        net.load_state_dict(st["state"])
        net.to(W._device()).eval()
        return net, st["classes"]
    ci = {c: i for i, c in enumerate(classes)}
    xh = float(card["x_height_guide"])
    rng = random.Random(0)
    X, Z, y = [], [], []
    wild = W.load_symbols(wild_path) if wild_path.exists() else {}
    for sym, vs in card["symbols"].items():
        for v in vs + wild.get(sym, []):
            pl = W._variant_polys(v)
            if not pl:
                continue
            for a in range(8):
                X.append(W._raster(pl, rng if a else None))
                Z.append(W._scalars(pl, float(v.get("x_height_guide", xh))) + np.float32(rng.gauss(0, 0.05) if a else 0))
                y.append(ci[sym])
    net = W._fit_classifier(np.stack(X), np.stack(Z), np.array(y), len(classes), epochs=12)
    CACHE.mkdir(parents=True, exist_ok=True)
    torch.save({"state": {k: v.cpu() for k, v in net.state_dict().items()}, "classes": classes}, path)
    return net, classes


def glyph_units(sts: list[dict], classes: set[str]) -> list[tuple[str, list[np.ndarray]]]:
    """Base-level rendered glyphs (grouped by gid) whose intended symbol the classifier knows."""
    from notability_ai.handwriting.strokes import stroke_pts

    g: dict[Any, list[np.ndarray]] = defaultdict(list)
    sym: dict[Any, str] = {}
    for st in sts:
        if st.get("gid") is None or st.get("lvl", "") != "" or st.get("sym") not in classes:
            continue
        p = np.asarray(stroke_pts(st))[:, :2]
        if len(p) >= 2:
            g[st["gid"]].append(p)
            sym[st["gid"]] = st["sym"]
    return [(sym[k], v) for k, v in g.items()]


def legibility(rendered: list[dict], knobs: dict, net_classes) -> dict:
    from notability_ai.handwriting import wild_bank as W

    net, classes = net_classes
    ci = {c: i for i, c in enumerate(classes)}
    units = [u for r in rendered if r["strokes"] for u in glyph_units(r["strokes"], set(ci))]
    if not units:
        return {"top1": None, "n": 0, "conf": []}
    with engine_knobs.use(knobs):
        exh = FONT_PT * engine_knobs.current().xh_frac
    P = W._predict(net, np.stack([W._raster(u[1]) for u in units]), np.stack([W._scalars(u[1], exh) for u in units]))
    lab = np.array([ci[u[0]] for u in units])
    top = P.argmax(1)
    bad = Counter(f"{u[0]}->{classes[t]}" for u, t, lb in zip(units, top, lab) if t != lb)
    return {"top1": round(float((top == lab).mean()), 4), "n": len(units), "conf": bad.most_common(8)}


# ------------------------------------------------------------------ report
def _summary(rendered: list[dict], verdicts: list[dict] | None) -> dict:
    n = len(rendered)
    fail = np.zeros(n)
    defect = np.zeros(n)
    cats: Counter = Counter()
    by: dict[str, list[float]] = defaultdict(list)
    for j, r in enumerate(rendered):
        if r["strokes"] is None:
            fail[j], cs = 1, ["render_fail"]
        elif verdicts is not None:
            fail[j], cs = (not verdicts[j]["ok"]), verdicts[j]["cats"]
        else:
            cs = []
        cats.update(cs)
        defect[j] = bool(DEFECT_CATS.intersection(cs))
        for t in {r["probe"]["stratum"], *r["probe"]["tags"]}:
            by[t].append(fail[j])
    out: dict[str, Any] = {"render_fail": int(sum(r["strokes"] is None for r in rendered))}
    if verdicts is not None:
        out |= {
            "misread_rate": round(float(fail.mean()), 4),
            "se": round(float(fail.std(ddof=1) / math.sqrt(n)), 4) if n > 1 else None,
            "defect_rate": round(float(defect.mean()), 4),
            "by_kind": {k: round(float(np.mean(v)), 3) for k, v in sorted(by.items())},
            "n_by_kind": {k: len(v) for k, v in sorted(by.items())},
            "cats": {c: round(k / n, 4) for c, k in cats.most_common()},
        }
    return out | {"_fail": fail, "_defect": defect}


def _paired(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """Mean paired difference a - b over the same (seed, line) keys and its standard error."""
    d = a - b
    se = float(d.std(ddof=1) / math.sqrt(len(d))) if len(d) > 1 else 0.0
    return round(float(d.mean()), 4), round(se, 4)


def _font(size: int):
    """A Unicode font for the sheet (verdicts quote Greek/math symbols); PIL's default font as fallback."""
    for f in ("/System/Library/Fonts/Supplemental/Arial Unicode.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(f, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def contact_sheet(base: list[dict], cfg: list[dict] | None, vb: list[dict] | None, vc: list[dict] | None, path: Path, col_w: int = 760) -> Path:
    """One row per line: target LaTeX (+ verdicts) | baseline | config. Rows the config fails and baseline passes come first."""
    font, small = _font(15), _font(13)
    cfg = cfg or base
    vc = vc if vc is not None else vb

    def bad(rs, vs, j):
        return rs[j]["strokes"] is None or (vs is not None and not vs[j]["ok"])

    order = sorted(range(len(base)), key=lambda j: (-(bad(cfg, vc, j) and not bad(base, vb, j)), -bad(cfg, vc, j), -bad(base, vb, j), j))
    rows = []
    for j in order:
        cells = []
        for rs, vs in ((base, vb), (cfg, vc)):
            r = rs[j]
            im = Image.open(io.BytesIO(r["png"])).convert("RGB") if r["png"] else Image.new("RGB", (200, 40), (255, 220, 220))
            if im.width > col_w:
                im = im.resize((col_w, max(1, round(im.height * col_w / im.width))), Image.LANCZOS)
            note = f"RENDER FAIL ({r['reason']})" if r["strokes"] is None else ("" if vs is None or vs[j]["ok"] else "; ".join(vs[j]["what"])[:110])
            cells.append((im, note))
        h = max(c[0].height for c in cells) + 22
        rows.append((j, cells, max(h, 70)))
    W_ = 420 + 2 * col_w + 40
    sheet = Image.new("RGB", (W_, sum(h for *_, h in rows) + 30), "white")
    d = ImageDraw.Draw(sheet)
    d.text((10, 6), "target", fill="black", font=font)
    d.text((440, 6), "baseline", fill="black", font=font)
    d.text((460 + col_w, 6), "config", fill="black", font=font)
    y = 30
    for j, cells, h in rows:
        p = base[j]["probe"]
        txt = p["latex"]
        wrapped = [txt[i : i + 48] for i in range(0, len(txt), 48)][:4]
        d.text((10, y + 4), f"[{base[j]['key']}] {p['stratum']}", fill=(90, 90, 90), font=small)
        for k, ln in enumerate(wrapped):
            d.text((10, y + 20 + 16 * k), ln, fill="black", font=small)
        for c, x in zip(cells, (430, 450 + col_w)):
            sheet.paste(c[0], (x, y + 2))
            if c[1]:
                d.text((x, y + h - 18), c[1], fill=(200, 0, 0), font=small)
        d.line([(0, y + h - 1), (W_, y + h - 1)], fill=(200, 200, 200))
        y += h
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path)
    return path


def run(
    knobs: dict,
    layout: float | None = None,
    n: int | None = None,
    seed: int = 0,
    seeds: int = 3,
    votes: int = 3,
    vision: bool = True,
    model: str | None = None,
    effort: str = "low",
    batch: int = 8,
    legib: bool = True,
    legib_seeds: int = 4,
    out: Path | None = None,
) -> dict:
    t0 = time.time()
    logging.getLogger("notability_ai").setLevel(logging.ERROR)
    probes = load_probes(n)
    seed_list = list(range(seed, seed + seeds))
    same = not knobs
    base = render_set(probes, {}, seed_list, layout)
    cfg = base if same else render_set(probes, knobs, seed_list, layout)
    judge = VisionJudge(model, effort, batch) if vision else None
    vb = vc = None
    agreement = None
    if judge is not None:
        allr = base if same else base + cfg
        idx = [j for j, r in enumerate(allr) if r["png"]]
        raw = judge.judge([(allr[j]["sha"], allr[j]["png"], allr[j]["probe"]["latex"]) for j in idx], votes)
        ver: list[dict] = [{"ok": False, "cats": ["render_fail"], "what": [], "read": "", "blind": "", "agree": 1.0}] * len(allr)
        for j, vs in zip(idx, raw):
            ver[j] = majority(vs)
        vb, vc = ver[: len(base)], (ver[: len(base)] if same else ver[len(base) :])
        if votes > 1:
            agreement = round(float(np.mean([m["agree"] for j, m in enumerate(ver) if allr[j]["png"]])), 4)
    sb, sc = _summary(base, vb), _summary(cfg, vc)
    fb, fc = sb.pop("_fail"), sc.pop("_fail")
    db, dc = sb.pop("_defect"), sc.pop("_defect")
    if legib:  # cheap, so over more seeds than the vision check (glyph counts per line are small)
        nc = _legib_net()
        extra = list(range(seed + seeds, seed + max(seeds, legib_seeds)))
        lb = base + render_set(probes, {}, extra, layout, images=False)
        sb["legib"] = legibility(lb, {}, nc)
        sc["legib"] = sb["legib"] if same else legibility(cfg + render_set(probes, knobs, extra, layout, images=False), knobs, nc)
    res: dict[str, Any] = {
        "gate": "fidelity",
        "prompt_version": PROMPT_VERSION,
        "probes": len(probes),
        "seeds": seed_list,
        "lines": len(base),
        "knobs": dict(knobs),
        "layout": layout,
        "vision": {
            "model": judge.model,
            "effort": effort,
            "votes": votes,
            "batch": batch,
            "api_calls": judge.calls,
            "tokens": judge.tokens,
            "vote_agreement": agreement,
        }
        if judge
        else None,
        "config": sc,
        "baseline": sb,
    }
    if vb is not None:
        d_mis, se_mis = _paired(fc, fb)
        d_def, se_def = _paired(dc, db)
        lg_ok = not legib or sc["legib"]["top1"] is None or sc["legib"]["top1"] >= sb["legib"]["top1"] - LEGIB_TOL
        res["delta"] = {
            "misread": d_mis,
            "misread_se": se_mis,
            "defect": d_def,
            "defect_se": se_def,
            "legib": round(sc["legib"]["top1"] - sb["legib"]["top1"], 4) if legib else None,
        }
        res["pass"] = bool(d_mis <= min(se_mis, MAX_MISREAD_DELTA) and d_def <= min(se_def, MAX_MISREAD_DELTA) and lg_ok)
        res["threshold"] = THRESHOLD
        worse = [j for j in np.argsort(-(fc - fb), kind="stable") if fc[j] > fb[j]]
        res["top_misreads"] = [{"key": cfg[j]["key"], "latex": cfg[j]["probe"]["latex"], "cats": vc[j]["cats"], "what": vc[j]["what"][:1]} for j in worse[:12]]
    tag = hashlib.sha1(json.dumps([knobs, layout, seed_list, len(probes)], sort_keys=True).encode()).hexdigest()[:8]
    outdir = out or CACHE / "runs"
    k0 = len(probes)  # the sheet shows the first seed only
    res["sheet"] = str(contact_sheet(base[:k0], None if same else cfg[:k0], vb[:k0] if vb else None, vc[:k0] if vc else None, outdir / f"fidelity_{tag}.png"))
    if vb is not None:  # every line's verdicts, for whoever has to fix what the gate flagged
        lines_file = outdir / f"fidelity_{tag}.jsonl"
        with lines_file.open("w", encoding="utf-8") as f:
            pick = ("ok", "cats", "what", "read", "blind", "agree")
            for rb, b_, c_ in zip(base, vb, vc):
                f.write(
                    json.dumps(
                        {
                            "key": rb["key"],
                            "latex": rb["probe"]["latex"],
                            "stratum": rb["probe"]["stratum"],
                            "baseline": {k: b_[k] for k in pick},
                            "config": {k: c_[k] for k in pick},
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
        res["lines_file"] = str(lines_file)
    res["secs"] = round(time.time() - t0, 1)
    return res


# ------------------------------------------------------------------ blind export (human / agent readers)
BLIND_PX_PER_PT = 6.0  # sheet ink scale: x-height ~44px, a comma's tail and a 0/O aspect stay visible
BLIND_MAX_W = 2000  # line images wider than this are scaled down to fit (long prose lines only)
BLIND_LABEL_W = 190
BLIND_SHUFFLE_SEED = 20261211


def blind_plan(n_rows: int, per_sheet: int = 10, shuffle_seed: int = BLIND_SHUFFLE_SEED) -> list[tuple[int, str]]:
    """Shuffle rows 0..n-1 with a fixed RNG and cut them into sheets -> [(row index, row id)] in sheet order.
    Row ids are 'S<sheet>-<slot>' (1-based, zero-padded), e.g. S003-07."""
    order = list(range(n_rows))
    random.Random(shuffle_seed).shuffle(order)
    n_sheets = max(1, math.ceil(n_rows / per_sheet))
    w = max(2, len(str(n_sheets)))
    return [(j, f"S{k // per_sheet + 1:0{w}d}-{k % per_sheet + 1:02d}") for k, j in enumerate(order)]


def blind_key(rows: list[dict], plan: list[tuple[int, str]]) -> list[dict]:
    """The answer key: one entry per sheet row, in sheet order. `rows` are {config, seed, probe, strokes, reason}."""
    out = []
    for j, rid in plan:
        r = rows[j]
        p = r["probe"]
        out.append(
            {
                "row": rid,
                "config": r["config"],
                "seed": r["seed"],
                "probe": p["id"],
                "latex": p["latex"],
                "kind": p["kind"],
                "stratum": p["stratum"],
                "render_fail": r["strokes"] is None,
                "reason": r["reason"],
            }
        )
    return out


def _blind_row_image(sts: list[dict] | None) -> Image.Image:
    if sts is None:
        im = Image.new("L", (360, 90), 255)
        ImageDraw.Draw(im).text((12, 26), "(blank)", fill=0, font=_font(30))
        return im
    im = line_image(stroke_polys(sts), px_per_pt=BLIND_PX_PER_PT)
    if im.width > BLIND_MAX_W:
        im = im.resize((BLIND_MAX_W, max(1, round(im.height * BLIND_MAX_W / im.width))), Image.LANCZOS)
    return im


def blind_sheet(rows: list[tuple[str, list[dict] | None]], path: Path) -> Path:
    """One sheet: row id at left, the line ink (or '(blank)') at a fixed physical scale; no target, no config."""
    font = _font(30)
    cells = [(rid, _blind_row_image(sts)) for rid, sts in rows]
    hs = [max(110, im.height + 24) for _, im in cells]
    W_ = BLIND_LABEL_W + max(im.width for _, im in cells) + 30
    sheet = Image.new("L", (W_, sum(hs) + 2), 255)
    d = ImageDraw.Draw(sheet)
    y = 0
    for (rid, im), h in zip(cells, hs):
        d.text((12, y + h // 2 - 18), rid, fill=0, font=font)
        sheet.paste(im, (BLIND_LABEL_W, y + (h - im.height) // 2))
        y += h
        d.line([(0, y), (W_, y)], fill=170, width=2)
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path, optimize=True)
    return path


def export_blind(
    configs: dict[str, dict],
    out: Path,
    seeds: int = 2,
    seed: int = 0,
    layout: float | None = None,
    n: int | None = None,
    per_sheet: int = 10,
    shuffle_seed: int = BLIND_SHUFFLE_SEED,
) -> dict:
    """Render every (config, seed, probe) line with the gate's CRN keys, shuffle all rows together and write blind
    sheets (out/sheets/S###.png) plus the answer key (out/key.json). `configs` maps a name to knob overrides of the
    engine defaults ({} = shipped)."""
    t0 = time.time()
    logging.getLogger("notability_ai").setLevel(logging.ERROR)
    probes = load_probes(n)
    seed_list = list(range(seed, seed + seeds))
    rows = []
    for name, knobs in configs.items():
        rows += [{**r, "config": name} for r in render_set(probes, knobs, seed_list, layout, images=False)]
    plan = blind_plan(len(rows), per_sheet, shuffle_seed)
    key = blind_key(rows, plan)
    sheets = []
    for k in range(0, len(plan), per_sheet):
        chunk = plan[k : k + per_sheet]
        sheet_id = chunk[0][1].split("-")[0]
        sheets.append(str(blind_sheet([(rid, rows[j]["strokes"]) for j, rid in chunk], out / "sheets" / f"{sheet_id}.png")))
    meta = {
        "configs": {k: dict(v) for k, v in configs.items()},
        "seeds": seed_list,
        "probes": len(probes),
        "layout": layout,
        "per_sheet": per_sheet,
        "shuffle_seed": shuffle_seed,
        "px_per_pt": BLIND_PX_PER_PT,
        "sheets": sheets,
        "rows": key,
    }
    (out / "key.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    return {
        "export": "blind",
        "rows": len(key),
        "sheets": len(sheets),
        "render_fail": {c: sum(r["render_fail"] for r in key if r["config"] == c) for c in configs},
        "key": str(out / "key.json"),
        "sheet_dir": str(out / "sheets"),
        "secs": round(time.time() - t0, 1),
    }
