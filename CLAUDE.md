# notability-ai-writer — Project Instructions

- Location: `~/project/MaxChen228/notability-ai-writer`; GitHub `MaxChen228/notability-ai-writer` (private). Personal handwriting data (`data/`, `models/`, `outputs/`) stays local & gitignored.
- **Never commit** `data/`, `outputs/`, `models/`, `.ntb`, `.pdf`, `.jsonl`, `.npz`.
- Always preserve **BOTH** backends:
  - **Route 1**: Lossless native cubic Bézier personal glyph/word bank (zero resampling, direct control-point affine transform, size-matched sampling).
  - **Route 2**: 6D online vector trajectory generative AI (`[dx, dy, pressure, p_down, p_up, p_eos]`, DiffInk 5D compatible, Savitzky-Golay + Schneider cubic Bézier post-processing).
- `.ntb` Writer invariants (verified on Mac Desktop v26.50.1 & iPad 16.15.1):
  - `ZIP_STORED` (method 0)
  - Required entries: `version` (`b"1"`), `noteBundle` (Root `f7=24`, no `f2`), `assets/<sha512>.pdf`, `manifest.json`, `thumbnail.png` (`864x1118`).

- **Agent entry point = `nbw` CLI** (`bin/nbw`, on PATH; one-line JSON output). Usage/plan schema/LaTeX gotchas live in skill `notability-handwrite` (`~/.agents/skills/notability-handwrite/SKILL.md`, symlinked into `~/.claude/skills`). Don't read engine source to write homework; after engine changes run `nbw verify`.
