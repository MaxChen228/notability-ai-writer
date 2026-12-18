# notability-ai-writer — Project Instructions

- **Positioning**: Notability note-management agent (~80%: agent drives the `notability` CLI + course RAG over the account's notes) plus a smaller edit layer (~20%: pull a note, handwrite / draw circuits in the user's own hand, write back). Entry: `nbm` (manager agent) / `nbw` (handwriting + studio). Layout: `manager/` (library over the CLI, tools, agent), `agent/` (loop, tools, memory), `cloud.py` (CLI client), `course.py` (RAG), `studio/` (edit workbench + diagram/circuit), `handwriting/` (engine: Route 1/2, layout, `.ntb` codec).

- Location: `~/project/MaxChen228/notability-ai-writer`; GitHub `MaxChen228/notability-ai-writer` (private). Personal handwriting data (`data/`, `models/`, `outputs/`) stays local & gitignored.
- **Never commit** `data/`, `outputs/`, `models/`, `.ntb`, `.pdf`, `.jsonl`, `.npz`.
- Always preserve **BOTH** backends:
  - **Route 1**: Lossless native cubic Bézier personal glyph/word bank (zero resampling, direct control-point affine transform, size-matched sampling).
  - **Route 2**: 6D online vector trajectory generative AI (`[dx, dy, pressure, p_down, p_up, p_eos]`, DiffInk 5D compatible, Savitzky-Golay + Schneider cubic Bézier post-processing).
- `.ntb` Writer invariants (verified on Mac Desktop v26.50.1 & iPad 16.15.1):
  - `ZIP_STORED` (method 0)
  - Required entries: `version` (`b"1"`), `noteBundle` (Root `f7=24`, no `f2`), `assets/<sha512>.pdf`, `manifest.json`, `thumbnail.png` (`864x1118`).

- **Agent entry point = `nbw` CLI** (`bin/nbw`, on PATH; one-line JSON output). Usage/plan schema/LaTeX gotchas live in skill `notability-handwrite` (`~/.agents/skills/notability-handwrite/SKILL.md`, symlinked into `~/.claude/skills`). Don't read engine source to write homework; after engine changes run `nbw verify`.
