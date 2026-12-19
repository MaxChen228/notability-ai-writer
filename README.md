# notability-ai-writer

Notability 筆記管理系統：agent 透過 `notability` CLI 管理雲端筆記庫（搜尋、整理、學習工具、分享），結合課程教材（RAG）理解筆記；
少部分把筆記取出後編輯（用自己的筆跡手寫解答、手繪電路圖、寫回原筆記）。期末專題（Computer Programming）。

## 版圖（約 80% / 20%）

| 層 | 位置 | 角色 |
|---|---|---|
| 筆記管理（主體） | `manager/` + `agent/` + `cloud.py` + `course.py` | `manager/`：library（`notability` CLI 包裝）、31 個工具、agent；`agent/`：迴圈、工具註冊、記憶；`course.py`：課程 RAG |
| 取出後編輯 | `studio/` | 工作台：Document、手繪電路 `diagram_engine`/`circuit_sim`、寫回雲端筆記 |
| 手寫引擎 | `handwriting/` | 個人字卡（Route 1 無損貝茲）、生成式軌跡（Route 2）、版面、`.ntb` 編解碼 |

`nbm "<任務>" [--provider nvidia] [--yes]` 啟動管理 agent：唯讀工具直接跑，可逆變更（移動、改名、建資料夾）直接做，
垃圾桶、停止分享、耗額度的 AI 生成、一次搬超過 5 本、交棒編輯層（`edit_in_studio` → 開 studio 載入該筆記）都要先確認。
手寫內容不是文字，agent 用 `view_note_page` 看圖；有文字/來源 PDF 的筆記用 `match_course` 對照課程單元。

`paths.py` 為路徑單一來源；`cli.py` 即 `nbw`（手寫引擎入口，skill `notability-handwrite` 依賴其介面）。

## 手寫引擎架構（`handwriting/`）
1. **PDF Blank-Zone Detection** (`pdf_layout.py`): `PyMuPDF` detects inline header blanks (`Name`, `ID`, `Department`) and per-exercise writable whitespace rectangles in Notability's native `pt` coordinate system.
2. **Solution IR**: Structured student-style math/text solution lines with alignment anchors, boxes, and `#` marks.
3. **2D Math & Text Layout** (`pdf_layout.py`): `StixFonts` 2D box-tree + humanization jitter + collision-free horizontal sweep + right-margin auto-fit guard.
4. **Dual Pluggable Stroke Backends**:
   - **Route 1 (`route1_bank.py` / lossless personal bank)**: Directly applies lossless affine transforms to the user's real Notability cubic Bézier control points & Apple Pencil pressure curves (zero resampling, zero GPU).
   - **Route 2 (`handwriting/route2/` / online generative AI)**: Standard 6D (`[dx, dy, pressure, p_down, p_up, p_eos]`) and 5D DiffInk/IAM-OnDB trajectory dataset + Savitzky-Golay smoothing + Schneider error-bounded cubic Bézier fitter back to Notability `Type 15`.
5. **Native `.ntb` Packager** (`ntb_codec.py`): Verified importable & editable in **both Mac Desktop & iPad Notability** (`ZIP_STORED`, `version`, `noteBundle`, `assets/<sha512>.pdf`, `manifest.json`, `thumbnail.png`).

## Common Commands
```bash
# Setup: uv sync  (course RAG corpus under data/course/ is local-only, not in repo)
# 0. Handwrite into Notability (agent CLI; see skill notability-handwrite)
nbw inspect <pdf|note>; nbw build plan.json; nbw publish plan.json

# 1. Incrementally sync new .ntb notes from Google Drive Auto-Backup
bash scripts/sync_notes.sh

# 2. Rebuild Master Corpus + Route 1 Glyph Bank + Route 2 6D Trajectories
uv run --no-sync python scripts/run_ingest.py

# 3. Tests (pytest; golden render hashes in tests/golden/)
uv run --no-sync pytest
# Intentional behaviour change only: regenerate golden hashes
NBW_UPDATE_GOLDEN=1 uv run --no-sync pytest tests/test_golden.py

# 4. Full verification: lint + tests + Boss-100 + Paper-3
nbw verify
uv run --no-sync ruff check src tests benchmarks scripts && uv run --no-sync ruff format --check src tests benchmarks scripts
# Install git pre-commit hook (ruff check + format check)
bash scripts/install_hooks.sh

# 5. Manager agent eval (fake account, offline)
nbw manage-eval

# 6. Direct Notability Cloud CLI (installed via Zpankz/notability-cli -> executable `notability`)
notability --help
# First-time login (with Chrome signed into notability.com/app):
# notability account login

```
