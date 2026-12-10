"""Stage 1 (PyMuPDF blank-zone detector): finds writable vertical zones on a template PDF."""

import re
from typing import Any

import fitz


def detect_pdf_writable_regions(pdf_path: str) -> list[dict[str, Any]]:
    doc = fitz.open(pdf_path)
    out = []
    for pno, page in enumerate(doc):
        W, H = page.rect.width, page.rect.height
        blocks = page.get_text("dict")["blocks"]
        drawings = page.get_drawings()

        inline = []
        occupied = []
        for b in blocks:
            if b["type"] != 0:
                continue
            txt = " ".join("".join(s["text"] for s in l["spans"]) for l in b["lines"]).strip()
            if not txt:
                continue
            x0, y0, x1, y1 = b["bbox"]
            if y0 > H - 65 and re.fullmatch(r"\d+", txt):
                continue
            occupied.append((y0, y1, txt))
            for l in b["lines"]:
                for s in l["spans"]:
                    stxt = s["text"].strip()
                    if stxt in ("Name:", "ID:", "Department:"):
                        sx0, sy0, sx1, sy1 = s["bbox"]
                        inline.append(
                            {
                                "label": stxt.rstrip(":"),
                                "label_x0": sx0,
                                "x0": sx1 + 5,
                                "y_base": sy1 - 1,
                                "y0": sy0 - 7,
                                "y1": sy1 + 2,
                            }
                        )

        inline.sort(key=lambda d: d["x0"])
        for i, ib in enumerate(inline):
            ib["x1"] = (inline[i + 1]["label_x0"] - 10) if i + 1 < len(inline) else (W - 55)

        for d in drawings:
            r = d["rect"]
            if r.height > 15 and r.width > 100:
                occupied.append((r.y0, r.y1, "[frame]"))

        occupied.sort(key=lambda x: x[0])
        merged = []
        for y0, y1, txt in occupied:
            if merged and y0 <= merged[-1][1] + 6:
                merged[-1][1] = max(merged[-1][1], y1)
                merged[-1][2].append(txt)
            else:
                merged.append([y0, y1, [txt]])

        zones = []
        for i in range(len(merged)):
            gy0 = merged[i][1] + 8
            gy1 = (merged[i + 1][0] - 8) if i + 1 < len(merged) else (H - 52)
            if gy1 - gy0 >= 55:
                zones.append(
                    {
                        "page": pno,
                        "x0": 62.0,
                        "y0": gy0,
                        "x1": W - 50.0,
                        "y1": gy1,
                        "h": gy1 - gy0,
                        "after_text": " | ".join(merged[i][2])[:140],
                    }
                )
        out.append({"page": pno, "size": (W, H), "inline_blanks": {ib["label"]: ib for ib in inline}, "zones": zones})
    doc.close()
    return out
