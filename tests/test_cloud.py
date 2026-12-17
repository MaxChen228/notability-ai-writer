"""Editing a note in the account: only changes are sent, and saving twice does not duplicate ink."""

import pymupdf
import pytest

from notability_ai import cloud
from notability_ai.studio.document import Document


class Account(cloud.Cloud):
    def __init__(self):
        self.ink_ids, self.pages_added, self.n = {}, 0, 0

    def pages(self, ref):
        return {"note_id": "n1", "title": "My note", "count": 1}

    def render(self, note_id, out):
        d = pymupdf.open()
        d.new_page(width=612, height=792)
        d.save(out / "n.pdf")
        return out / "n.pdf"

    def add_pages(self, note_id, count, grid):
        self.pages_added += count

    def append(self, note_id, ops):
        ids = []
        for op in ops:
            self.n += 1
            ids.append(f"0:{self.n}")
            self.ink_ids[ids[-1]] = op
        return ids

    def erase(self, note_id, ids):
        for i in ids:
            del self.ink_ids[i]


def test_open_write_save_edit(tmp_path):
    acc, doc = Account(), Document(tmp_path / "s")
    cloud.open_note(doc, acc, "My note")
    assert doc.title == "My note" and doc.pages[0].kind == "pdf" and not doc.undo()
    blk, _ = doc.write(["x = 1"], 0, [60, 100, 400, 200])
    out = cloud.save_note(doc, acc)
    assert out["strokes_written"] == len(blk.strokes) == len(acc.ink_ids) > 0
    op = next(iter(acc.ink_ids.values()))
    assert op["page"] == 1 and op["value"]["encodedCenterPath"][0] in (0, 1)
    assert cloud.save_note(Document(tmp_path / "s"), acc)["strokes_written"] == 0  # reload, save again: nothing new

    moved = doc.move(blk.id, 0, 40)
    again = cloud.save_note(doc, acc)
    assert again["strokes_removed"] == again["strokes_written"] == len(moved.strokes) == len(acc.ink_ids)

    doc.add_page()
    doc.write(["y = 2"], 1)
    assert cloud.save_note(doc, acc)["pages_added"] == acc.pages_added == 1
    doc.erase(moved.id)
    assert cloud.save_note(doc, acc)["strokes_removed"] == len(moved.strokes)
    doc.delete_page(0)
    with pytest.raises(cloud.CloudError):
        cloud.save_note(doc, acc)
