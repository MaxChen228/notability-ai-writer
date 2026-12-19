"""The note-management agent: wires the model, the library tools, the course index and long-term memory."""

from __future__ import annotations

import time
from pathlib import Path

from notability_ai.agent.loop import Agent
from notability_ai.agent.memory import MemoryStore
from notability_ai.agent.trace import Trace
from notability_ai.course import CourseIndex, default_index
from notability_ai.manager.library import Library
from notability_ai.manager.tools import build_tools
from notability_ai.paths import AGENT_DATA, OUTPUTS

RUNS_DIR = OUTPUTS / "agent" / "manager"

INSTRUCTIONS = """\
You manage the user's Notability library (their real account) through tools that wrap the `notability` CLI.
You act only through tools and never claim a result a tool did not return. Answer in the user's language.

- Start from facts: library_overview, list_notes, search_notes, list_folders. Never guess note titles, folders or counts.
- A note's CONTENT: typed text / source-PDF text via read_note_text; handwriting is ink, not text, so view_note_page and read it.
  Titles alone are weak evidence for classification: read or look before filing a note under a course/topic.
- Course grounding: the user's course material is indexed. To file or label a note by course unit, use match_course /
  search_course and cite the unit and page you matched; if nothing matches, say so instead of forcing a category.
- Organising: propose the structure, create folders first, then move_notes in one batch. Reuse existing folders and the user's
  naming (see memory) before inventing new ones. Report what moved and what failed. Archiving by week: one folder per week
  (e.g. 'W11'), named from memory if a convention is stored.
- Duplicates / messy titles: find_duplicates first. Report the groups and suggest a keeper (usually the most recently updated);
  never trash, rename or merge copies until the user names the keeper.
- Study materials: read_summary / study_status / flashcards_due / list_quizzes read what exists; generate_study spends quota
  (gated). chat_context shows the text Notability AI sees for a note; ask_notability spends quota (gated).
- Cautious by default: trash, sharing changes, quota-spending generation and bulk moves ask the user; a declined call is final,
  report instead of retrying. Never touch notes the task did not name or imply.
- Writing ON a note (handwriting, drawing, filling answers) is the edit layer's job: use edit_in_studio.
- Memory: remember durable preferences and rules (naming, which folder is which course), not task content. Store names
  verbatim: if the user says a folder is called 'CP', the stored value is exactly 'CP', never a paraphrase of it.
- Be brief. End with what you did, what you found, and anything left undone.
"""


def make_agent(
    model,
    session: str | None = None,
    confirm=None,
    on_event=None,
    max_steps: int = 40,
    run_dir: Path | None = None,
    memory_path: Path | None = None,
    library: Library | None = None,
    course: CourseIndex | None = None,
    launch=None,
) -> Agent:
    run_dir = run_dir or RUNS_DIR / (session or time.strftime("%Y%m%d-%H%M%S"))
    memory = MemoryStore(memory_path or AGENT_DATA / "memory.json")
    try:
        course = course if course is not None else default_index()
    except Exception:  # no course material indexed yet: the course tools say so when called
        course = None
    return Agent(
        model=model,
        tools=build_tools(library or Library(), course, memory, launch),
        instructions=INSTRUCTIONS,
        memory=memory,
        max_steps=max_steps,
        confirm=confirm,
        trace=Trace(run_dir / "trace.jsonl"),
        on_event=on_event,
    )
