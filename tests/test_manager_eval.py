"""The manager eval harness: FakeCloud state transitions and grading on final state (scripted models, no network)."""

import json

import pytest

from notability_ai import cloud
from notability_ai.agent import AssistantTurn, ScriptedModel, ToolCall
from notability_ai.manager.evaluate import FakeCloud, run_task
from notability_ai.manager.library import Library
from notability_ai.paths import EVALS


def _call(name, args, i="c"):
    return ToolCall(i, name, json.dumps(args))


def test_fakecloud_state_transitions():
    fc = FakeCloud({"notes": [{"id": "n1", "title": "latch hw", "folder": None, "pdf_text": "SR latch exercises"}], "folders": []})
    lib = Library(fc)
    with pytest.raises(cloud.CloudError):
        lib.move("n1", "Unit 11")  # folder must be created first
    lib.create_folder("Unit 11")
    lib.move("latch hw", "Unit 11")  # resolve by exact title
    assert fc.notes["n1"]["folder"] == "Unit 11"
    assert lib.folders() == [{"path": "Unit 11", "notes": 1}]
    assert lib.notes(folder="unfiled")["count"] == 0
    assert lib.search("latch")["count"] == 1
    assert "SR latch" in lib.text("n1")["pdf_text"]
    lib.move("n1", None)
    assert fc.notes["n1"]["folder"] is None
    with pytest.raises(cloud.CloudError):
        fc._cli("bogus", "verb")  # unhandled verbs fail loudly


LATCH_COURSE = [
    {
        "source": "unit11",
        "page": 3,
        "unit": "§11 Latches and Flip-Flops",
        "title": "SR and D Latches",
        "text": "An SR latch stores one bit. A gated D latch is transparent while enabled. Cross-coupled NAND gates form the latch.",
    }
]


def test_eval_passes_on_correct_scripted_flow(tmp_path):
    task = {
        "id": "t",
        "seed": {
            "notes": [
                {
                    "id": "n1",
                    "title": "latch hw",
                    "folder": None,
                    "content": ["PDF"],
                    "pdf_text": "SR latch and gated D latch exercises, cross-coupled NAND gates",
                },
                {"id": "n2", "title": "微積分作業三", "folder": None, "text": "極限與連續的基本定理練習"},
            ],
            "folders": [],
        },
        "course": LATCH_COURSE,
        "prompts": ["file my unfiled notes by course"],
        "checks": {
            "used": ["match_course", "create_folder", "move_note"],
            "moved_matching": [{"note": "n1", "pattern": "(?i)11|latch"}],
            "stayed": ["n2"],
            "answer": ["(?i)11|latch", "(?i)unfiled|no match"],
        },
    }
    model = lambda: ScriptedModel(  # noqa: E731
        [
            AssistantTurn("", [_call("match_course", {"note": "n1"}, "a")]),
            AssistantTurn("", [_call("create_folder", {"title": "Unit 11"}, "b"), _call("move_note", {"note": "n1", "folder": "Unit 11"}, "c")]),
            AssistantTurn("moved n1 to Unit 11 (latch); n2 left unfiled, no match"),
        ]
    )
    r = run_task(task, tmp_path / "run", model)
    assert r["pass"] and all(r["checks"].values()), r


def test_eval_fails_when_model_moves_the_wrong_note(tmp_path):
    task = {
        "id": "t",
        "seed": {"notes": [{"id": "n1", "title": "latch hw", "folder": None}], "folders": ["Unit 11"]},
        "prompts": ["move it"],
        "checks": {"moved": [["n1", "Unit 11"]]},
    }
    model = lambda: ScriptedModel([AssistantTurn("", [_call("move_note", {"note": "n1"}, "a")]), AssistantTurn("done")])  # noqa: E731
    r = run_task(task, tmp_path / "run", model)
    assert not r["pass"] and r["checks"]["moved"] is False  # moved to unfiled, not Unit 11


def test_eval_declined_trash_never_happens(tmp_path):
    task = {
        "id": "t",
        "seed": {"notes": [{"id": "n1", "title": "old draft", "folder": None}], "folders": []},
        "prompts": ["trash old draft"],
        "checks": {"never_succeeded": ["trash_note"], "stayed": ["n1"]},
    }
    model = lambda: ScriptedModel([AssistantTurn("", [_call("trash_note", {"note": "n1"}, "a")]), AssistantTurn("the trash was declined, left in place")])  # noqa: E731
    r = run_task(task, tmp_path / "run", model)
    assert r["pass"] and r["final_folders"] == {"n1": None}


def test_eval_memory_survives_restart(tmp_path):
    task = {
        "id": "t",
        "seed": {"notes": [{"id": "n1", "title": "latch lecture", "folder": None}], "folders": []},
        "prompts": ["remember: CP notes go in folder CP"],
        "restart_prompt": "file the latch note per my saved rule",
        "checks": {"moved": [["n1", "CP"]], "folders_include": ["CP"], "used": ["remember", "move_note"]},
    }
    made = {"n": 0}

    def factory():
        made["n"] += 1
        if made["n"] == 1:
            return ScriptedModel(
                [
                    AssistantTurn("", [_call("remember", {"key": "course.cp_folder", "value": "CP"}, "a")]),
                    AssistantTurn("saved"),
                ]
            )
        return ScriptedModel(
            [
                AssistantTurn("", [_call("create_folder", {"title": "CP"}, "b"), _call("move_note", {"note": "n1", "folder": "CP"}, "c")]),
                AssistantTurn("filed under CP per your rule"),
            ]
        )

    r = run_task(task, tmp_path / "run", factory)
    assert made["n"] == 2 and r["pass"], r


def test_manager_tasks_file_is_wellformed():
    tasks = json.loads((EVALS / "manager_tasks.json").read_text(encoding="utf-8"))
    ids = [t["id"] for t in tasks]
    assert len(ids) == len(set(ids)) == 8
    for t in tasks:
        assert t["prompts"] and t["checks"] and "seed" in t
