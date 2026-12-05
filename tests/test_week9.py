"""Week-9 tests: LLM judge inputs and guard, error-stage attribution of the evaluation runner (offline)."""

import importlib.util
import json
from pathlib import Path

import pytest

from rag_cskh import judge
from rag_cskh.corpus import load_corpus
from rag_cskh.evidence import SectionStore
from rag_cskh.tickets import load_tickets

STORE = SectionStore(load_corpus())
TICKETS = {t["id"]: t for t in load_tickets()}
spec = importlib.util.spec_from_file_location("evaluate", Path(__file__).resolve().parents[1] / "scripts" / "evaluate.py")
evaluate = importlib.util.module_from_spec(spec)
spec.loader.exec_module(evaluate)


def test_judge_must_differ_from_the_system_models():
    with pytest.raises(ValueError):
        judge.check_judge_model("gpt-4.1-mini", ["gpt-4o-mini", "gpt-4.1-mini"])
    judge.check_judge_model("gpt-4.1", ["gpt-4o-mini", "gpt-4.1-mini"])


def test_judge_sees_labels_gold_and_cited_sections_but_not_the_system():
    t = TICKETS["N001"]
    msgs = judge.build_messages(t, "Dạ em chào anh/chị ...", ["FAQ-BAO-HANH-2025#chi-phi", "NOT#real"], STORE)
    text = json.dumps(msgs, ensure_ascii=False)
    assert t["reference"] in text and all(f in text for f in t["key_facts"])
    assert "[1] " in text and "[2] " in text and "[3] " not in text           # gold + valid cited section only
    for leak in ("crag", "hybrid-rag", "vector-rag", "CS-BAO-HANH-2025#tu-choi"):
        assert leak not in text                                               # no system name, no citation codes
    e = TICKETS["E008"]
    assert "không có mục tài liệu" in json.dumps(judge.build_messages(e, "x", [], STORE), ensure_ascii=False)


def test_error_stage_attribution():
    k = TICKETS["K013"]
    base = {"decision": "answer", "trigger": "sufficient", "graded": [], "grade": {"trigger": "sufficient"}}
    assert evaluate.error_stage(k, base, None).startswith("retrieval")
    both = {**base, "graded": list(k["gold_sections"])}
    assert evaluate.error_stage(k, both, None) == "grader: sufficient instead of escalate"
    ok = {**both, "decision": "escalate", "trigger": "conflict"}
    assert evaluate.error_stage(k, ok, {"correctness": 2}) is None
    assert evaluate.error_stage(k, ok, {"correctness": 1}) == "reply: hand-over wording"
    n = TICKETS["N001"]
    declined = {"decision": "escalate", "trigger": "generator_escalate", "graded": list(n["gold_sections"]), "grade": {}}
    assert evaluate.error_stage(n, declined, None) == "generation: answer model declined"
