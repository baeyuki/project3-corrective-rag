"""Week-8 tests: query rewriting, decision branches, citation check and metering of Corrective RAG (offline)."""

import json
import re

from rag_cskh import respond, verify
from rag_cskh.chunking import chunk_corpus
from rag_cskh.corpus import load_corpus
from rag_cskh.crag import CorrectiveRAG, CorrectiveRetriever
from rag_cskh.embeddings import HashingEmbedder
from rag_cskh.evidence import SectionStore
from rag_cskh.llm import FakeLLM, metered, summarize_calls
from rag_cskh.retrieval import BM25Retriever, DenseRetriever, HybridRetriever
from rag_cskh.rewrite import rewrite
from rag_cskh.tickets import SNAPSHOT

DOCS = load_corpus()
STORE = SectionStore(DOCS)
CHUNKS = chunk_corpus(DOCS, 120)
HYBRID = HybridRetriever([BM25Retriever(CHUNKS, active_on=SNAPSHOT), DenseRetriever(CHUNKS, HashingEmbedder(), SNAPSHOT)])
TICKET = "mat hoa don roi thi co bao hanh duoc khong shop"


def numbered(user: str) -> list[int]:
    return [int(n) for n in re.findall(r"^\[(\d+)\] ", user, flags=re.M)]


def make(tmp_path, grader_status="answered", conflict=False, missing=(), answer_decision="answer",
         claims_ok=(True,), rewrite_status=None, log=None):
    """Fake LLM for every step. ``claims_ok``: verdict of successive citation checks."""
    log = log if log is not None else []
    checks = iter(claims_ok)
    state = {"grades": 0}

    def fn(messages, schema):
        props = schema["properties"]
        user = messages[1]["content"]
        log.append(next(iter(props)))
        if "normalized" in props:
            return {"normalized": TICKET, "sub_questions": ["Mất hóa đơn có được bảo hành không?"], "facts": [], "products": []}
        if "scores" in props:
            return {"scores": [{"id": i, "score": 3 if i <= 2 else 1} for i in numbered(user)]}
        if "sub_questions" in props:
            state["grades"] += 1
            status = rewrite_status if (rewrite_status and state["grades"] > 1) else grader_status
            ids = numbered(user)
            return {"sections": [{"id": i, "relevance": "relevant" if i <= 2 else "irrelevant"} for i in ids],
                    "sub_questions": [{"index": 1, "status": status, "evidence": [1]}],
                    "missing_info": [{"item": m, "required_by": 1} for m in missing],
                    "conflicts": [{"a": 1, "b": 2, "attribute": "x", "value_a": "a", "value_b": "b", "in_scope_of_both": True}]
                    if conflict else [], "reason": "r"}
        if "pairs" in props:
            k = re.findall(r"Cặp (\d+):", user)
            return {"pairs": [{"pair": int(n), "same_attribute": conflict, "attribute": "x", "value_a": "a", "value_b": "b",
                               "applies_a": True, "applies_b": True, "outcome_a": "a", "outcome_b": "b",
                               "outcomes_differ": conflict} for n in k]}
        if "queries" in props:
            return {"queries": ["thủ tục bảo hành khi không còn hóa đơn", TICKET]}
        if "decision" in props:
            cites = re.findall(r"^\[([A-Z0-9-]+#[a-z0-9-]+)\]", user, flags=re.M)
            text = "Dạ, anh/chị vẫn được bảo hành ạ." if len(messages) == 2 else "Dạ, cửa hàng tra cứu bằng số điện thoại ạ."
            return {"decision": answer_decision, "reply": text, "citations": cites[:1],
                    "missing_info": []}
        if "claims" in props:
            ok = next(checks, True)
            return {"claims": [{"claim": "vẫn được bảo hành", "supported": ok, "section": 1 if ok else 0}]}
        if "reply" in props:
            return {"reply": "Dạ em chào anh/chị, em đã chuyển yêu cầu, phản hồi trong 1 ngày làm việc."}
        raise AssertionError(props)

    return FakeLLM(fn, tmp_path), log


def crag(llm, **kw):
    return CorrectiveRAG(CorrectiveRetriever(HYBRID, STORE, llm), **kw)


def test_answer_branch_with_passing_citation_check(tmp_path):
    llm, log = make(tmp_path)
    out = crag(llm).run(TICKET)
    assert out["decision"] == "answer" and out["reply"].startswith("Dạ") and len(out["trace"]["check"]) == 1
    assert out["citations"] and set(out["citations"]) <= set(out["evidence"]) and len(out["evidence"]) <= 5
    assert "queries" not in log                                     # no rewrite when evidence was found
    assert out["usage"]["calls"] == len(log) and out["usage"]["prompt_tokens"] > 0


def test_failed_citation_check_retries_once_then_escalates(tmp_path):
    llm, log = make(tmp_path, claims_ok=(False, False))
    out = crag(llm).run(TICKET)
    assert out["decision"] == "escalate" and out["trigger"] == "unsupported"
    assert log.count("decision") == 2 and log.count("claims") == 2 and log[-1] == "reply"
    assert respond.RESPONSE_TIME_SECTION in out["citations"]


def test_retry_that_passes_keeps_the_answer(tmp_path):
    llm, _ = make(tmp_path, claims_ok=(False, True))
    out = crag(llm).run(TICKET)
    assert out["decision"] == "answer" and [c["passed"] for c in out["trace"]["check"]] == [False, True]


def test_no_evidence_rewrites_once_and_regrades(tmp_path):
    llm, log = make(tmp_path, grader_status="not_in_documents", rewrite_status="answered")
    out = crag(llm).run(TICKET)
    assert log.count("queries") == 1 and log.count("sections") == 2
    assert out["trace"]["rewrite"]["queries"] == ["thủ tục bảo hành khi không còn hóa đơn"]   # old query dropped
    assert out["trace"]["rewrite"]["after"] == "sufficient" and out["decision"] == "answer"
    assert out["queries"][-1] == "thủ tục bảo hành khi không còn hóa đơn"


def test_no_evidence_after_rewrite_escalates_without_answering(tmp_path):
    llm, log = make(tmp_path, grader_status="not_in_documents")
    out = crag(llm).run(TICKET)
    assert out["decision"] == "escalate" and out["trigger"] == "no_evidence" and "decision" not in log
    assert out["citations"] == [respond.RESPONSE_TIME_SECTION] and out["evidence"] == []
    off, log2 = make(tmp_path / "x", grader_status="not_in_documents")
    assert crag(off, rewrite_queries=False).run(TICKET)["trace"]["rewrite"] is None and "queries" not in log2


def test_conflict_escalates_with_both_sides_and_internal_note(tmp_path):
    llm, _ = make(tmp_path, conflict=True)
    out = crag(llm).run(TICKET)
    sides = [c for x in out["grade"]["conflicts"] for c in (x["a"], x["b"])]
    assert out["decision"] == "escalate" and out["trigger"] == "conflict" and set(sides) <= set(out["citations"])
    assert "mâu thuẫn" in out["internal_note"] and "mâu thuẫn" not in out["reply"]


def test_clarify_asks_at_most_three_items(tmp_path):
    llm, _ = make(tmp_path, grader_status="needs_customer_info", missing=("mã đơn", "ngày giao", "model", "màu"))
    out = crag(llm).run(TICKET)
    assert out["decision"] == "clarify" and out["missing_info"] == ["mã đơn", "ngày giao", "model"]
    assert out["citations"] and out["evidence"] == out["citations"]


def test_generator_declining_keeps_the_cautious_decision(tmp_path):
    llm, log = make(tmp_path, answer_decision="escalate")
    out = crag(llm).run(TICKET)
    assert out["decision"] == "escalate" and out["trace"]["generator_declined"] and "claims" not in log


def test_escalate_prompt_uses_the_complaints_policy_and_hides_conflicts():
    msgs = respond.build_messages("ticket", "escalate", STORE)
    text = json.dumps(msgs, ensure_ascii=False)
    assert "1 ngày làm việc" in text and "3 ngày làm việc" in text        # CS-KHIEU-NAI-2025#thoi-han-phan-hoi
    assert "CS-KHIEU-NAI" not in text
    ask = respond.build_messages("t", "clarify", STORE, [{"item": "mã đơn", "required_by": "CS-KHIEU-NAI-2025#thong-tin-can-co"}])
    assert "mã đơn" in ask[1]["content"] and "Thông tin cần có" in ask[1]["content"]


def test_citation_check_maps_sections_and_rewrite_drops_old_queries(tmp_path):
    llm = FakeLLM(lambda m, s: {"claims": [{"claim": "a", "supported": True, "section": 2},
                                           {"claim": "b", "supported": True, "section": 0}]}, tmp_path)
    cited = ["CS-BAO-HANH-2025#tu-choi", "FAQ-BAO-HANH-2025#mat-hoa-don"]
    v = verify.check(llm, "reply", cited, STORE)
    assert v["claims"][0]["section"] == cited[1] and v["unsupported"] == ["b"] and not v["passed"]
    rw = FakeLLM(lambda m, s: {"queries": ["A", "a ", "B", "C"]}, tmp_path / "r")
    assert rewrite(rw, "t", "q", [], ["a"]) == ["B", "C"]                  # "A" and "a " repeat an old query


def test_metering_sums_cost_per_ticket(tmp_path):
    llm = FakeLLM(lambda m, s: {"x": 1}, tmp_path, model="gpt-4.1")
    with metered() as calls:
        llm.chat_json([{"role": "user", "content": "một hai ba"}], {"type": "object"})
    u = summarize_calls(calls)
    assert u["calls"] == 1 and u["prompt_tokens"] == 3 and u["cost_usd"] == round((3 * 2.0 + u["completion_tokens"] * 8.0) / 1e6, 5)
