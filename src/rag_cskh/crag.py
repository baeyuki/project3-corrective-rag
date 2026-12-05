"""Corrective RAG (Weeks 7-8).

Part I (Week 7, ``CorrectiveRetriever``): analyse the ticket -> multi-query hybrid retrieval -> LLM reranker ->
evidence grader on the top 10 (+ pairwise conflict check).
Part II (Week 8, ``CorrectiveRAG``):
- query rewriting: if the grader finds no evidence for the main question, rewrite the query once and repeat
  retrieval and grading with the old and new queries;
- decision branches: answer with the Week-6 shared answer prompt on the graded evidence (relevant first, at most
  5 sections, same model as the baselines); clarify or escalate with ``respond.py``;
- citation check on answers (``verify.py``): every factual claim must be stated by a cited section; one
  regeneration with the unsupported claims as feedback, then escalation if it still fails;
- if the answer generator itself declines (returns clarify or escalate), its more cautious decision is kept.
Every run is metered: calls, tokens, cost and the sum of the original LLM latencies per ticket.
"""

from __future__ import annotations

import time

from rag_cskh import respond as respond_mod
from rag_cskh import verify
from rag_cskh.analysis import Analysis, analyze
from rag_cskh.answer import ANSWER_K, generate
from rag_cskh.evidence import SectionStore
from rag_cskh.grader import K_GRADE, grade
from rag_cskh.llm import metered, summarize_calls
from rag_cskh.multiquery import multi_query_sections
from rag_cskh.rerank import RERANK_DEPTH, LLMReranker
from rag_cskh.rewrite import rewrite


class CorrectiveRetriever:
    def __init__(self, retriever, store: SectionStore, llm, reranker: LLMReranker | None = None, grader_llm=None,
                 depth: int = RERANK_DEPTH, k_grade: int = K_GRADE, multi_query: bool = True, pairwise: bool = True):
        self.retriever, self.store, self.llm = retriever, store, llm
        self.reranker = reranker or LLMReranker(llm, store)
        self.grader_llm = grader_llm or llm
        self.depth, self.k_grade, self.multi_query, self.pairwise = depth, k_grade, multi_query, pairwise

    def candidates(self, ticket: str, queries: list[str]) -> list[str]:
        if self.multi_query:
            return multi_query_sections(self.retriever, queries, self.depth)
        return self.retriever.search_sections(ticket, self.depth)

    def stage(self, ticket: str, analysis: Analysis, extra_queries: list[str] = ()) -> dict:
        queries = analysis.queries + [q for q in extra_queries if q not in analysis.queries]
        fused = self.candidates(ticket, queries)
        ranked, grades = self.reranker.rerank(ticket, fused)
        graded = ranked[:self.k_grade]
        top = [c for c in graded if grades.get(c) == 3]
        g = grade(self.grader_llm, analysis, graded, self.store, self.pairwise, top)
        return {"analysis": analysis.to_dict(), "queries": queries, "fused": fused, "ranked": ranked,
                "rerank_grades": grades, "graded": graded, "grade": g.to_dict(), "decision": g.decision}

    def run(self, ticket: str) -> dict:
        return self.stage(ticket, analyze(self.llm, ticket))


class CorrectiveRAG:
    name = "crag"

    def __init__(self, retriever: CorrectiveRetriever, rewrite_queries: bool = True, citation_check: bool = True,
                 name: str = "crag", k_answer: int = ANSWER_K):
        self.r = retriever
        self.rewrite_queries, self.citation_check, self.name, self.k_answer = rewrite_queries, citation_check, name, k_answer

    def run(self, ticket: str) -> dict:
        start = time.perf_counter()
        with metered() as calls:
            out = self._run(ticket)
        out["usage"] = summarize_calls(calls)
        out["wall_s"] = round(time.perf_counter() - start, 2)
        return out

    def _run(self, ticket: str) -> dict:
        r, store = self.r, self.r.store
        analysis = analyze(r.llm, ticket)
        st = r.stage(ticket, analysis)
        trace = {"rewrite": None, "check": [], "generator_declined": False}
        if self.rewrite_queries and st["grade"]["trigger"] == "no_evidence":
            titles = [f"{store.sections[c][0].title} > {store.sections[c][1].heading}" for c in st["graded"][:5]]
            new = rewrite(r.llm, ticket, analysis.sub_questions[0], titles, st["queries"])
            if new:
                st2 = r.stage(ticket, analysis, new)
                trace["rewrite"] = {"queries": new, "before": st["grade"]["trigger"], "after": st2["grade"]["trigger"]}
                st = st2
        g = st["grade"]
        decision, trigger = g["decision"], g["trigger"]
        reply, citations, missing, evidence = "", [], [], []

        if decision == "answer":
            evidence = g["evidence"][:self.k_answer]
            ans = generate(r.llm, ticket, evidence, store)
            if ans["decision"] != "answer":
                trace["generator_declined"] = True
                decision, trigger = ans["decision"], "generator_" + ans["decision"]
            elif self.citation_check:
                v = verify.check(r.grader_llm, ans["reply"], ans["citations"] or evidence, store)
                trace["check"].append(v)
                if not v["passed"]:
                    prev = {"role": "assistant", "content": ans["reply"]}
                    ans = generate(r.llm, ticket, evidence, store, [prev, verify.feedback_message(v["unsupported"])])
                    if ans["decision"] == "answer":
                        v = verify.check(r.grader_llm, ans["reply"], ans["citations"] or evidence, store)
                        trace["check"].append(v)
                        if not v["passed"]:
                            decision, trigger = "escalate", "unsupported"
                    else:                         # the retry after a failed check declined to answer
                        decision, trigger = ans["decision"], "check_" + ans["decision"]
            reply, citations, missing = ans["reply"], ans["citations"], ans["missing_info"]
            invalid = ans["invalid_citations"]
        else:
            invalid = []

        if decision == "clarify" and trigger == "missing_info":
            ask = g["missing_info"][:respond_mod.MAX_ASK]
            reply = respond_mod.respond(r.llm, ticket, "clarify", store, ask)
            missing = [m["item"] for m in ask]
            citations = list(dict.fromkeys(m["required_by"] for m in ask if m.get("required_by")))
            evidence = citations
        elif decision == "escalate" and trigger in ("conflict", "no_evidence", "unsupported", "check_escalate"):
            reply = respond_mod.respond(r.llm, ticket, "escalate", store)
            sides = [c for x in g["conflicts"] for c in (x["a"], x["b"])] if trigger == "conflict" else []
            citations = list(dict.fromkeys(sides + [respond_mod.RESPONSE_TIME_SECTION]))
            evidence = list(dict.fromkeys(sides))
            missing = []

        g = {**g, "trigger": trigger}
        return {"system": self.name, "decision": decision, "trigger": trigger, "reply": reply, "citations": citations,
                "missing_info": missing, "invalid_citations": invalid, "evidence": evidence,
                "internal_note": respond_mod.internal_note(g), "graded": st["graded"], "queries": st["queries"],
                "analysis": st["analysis"], "grade": st["grade"], "trace": trace}
