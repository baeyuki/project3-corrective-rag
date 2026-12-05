"""Evaluation runner (Weeks 9-10): Vector RAG, Hybrid RAG and Corrective RAG end to end, automatic metrics,
LLM-as-judge, paired comparisons, Corrective-RAG error analysis, cost and latency.

    python scripts/evaluate.py --split dev --limit 3                 # trial on 3 tickets
    python scripts/evaluate.py --split dev --ablations --calibrate   # Week 9/10 development run (dev)
    python scripts/evaluate.py --split test --crag-config <name>     # Week 10 final run on the test split
    python scripts/evaluate.py --split dev --report-only             # rebuild from the cache, no API calls

Models (.env): LLM_MODEL for analysis, reranking, answers and branch replies (all systems); GRADER_MODEL for the
evidence grader and the citation check (Corrective RAG); JUDGE_MODEL for the judge, which must differ from both.
--ablations adds crag-no-rewrite and crag-no-check (dev). --calibrate scores reference replies and mismatched
references of normal tickets. Outputs: reports/eval/<split>/report.md, per_ticket.jsonl, summary.json.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rag_cskh.answer import DECISIONS  # noqa: E402
from rag_cskh.answer_metrics import confusion, macro_f1, mean_of, ticket_answer_metrics  # noqa: E402
from rag_cskh.chunking import chunk_corpus  # noqa: E402
from rag_cskh.corpus import load_corpus  # noqa: E402
from rag_cskh.crag import CorrectiveRAG, CorrectiveRetriever  # noqa: E402
from rag_cskh.embeddings import load_env, openai_embedder  # noqa: E402
from rag_cskh.evidence import SectionStore  # noqa: E402
from rag_cskh.judge import check_judge_model, judge  # noqa: E402
from rag_cskh.llm import metered, openai_llm, summarize_calls  # noqa: E402
from rag_cskh.metrics import bootstrap_ci, paired_diff_ci  # noqa: E402
from rag_cskh.pipelines import RAGPipeline  # noqa: E402
from rag_cskh.rerank import LLMReranker  # noqa: E402
from rag_cskh.retrieval import BM25Retriever, DenseRetriever, HybridRetriever  # noqa: E402
from rag_cskh.tickets import SNAPSHOT, load_tickets  # noqa: E402

TYPES = ("normal", "missing_info", "no_evidence", "conflict")
SHORT = {"normal": "N", "missing_info": "M", "no_evidence": "E", "conflict": "K"}
CRAG_CONFIGS = {"crag": {}, "crag-no-rewrite": {"rewrite_queries": False}, "crag-no-check": {"citation_check": False}}


def fmt(x, d: int = 2) -> str:
    return "-" if x is None else f"{x:.{d}f}"


def build_systems(docs, embedder, llm, grader_llm, names: list[str]) -> dict:
    store = SectionStore(docs)
    chunks = chunk_corpus(docs, 120)
    bm25 = BM25Retriever(chunks, active_on=SNAPSHOT)
    vector = DenseRetriever(chunks, embedder, SNAPSHOT)
    hybrid = HybridRetriever([bm25, vector])
    reranker = LLMReranker(llm, store)
    out = {}
    for n in names:
        if n == "vector-rag":
            out[n] = RAGPipeline(n, vector, store, llm)
        elif n == "hybrid-rag":
            out[n] = RAGPipeline(n, hybrid, store, llm, reranker)
        elif n in CRAG_CONFIGS:
            out[n] = CorrectiveRAG(CorrectiveRetriever(hybrid, store, llm, reranker, grader_llm), name=n, **CRAG_CONFIGS[n])
        else:
            raise ValueError(f"unknown system {n}")
    return out


def run_one(system, ticket: dict) -> dict:
    if isinstance(system, CorrectiveRAG):
        return system.run(ticket["ticket"])
    with metered() as calls:
        out = system.run(ticket["ticket"])
    a = out["answer"]
    return {"system": system.name, "decision": a["decision"], "trigger": "baseline", "reply": a["reply"],
            "citations": a["citations"], "missing_info": a["missing_info"], "invalid_citations": a["invalid_citations"],
            "evidence": out["evidence"], "graded": out["ranked"][:10], "usage": summarize_calls(calls)}


def error_stage(t: dict, o: dict, j: dict | None) -> str | None:
    """Where a Corrective-RAG ticket went wrong (None if decision right and judge correctness 2)."""
    gold = t["gold_sections"]
    retrieved = not gold or bool(set(gold) & set(o.get("graded", [])))
    if t["type"] == "conflict" and gold:
        retrieved = gold[0] in o.get("graded", []) and bool(set(gold[1:]) & set(o.get("graded", [])))
    if o["decision"] != t["expected_decision"]:
        if not retrieved:
            return "retrieval: gold evidence not in the graded top 10"
        if o["trigger"].startswith("generator_"):
            return "generation: answer model declined"
        if o["trigger"] == "unsupported" or o["trigger"].startswith("check_"):
            return "citation check: answer withdrawn after a failed check"
        return f"grader: {o['grade']['trigger'] if o.get('grade') else o['trigger']} instead of {t['expected_decision']}"
    if j and j["correctness"] < 2:
        return {"answer": "generation: right decision, incomplete or wrong answer", "clarify": "reply: wrong or missing questions",
                "escalate": "reply: hand-over wording"}[o["decision"]]
    return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=("dev", "test", "all"), default="dev")
    ap.add_argument("--systems", default="vector-rag,hybrid-rag,crag")
    ap.add_argument("--ablations", action="store_true", help="add crag-no-rewrite and crag-no-check")
    ap.add_argument("--crag-config", default=None, help="run only this Corrective-RAG configuration besides the baselines")
    ap.add_argument("--calibrate", action="store_true", help="judge reference and mismatched replies of normal tickets")
    ap.add_argument("--no-judge", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--report-only", action="store_true")
    args = ap.parse_args()

    load_env()
    names = [s.strip() for s in args.systems.split(",") if s.strip()]
    if args.crag_config:
        names = [n for n in names if n not in CRAG_CONFIGS] + [args.crag_config]
    if args.ablations:
        names += [n for n in ("crag-no-rewrite", "crag-no-check") if n not in names]
    tickets = [t for t in load_tickets() if args.split == "all" or t["split"] == args.split]
    if args.limit:
        tickets = tickets[:args.limit]
    docs = load_corpus()
    store = SectionStore(docs)
    embedder = openai_embedder()
    llm = openai_llm()
    grader_model = os.getenv("GRADER_MODEL") or llm.model
    grader_llm = llm if grader_model == llm.model else openai_llm(grader_model)
    judge_model = os.getenv("JUDGE_MODEL", "gpt-4.1")
    judge_llm = None
    if not args.no_judge:
        check_judge_model(judge_model, [llm.model, grader_model])
        judge_llm = openai_llm(judge_model)
    if args.report_only:
        def no_api(*_):
            raise RuntimeError("uncached call in --report-only mode")
        for m in (llm, grader_llm, judge_llm):
            if m:
                m.raw_call = no_api
        embedder.raw_embed = no_api

    systems = build_systems(docs, embedder, llm, grader_llm, names)
    by_id = {t["id"]: t for t in tickets}
    outs: dict[str, dict[str, dict]] = {}
    for name, sysm in systems.items():
        with ThreadPoolExecutor(args.workers) as pool:
            outs[name] = dict(zip(by_id, pool.map(lambda t: run_one(sysm, t), tickets)))
        print(f"{name}: {len(outs[name])} tickets")

    judged: dict[str, dict[str, dict]] = defaultdict(dict)
    if judge_llm:
        jobs = [(n, t) for n in outs for t in tickets]
        with ThreadPoolExecutor(args.workers) as pool:
            res = pool.map(lambda nt: judge(judge_llm, nt[1], outs[nt[0]][nt[1]["id"]]["reply"],
                                            outs[nt[0]][nt[1]["id"]]["citations"], store), jobs)
            for (n, t), j in zip(jobs, res):
                judged[n][t["id"]] = j
        print("judged")

    auto = {n: {t["id"]: ticket_answer_metrics(t, outs[n][t["id"]]["evidence"], outs[n][t["id"]]) for t in tickets} for n in outs}
    by_type = {k: [t for t in tickets if t["type"] == k] for k in TYPES}
    counts = " ".join(f"{SHORT[k]}={len(v)}" for k, v in by_type.items())
    L = [f"# Evaluation: Vector RAG, Hybrid RAG, Corrective RAG ({args.split} split, {len(tickets)} tickets: {counts})\n",
         f"Models: answers/analysis/reranking {llm.model}; Corrective-RAG grader and citation check {grader_model}; judge "
         f"{judge_model if judge_llm else '(not run)'}.\n", "## Decisions\n",
         "| System | Decision acc [95% CI] | Macro-F1 | N | M | E | K |", "|---|---|---:|---:|---:|---:|---:|"]
    summary = {}
    for n in outs:
        ok = [auto[n][t["id"]]["decision_ok"] for t in tickets]
        lo, hi = bootstrap_ci(ok) if len(ok) > 1 else (ok[0], ok[0])
        f1 = macro_f1([t["expected_decision"] for t in tickets], [outs[n][t["id"]]["decision"] for t in tickets])
        acc = {k: mean_of([auto[n][t["id"]] for t in v], "decision_ok") for k, v in by_type.items()}
        summary[n] = {"decision_acc": mean(ok), "macro_f1": f1, **{f"acc_{SHORT[k]}": acc[k] for k in TYPES}}
        L.append(f"| {n} | {fmt(mean(ok))} [{fmt(lo)}, {fmt(hi)}] | {fmt(f1)} | " + " | ".join(fmt(acc[k]) for k in TYPES) + " |")

    if judge_llm:
        L += ["\n## Reply quality (LLM judge)\n",
              "Correctness and faithfulness 0-2 (mean; share scored 2); hallucination = faithfulness 0.\n",
              "| System | Correctness | Fully correct | N fully correct | M | E | K | Faithfulness | Faithful (2) | Hallucination | Format ok |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for n in outs:
            js = [judged[n][t["id"]] for t in tickets]
            full = {k: mean(float(judged[n][t["id"]]["correctness"] == 2) for t in v) if v else None for k, v in by_type.items()}
            summary[n].update({"correctness": mean(j["correctness"] for j in js), "fully_correct": mean(float(j["correctness"] == 2) for j in js),
                               "faithfulness": mean(j["faithfulness"] for j in js), "hallucination": mean(float(j["faithfulness"] == 0) for j in js),
                               "format_ok": mean(float(j["format_ok"]) for j in js)})
            s = summary[n]
            L.append(f"| {n} | {fmt(s['correctness'])} | {fmt(s['fully_correct'])} | " + " | ".join(fmt(full[k]) for k in TYPES)
                     + f" | {fmt(s['faithfulness'])} | {fmt(mean(float(j['faithfulness'] == 2) for j in js))} | "
                     f"{fmt(s['hallucination'])} | {fmt(s['format_ok'])} |")

    crags = [n for n in outs if n in CRAG_CONFIGS]
    bases = [n for n in outs if n not in CRAG_CONFIGS]
    if crags and bases:
        L += ["\n## Paired differences (Corrective RAG - baseline, same tickets, 95% bootstrap CI)\n",
              "| Comparison | Decision acc | Judge correctness (0-2) | Fully correct | Faithfulness (0-2) |", "|---|---|---|---|---|"]
        for c in crags:
            for b in bases:
                cells = []
                for key, f in (("dec", lambda n, t: auto[n][t["id"]]["decision_ok"]),
                               ("cor", lambda n, t: judged[n][t["id"]]["correctness"] if judge_llm else None),
                               ("full", lambda n, t: float(judged[n][t["id"]]["correctness"] == 2) if judge_llm else None),
                               ("fai", lambda n, t: judged[n][t["id"]]["faithfulness"] if judge_llm else None)):
                    a, bb = [f(b, t) for t in tickets], [f(c, t) for t in tickets]
                    if None in a:
                        cells.append("-")
                        continue
                    d, lo, hi = paired_diff_ci(a, bb)
                    cells.append(f"{d:+.2f} [{lo:+.2f}, {hi:+.2f}]")
                L.append(f"| {c} vs {b} | " + " | ".join(cells) + " |")

    L += ["\n## Evidence, citations, format, cost\n",
          "Context = gold evidence among the sections the reply was based on (N: all gold; K: both sides). Cost and LLM "
          "latency: sum over the calls of one ticket (original calls, cached or not); wall time includes retrieval.\n",
          "| System | N context | K context | N gold cited | K both cited | Invalid citations | Doc code shown | Words | Over 120 | USD / ticket | LLM s / ticket | Calls / ticket |",
          "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for n in outs:
        a = auto[n]
        bt = {k: [a[t["id"]] for t in v] for k, v in by_type.items()}
        us = [outs[n][t["id"]]["usage"] for t in tickets]
        summary[n].update({"usd_per_ticket": mean(u["cost_usd"] for u in us), "llm_s_per_ticket": mean(u["latency_s"] for u in us)})
        L.append(f"| {n} | {fmt(mean_of(bt['normal'], 'context_ok'))} | {fmt(mean_of(bt['conflict'], 'context_ok'))} | "
                 f"{fmt(mean_of(bt['normal'], 'cited_ok'))} | {fmt(mean_of(bt['conflict'], 'cited_ok'))} | "
                 f"{sum(x['invalid_cit'] for x in a.values())} | {fmt(mean_of(list(a.values()), 'code_leak'))} | "
                 f"{mean(x['words'] for x in a.values()):.0f} | {fmt(mean_of(list(a.values()), 'over_120'))} | "
                 f"{mean(u['cost_usd'] for u in us):.4f} | {mean(u['latency_s'] for u in us):.1f} | {mean(u['calls'] for u in us):.1f} |")

    L.append("\n## Decision confusion (rows = expected, columns = predicted)\n")
    for n in outs:
        cm = confusion([t["expected_decision"] for t in tickets], [outs[n][t["id"]]["decision"] for t in tickets])
        L.append(f"**{n}**\n\n| | " + " | ".join(DECISIONS) + " |\n|---|" + "---:|" * len(DECISIONS))
        L += [f"| {g} | " + " | ".join(str(cm[(g, p)]) for p in DECISIONS) + " |" for g in DECISIONS]
        L.append("")

    for c in crags:
        o = outs[c]
        rw = [x["trace"]["rewrite"] for x in o.values() if x["trace"]["rewrite"]]
        chk = [x["trace"]["check"] for x in o.values() if x["trace"]["check"]]
        L += [f"## Corrective-RAG steps and errors ({c})\n",
              f"- Triggers: " + ", ".join(f"{k} {v}" for k, v in Counter(x["trigger"] for x in o.values()).most_common()),
              f"- Query rewriting: {len(rw)} tickets, evidence found after rewriting in "
              f"{sum(r['after'] != 'no_evidence' for r in rw)}",
              f"- Citation check: {len(chk)} answers checked, failed first check {sum(not k[0]['passed'] for k in chk)}, "
              f"passed after one regeneration {sum(len(k) > 1 and k[-1]['passed'] for k in chk)}, escalated as unsupported "
              f"{sum(x['trigger'] == 'unsupported' for x in o.values())}; answer model declined {sum(x['trace']['generator_declined'] for x in o.values())}"]
        stages = {t["id"]: error_stage(t, o[t["id"]], judged[c].get(t["id"]) if judge_llm else None) for t in tickets}
        cnt = Counter(s for s in stages.values() if s)
        L.append(f"- Tickets with an error: {sum(bool(s) for s in stages.values())}/{len(tickets)}")
        L += [f"  - {k}: {v}" for k, v in cnt.most_common()]
        L.append("\n| Id | Type | Expected | Decision | Trigger | Stage | Judge | Ticket |\n|---|---|---|---|---|---|---|---|")
        for t in tickets:
            if stages[t["id"]]:
                j = judged[c].get(t["id"]) if judge_llm else None
                L.append(f"| {t['id']} | {t['type']} | {t['expected_decision']} | {o[t['id']]['decision']} | {o[t['id']]['trigger']} | "
                         f"{stages[t['id']]} | {j['correctness'] if j else '-'}: {(j['reason'][:90] if j else '').replace('|', '/')} | "
                         f"{t['ticket'][:60].replace('|', '/')} |")
        L.append("")

    if args.calibrate and judge_llm:
        normal = [t for t in tickets if t["type"] == "normal"]
        if len(normal) > 1:
            other = {t["id"]: normal[(i + 1) % len(normal)] for i, t in enumerate(normal)}
            with ThreadPoolExecutor(args.workers) as pool:
                ref = list(pool.map(lambda t: judge(judge_llm, t, t["reference"], t["gold_sections"], store), normal))
                mis = list(pool.map(lambda t: judge(judge_llm, t, other[t["id"]]["reference"], t["gold_sections"], store), normal))
            L += ["## Judge calibration (normal tickets)\n",
                  "| Reply judged | n | Correctness | Fully correct | Faithfulness |", "|---|---:|---:|---:|---:|",
                  f"| Reference reply of the ticket (expected 2) | {len(ref)} | {fmt(mean(j['correctness'] for j in ref))} | "
                  f"{fmt(mean(float(j['correctness'] == 2) for j in ref))} | {fmt(mean(j['faithfulness'] for j in ref))} |",
                  f"| Reference of another ticket (expected 0) | {len(mis)} | {fmt(mean(j['correctness'] for j in mis))} | "
                  f"{fmt(mean(float(j['correctness'] == 2) for j in mis))} | {fmt(mean(j['faithfulness'] for j in mis))} |", ""]
            summary["_calibration"] = {"reference": mean(j["correctness"] for j in ref), "mismatched": mean(j["correctness"] for j in mis)}

    costs = {m.model: m.usage.cost(m.model) for m in (llm, grader_llm, judge_llm) if m}
    L.append("## Cost of this run\n\n" + ", ".join(f"{k}: USD {v:.3f}" for k, v in costs.items())
             + " (cached calls counted at their original cost).")

    out_dir = ROOT / "reports" / "eval" / args.split
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    with (out_dir / "per_ticket.jsonl").open("w", encoding="utf-8") as f:
        for n in outs:
            for t in tickets:
                f.write(json.dumps({"system": n, "id": t["id"], "type": t["type"], "expected": t["expected_decision"],
                                    **outs[n][t["id"]], "auto": auto[n][t["id"]], "judge": judged[n].get(t["id"])},
                                   ensure_ascii=False) + "\n")
    print("\n".join(L))
    print(f"\nSaved to {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
