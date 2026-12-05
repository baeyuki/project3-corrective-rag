"""Replies for the clarify and escalate branches (Corrective RAG, Week 8).

The decision is already taken by the grader; this step only words it for the customer, following
QT-MAU-PHAN-HOI-2026 (greeting and restatement, what happens next with a time frame, closing; "em" / "anh/chị";
at most 120 words; no document codes, no internal details, no promise outside the documents):
- clarify: ask for the grader's missing items (at most three), each with a short reason;
- escalate: say the request was passed to the responsible department and give the response times of the
  complaints policy (CS-KHIEU-NAI-2025#thoi-han-phan-hoi); never answer, never mention that documents disagree.
The agent also gets an internal note (not shown to the customer) with the reason: the conflicting sections and their
values, or the fact that no document covers the question.
"""

from __future__ import annotations

from rag_cskh.evidence import SectionStore

RESPONSE_TIME_SECTION = "CS-KHIEU-NAI-2025#thoi-han-phan-hoi"
MAX_ASK = 3

INSTRUCTIONS = """Bạn soạn tin nhắn trả lời khách thay cho nhân viên chăm sóc khách hàng của một chuỗi bán lẻ điện máy tại Việt Nam. Quyết định xử lý đã có sẵn; bạn chỉ diễn đạt quyết định đó.
Quy chuẩn: lời chào và xác nhận lại vấn đề của khách; nội dung chính; bước tiếp theo kèm mốc thời gian nếu được cung cấp; lời kết. Xưng "em", gọi khách là "anh/chị". Câu ngắn, tối đa 120 từ. Không ghi mã tài liệu hay tên hệ thống nội bộ, không cam kết thời hạn, bồi thường hoặc ngoại lệ ngoài thông tin được cung cấp, không yêu cầu mật khẩu, mã PIN, CVV hoặc OTP.
- Nếu QUYẾT ĐỊNH là "hỏi thêm": không trả lời câu hỏi; xin đúng các thông tin được liệt kê (tối đa 3), mỗi thông tin kèm lý do ngắn vì sao cần.
- Nếu QUYẾT ĐỊNH là "chuyển cấp": không trả lời câu hỏi và không đoán; báo khách yêu cầu đã được ghi nhận và chuyển bộ phận phụ trách kiểm tra, nêu thời hạn phản hồi theo đoạn THỜI HẠN PHẢN HỒI; không nhắc tới việc tài liệu nội bộ chưa thống nhất hay thiếu thông tin."""

SCHEMA = {
    "type": "object",
    "properties": {"reply": {"type": "string"}},
    "required": ["reply"],
    "additionalProperties": False,
}


def build_messages(ticket: str, decision: str, store: SectionStore, ask: list[dict] | None = None) -> list[dict]:
    if decision == "clarify":
        items = "\n".join(f"- {m['item']}" + (f" (căn cứ: {store.sections[m['required_by']][1].heading})"
                                              if m.get("required_by") in store.sections else "")
                          for m in (ask or [])[:MAX_ASK])
        body = f"QUYẾT ĐỊNH: hỏi thêm\nTHÔNG TIN CẦN HỎI:\n{items}"
    else:
        _, s = store.sections[RESPONSE_TIME_SECTION]
        body = f"QUYẾT ĐỊNH: chuyển cấp\nTHỜI HẠN PHẢN HỒI: {s.body}"
    return [{"role": "system", "content": INSTRUCTIONS}, {"role": "user", "content": f"TICKET CỦA KHÁCH:\n{ticket}\n\n{body}"}]


def internal_note(grade: dict) -> str:
    if grade["trigger"] == "conflict":
        parts = [f"{c['a']} ({c['value_a']}) / {c['b']} ({c['value_b']})" for c in grade["conflicts"]]
        return "Tài liệu mâu thuẫn, cần trưởng ca hoặc bộ phận ban hành xác nhận: " + "; ".join(parts)
    if grade["trigger"] in ("no_evidence", "unsupported"):
        return "Không tài liệu nào nêu thông tin khách hỏi; chuyển bộ phận phụ trách: " + grade["sub_questions"][0]["question"] \
            if grade.get("sub_questions") else "Không tài liệu nào nêu thông tin khách hỏi."
    if grade["trigger"] == "missing_info":
        return "Cần khách bổ sung: " + "; ".join(m["item"] for m in grade["missing_info"][:MAX_ASK])
    return ""


def respond(llm, ticket: str, decision: str, store: SectionStore, ask: list[dict] | None = None) -> str:
    out, _ = llm.chat_json(build_messages(ticket, decision, store, ask), SCHEMA, "branch_reply")
    return out["reply"].strip()
