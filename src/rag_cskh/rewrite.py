"""Query rewriting (Corrective RAG, Week 8).

Called once when the grader finds no evidence for the main question (trigger ``no_evidence``). The LLM sees the
ticket, the main question and the titles of the sections that were judged not useful, and proposes up to
``MAX_REWRITES`` new search queries in the knowledge base's own vocabulary (policy terms instead of chat words,
the product category instead of a model nickname, the operation instead of the symptom). Retrieval and grading
are then repeated with the old and new queries. The rewrite never answers and never adds facts about the case.
"""

from __future__ import annotations

MAX_REWRITES = 2

INSTRUCTIONS = """Bạn giúp tìm tài liệu nội bộ của một chuỗi bán lẻ điện máy tại Việt Nam. Lần tìm đầu chưa thấy mục tài liệu trả lời được câu hỏi chính của khách.
Viết tối đa 2 truy vấn tìm kiếm MỚI, khác cách diễn đạt cũ: dùng thuật ngữ của chính sách, quy trình hoặc danh mục sản phẩm (vd "phí giao hàng", "điều kiện đổi trả", "thông số kỹ thuật", "phạm vi dịch vụ"), gọi tên loại sản phẩm hoặc dịch vụ thay cho cách nói của khách, nêu thao tác cần làm thay cho triệu chứng.
Không trả lời câu hỏi, không thêm thông tin về trường hợp của khách, không lặp lại tiêu đề các mục đã thấy không phù hợp."""

SCHEMA = {
    "type": "object",
    "properties": {"queries": {"type": "array", "items": {"type": "string"}}},
    "required": ["queries"],
    "additionalProperties": False,
}


def build_messages(ticket: str, main_question: str, rejected_titles: list[str]) -> list[dict]:
    seen = "\n".join(f"- {t}" for t in rejected_titles) or "(không có)"
    user = f"TICKET:\n{ticket}\n\nCÂU HỎI CHÍNH: {main_question}\n\nCÁC MỤC ĐÃ THẤY KHÔNG PHÙ HỢP:\n{seen}"
    return [{"role": "system", "content": INSTRUCTIONS}, {"role": "user", "content": user}]


def rewrite(llm, ticket: str, main_question: str, rejected_titles: list[str], previous: list[str]) -> list[str]:
    out, _ = llm.chat_json(build_messages(ticket, main_question, rejected_titles), SCHEMA, "query_rewrite")
    old = {" ".join(q.lower().split()) for q in previous}
    new = []
    for q in out.get("queries", []):
        key = " ".join(q.lower().split())
        if key and key not in old:
            old.add(key)
            new.append(q.strip())
    return new[:MAX_REWRITES]
