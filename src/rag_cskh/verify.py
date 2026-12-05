"""Citation check (Corrective RAG, Week 8).

After the answer branch, a second model reads the reply and the sections it cites and lists every factual claim
(a number, a time limit, a fee, a condition, a product specification, a yes/no statement about a rule or a
product) with the cited section that states it, or none. Courtesy, restatements of the ticket and generic next
steps ("anh/chị liên hệ cửa hàng") are not claims. The reply passes when every claim is supported. On failure the
pipeline regenerates once with the unsupported claims as feedback, and escalates if the second reply still fails.
This targets the Week-7 failure mode "answer from absence" (E014: a weight that is not in the catalogue; E019: a
feature concluded from a list that does not mention it).
"""

from __future__ import annotations

from rag_cskh.evidence import SectionStore

INSTRUCTIONS = """Bạn kiểm tra trích dẫn cho câu trả lời gửi khách của bộ phận chăm sóc khách hàng (chuỗi bán lẻ điện máy tại Việt Nam).
Liệt kê MỌI thông tin cụ thể trong câu trả lời: con số, thời hạn, mức phí, điều kiện, thông số sản phẩm, khẳng định có/không về quy định hoặc sản phẩm. Không tính lời chào, câu nhắc lại câu hỏi của khách, lời cảm ơn và gợi ý chung (vd "anh/chị liên hệ cửa hàng").
Với mỗi thông tin: supported = true chỉ khi một mục tài liệu được cung cấp nêu rõ thông tin đó (được phép diễn đạt khác, không được suy ra từ việc tài liệu không nhắc tới); section = số thứ tự mục làm căn cứ, 0 nếu không có."""

SCHEMA = {
    "type": "object",
    "properties": {"claims": {"type": "array", "items": {
        "type": "object",
        "properties": {"claim": {"type": "string"}, "supported": {"type": "boolean"}, "section": {"type": "integer"}},
        "required": ["claim", "supported", "section"], "additionalProperties": False}}},
    "required": ["claims"],
    "additionalProperties": False,
}


def build_messages(reply: str, cited: list[str], store: SectionStore) -> list[dict]:
    blocks = "\n\n".join(store.block(c, str(i)) for i, c in enumerate(cited, 1)) or "(không có mục nào)"
    return [{"role": "system", "content": INSTRUCTIONS},
            {"role": "user", "content": f"CÁC MỤC TÀI LIỆU ĐƯỢC TRÍCH DẪN:\n{blocks}\n\nCÂU TRẢ LỜI:\n{reply}"}]


def check(llm, reply: str, cited: list[str], store: SectionStore) -> dict:
    out, _ = llm.chat_json(build_messages(reply, cited, store), SCHEMA, "citation_check")
    claims = [{"claim": c["claim"], "supported": bool(c["supported"]),
               "section": cited[c["section"] - 1] if 1 <= c.get("section", 0) <= len(cited) else None}
              for c in out.get("claims", [])]
    unsupported = [c["claim"] for c in claims if not c["supported"] or not c["section"]]
    return {"passed": not unsupported, "claims": claims, "unsupported": unsupported}


def feedback_message(unsupported: list[str]) -> dict:
    items = "\n".join(f"- {u}" for u in unsupported)
    return {"role": "user", "content": "Câu trả lời trước có các thông tin mà tài liệu được trích dẫn không nêu:\n" + items +
            "\nViết lại: bỏ hoặc sửa các thông tin đó cho đúng tài liệu. Nếu tài liệu không có thông tin khách hỏi, "
            "chọn decision \"escalate\" thay vì đoán."}
