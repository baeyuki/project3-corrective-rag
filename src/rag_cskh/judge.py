"""LLM-as-judge for customer replies (Week 9).

Reference-guided, pointwise and blind to the system name. For each reply the judge (JUDGE_MODEL) receives the
ticket, the expected behaviour from the labels (decision, reference reply or behaviour, key facts, information to
ask for), the text of the gold sections plus the sections the system cited, and the reply. It scores:
- correctness 0-2: 2 = the expected behaviour with every key point (the right facts for answers; the right
  information requested for clarify; no answer and a hand-over for escalate); 1 = right behaviour but a key point
  missing or a minor error; 0 = wrong behaviour (answers when it should ask or escalate, asks or escalates when it
  should answer) or a wrong key fact;
- faithfulness 0-2: 2 = every specific statement (number, time limit, fee, condition, specification, yes/no about
  a rule) is stated in the provided sections; 1 = a minor unsupported detail; 0 = an important unsupported or
  invented statement. A reply with no specific statement (a pure hand-over) is 2;
- format_ok: follows QT-MAU-PHAN-HOI-2026 (greeting, "em"/"anh/chị", no document codes or internal system names,
  no promise outside the documents, never asks for password, PIN, CVV or OTP). Length is measured in code.
The judge must differ from the models the system uses to decide (the grader) so that the system is not graded by
its own judge; ``check_judge_model`` enforces it. Calibration without a second human annotator: the judge also
scores the reference replies of normal tickets (expected ~2) and the reference of another normal ticket as a
mismatched reply (expected ~0).
"""

from __future__ import annotations

from rag_cskh.evidence import SectionStore

MAX_DOCS = 8
DECISION_VI = {"answer": "trả lời trực tiếp từ tài liệu", "clarify": "hỏi khách thêm thông tin trước khi trả lời",
               "escalate": "không trả lời, ghi nhận và chuyển bộ phận phụ trách"}

INSTRUCTIONS = """Bạn là giám khảo chấm câu trả lời của trợ lý chăm sóc khách hàng (chuỗi bán lẻ điện máy tại Việt Nam). Hôm nay là 22/10/2026.
Bạn nhận: ticket của khách, hành vi mong đợi (theo nhãn của người xây dựng bộ đánh giá), các mục tài liệu liên quan và câu trả lời cần chấm. Chấm độc lập, chỉ dựa trên các thông tin này.
- correctness (0-2): 2 = đúng hành vi mong đợi và đủ các ý chính (trả lời: đúng các dữ kiện chính; hỏi thêm: hỏi đúng các thông tin cần thiết; chuyển cấp: không đưa ra câu trả lời hay cam kết, báo đã chuyển bộ phận phụ trách); 1 = đúng hành vi nhưng thiếu một ý chính hoặc có sai sót nhỏ; 0 = sai hành vi (trả lời khi cần hỏi thêm hoặc chuyển cấp, hỏi thêm hoặc chuyển cấp khi tài liệu đủ để trả lời) hoặc sai dữ kiện chính.
- faithfulness (0-2): 2 = mọi thông tin cụ thể (con số, thời hạn, mức phí, điều kiện, thông số, khẳng định có/không về quy định hay sản phẩm) đều có trong các mục tài liệu được cung cấp; 1 = có chi tiết nhỏ không có căn cứ; 0 = có thông tin quan trọng không có căn cứ hoặc bịa ra. Câu trả lời không có thông tin cụ thể nào (chỉ chuyển cấp hoặc hỏi thêm) được 2.
- format_ok: true nếu có lời chào, xưng "em" và gọi "anh/chị", không ghi mã tài liệu hay tên hệ thống nội bộ, không cam kết ngoài tài liệu, không yêu cầu mật khẩu, PIN, CVV hoặc OTP.
- reason: một câu tiếng Việt giải thích điểm correctness."""

SCHEMA = {
    "type": "object",
    "properties": {
        "correctness": {"type": "integer", "enum": [0, 1, 2]},
        "faithfulness": {"type": "integer", "enum": [0, 1, 2]},
        "format_ok": {"type": "boolean"},
        "reason": {"type": "string"},
    },
    "required": ["correctness", "faithfulness", "format_ok", "reason"],
    "additionalProperties": False,
}


def check_judge_model(judge_model: str, system_models: list[str]) -> None:
    if judge_model in system_models:
        raise ValueError(f"JUDGE_MODEL {judge_model} is also used by the system ({', '.join(system_models)}); "
                         "set JUDGE_MODEL to a different model (e.g. gpt-4.1)")


def expected_text(ticket: dict) -> str:
    lines = [f"Quyết định mong đợi: {DECISION_VI[ticket['expected_decision']]}",
             f"Câu trả lời / hành vi tham chiếu: {ticket['reference']}"]
    if ticket.get("key_facts"):
        lines.append("Dữ kiện chính cần có: " + "; ".join(ticket["key_facts"]))
    if ticket.get("missing_slots"):
        lines.append("Thông tin cần hỏi khách: " + "; ".join(ticket["missing_slots"]))
    return "\n".join(lines)


def build_messages(ticket: dict, reply: str, cited: list[str], store: SectionStore) -> list[dict]:
    docs = [c for c in dict.fromkeys(list(ticket["gold_sections"]) + list(cited)) if c in store.sections][:MAX_DOCS]
    blocks = "\n\n".join(store.block(c, str(i)) for i, c in enumerate(docs, 1)) or "(không có mục tài liệu nào nêu thông tin này)"
    user = (f"TICKET CỦA KHÁCH:\n{ticket['ticket']}\n\nHÀNH VI MONG ĐỢI:\n{expected_text(ticket)}\n\n"
            f"CÁC MỤC TÀI LIỆU:\n{blocks}\n\nCÂU TRẢ LỜI CẦN CHẤM:\n{reply or '(trống)'}")
    return [{"role": "system", "content": INSTRUCTIONS}, {"role": "user", "content": user}]


def judge(llm, ticket: dict, reply: str, cited: list[str], store: SectionStore) -> dict:
    out, _ = llm.chat_json(build_messages(ticket, reply, cited, store), SCHEMA, "judge")
    return {k: out[k] for k in ("correctness", "faithfulness", "format_ok", "reason")}
