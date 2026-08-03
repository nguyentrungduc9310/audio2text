"""What kind of meeting this was, and what shape its summary should take.

One format does not fit every meeting. A summary that reads well for a weekly
sync — topics, decisions, action items — is useless as the input to a bug fix,
because the details that matter there are the ones prose smooths over: which
screen, what was expected, what happened instead, how to reproduce it. A summary
of a feedback meeting is a work order, and it is read by a coding agent as often
as by a person.

So the kind is decided first, and it picks the template. Three kinds:

  feedback  someone reporting that something is wrong
  spec      deciding what to build
  general   everything else

The model does the deciding, from a bounded slice of the transcript rather than
the whole thing — the opening minutes say what a meeting is for, and paying for
the full transcript twice buys nothing. `guess_kind` is the fallback for when
there is no LLM or it answers with something unexpected; it is deliberately
biased towards `general`, because a wrong `feedback` template invents structure
that was never discussed, while a general summary of a feedback meeting is
merely less useful.
"""

import logging
import re
from typing import Optional

logger = logging.getLogger(__name__)

FEEDBACK = "feedback"
SPEC = "spec"
GENERAL = "general"

KINDS = (FEEDBACK, SPEC, GENERAL)

# Enough to see what a meeting is for. The opening states the purpose; the end
# carries the wrap-up, which is where "so we'll fix X" tends to land.
SAMPLE_HEAD = 6000
SAMPLE_TAIL = 2000

CLASSIFY_SYSTEM = (
    "Bạn phân loại biên bản họp. Trả lời đúng MỘT từ, không giải thích, "
    "không dấu câu: feedback, spec, hoặc general."
)

CLASSIFY_PROMPT = """Đọc đoạn biên bản dưới đây và cho biết cuộc họp thuộc loại nào.

- feedback: có người báo lỗi, phàn nàn, hoặc yêu cầu sửa một thứ đang chạy.
- spec: bàn để quyết định sẽ xây dựng cái gì, yêu cầu và phạm vi của nó.
- general: mọi loại còn lại (báo cáo tiến độ, họp tuần, trao đổi chung).

Nếu vừa có báo lỗi vừa có bàn tính năng mới, chọn theo phần chiếm nhiều thời
lượng hơn. Nếu không chắc, trả lời general.

=== BIÊN BẢN ===
{sample}

Một từ:"""


# Words that mark a meeting without the model's help. Kept short on purpose:
# this only runs when the model is unavailable, and a long list of weak signals
# misfires more often than it helps.
_FEEDBACK_WORDS = (
    "bug", "lỗi", "sửa lỗi", "không chạy", "báo lỗi", "phàn nàn", "feedback",
    "バグ", "不具合", "エラー", "修正", "おかしい", "動かない",
)
_SPEC_WORDS = (
    "spec", "yêu cầu", "tính năng mới", "thiết kế màn hình", "phạm vi",
    "仕様", "要件", "設計", "新機能", "スコープ",
)


def sample(text: str, head: int = SAMPLE_HEAD, tail: int = SAMPLE_TAIL) -> str:
    """The slice of a transcript worth classifying from."""
    text = (text or "").strip()
    if len(text) <= head + tail:
        return text
    return f"{text[:head]}\n\n[…]\n\n{text[-tail:]}"


def guess_kind(text: str) -> str:
    """Decide from keywords alone. Only used when the model cannot answer."""
    lowered = (text or "").lower()
    feedback = sum(lowered.count(word) for word in _FEEDBACK_WORDS)
    spec = sum(lowered.count(word) for word in _SPEC_WORDS)

    # A single passing mention is not what a meeting is about.
    if feedback >= 3 and feedback > spec:
        return FEEDBACK
    if spec >= 3 and spec > feedback:
        return SPEC
    return GENERAL


def parse_kind(answer: str) -> Optional[str]:
    """Read the model's one-word answer, tolerating the ways it embellishes."""
    words = re.findall(r"[a-zA-Z]+", (answer or "").lower())
    for word in words:
        if word in KINDS:
            return word
    return None


def classify(provider, transcript: str, model: Optional[str] = None) -> str:
    """Which of KINDS this meeting is. Never raises."""
    if not transcript or not transcript.strip():
        return GENERAL
    if provider is None:
        return guess_kind(transcript)

    try:
        answer = provider.generate(
            CLASSIFY_PROMPT.format(sample=sample(transcript)),
            system_prompt=CLASSIFY_SYSTEM,
            model=model,
        ).text
    except Exception as exc:
        logger.warning("could not classify the meeting: %s", exc)
        return guess_kind(transcript)

    kind = parse_kind(answer)
    if kind is None:
        logger.info("unexpected meeting kind %r; falling back to keywords", answer[:80])
        return guess_kind(transcript)
    return kind


# --- the templates ----------------------------------------------------------

_FEEDBACK_FORMAT = """Đây là cuộc họp phản hồi/báo lỗi. Bản tóm tắt này sẽ được
đưa thẳng cho một coding agent để nó tự tìm trong mã nguồn và sửa, nên phải viết
đủ cụ thể để làm việc đó. Trình bày theo đúng bố cục sau:

## Tổng quan
Một đoạn ngắn: hệ thống/màn hình nào đang được nói tới.

## Danh sách vấn đề
Mỗi vấn đề là một mục đánh số, và mỗi mục PHẢI có đủ các dòng sau:

### <số>. <tiêu đề ngắn gọn>
- **Màn hình / chức năng:** nơi xảy ra
- **Hiện trạng:** hệ thống đang làm gì (mô tả hành vi, không phải cảm nhận)
- **Mong muốn:** hệ thống phải làm gì thay vào đó
- **Cách tái hiện:** các bước, nếu trong họp có nói
- **Dữ liệu/điều kiện liên quan:** khoảng thời gian, loại tài khoản, thiết bị…
- **Người nêu:** ai
- **Mức độ:** nếu có nói, còn không thì ghi "không rõ"
- **Đã chốt hướng sửa:** có/không, và nếu có thì là gì

## Câu hỏi cần làm rõ
Những chỗ biên bản không đủ thông tin để sửa.

## Việc cần làm khác
Những việc không phải sửa lỗi.

QUY TẮC BẮT BUỘC: chỉ viết những gì biên bản thực sự nói. Trường nào không có
thông tin thì ghi thẳng "không rõ" — tuyệt đối không suy đoán tên màn hình, số
liệu hay các bước tái hiện. Một bước tái hiện bịa ra khiến agent đi sửa nhầm
chỗ, tệ hơn nhiều so với việc thiếu thông tin.

"""

_SPEC_FORMAT = """Đây là cuộc họp bàn về yêu cầu/thiết kế. Trình bày theo bố cục:

## Mục tiêu
Cần xây dựng cái gì, và để giải quyết việc gì.

## Phạm vi
- Có làm: …
- Không làm (đã loại ra trong họp): …

## Yêu cầu chi tiết
Đánh số từng yêu cầu. Mỗi yêu cầu viết thành câu kiểm chứng được — đọc xong
biết là đã làm đúng hay chưa.

## Ràng buộc kỹ thuật
Hiệu năng, dữ liệu, phụ thuộc, hạn chế của hệ thống hiện tại.

## Quyết định đã chốt
Mỗi quyết định kèm lý do, và phương án đã bị loại nếu có bàn tới.

## Chưa chốt
Những điểm còn để ngỏ, và ai/khi nào sẽ quyết.

QUY TẮC BẮT BUỘC: chỉ viết những gì biên bản thực sự nói. Chỗ nào chưa quyết thì
đưa vào mục "Chưa chốt", đừng tự chọn giúp một phương án.

"""

_GENERAL_FORMAT = """Trình bày theo bố cục:

## Nội dung chính
Các chủ đề đã trao đổi.

## Quyết định
Những gì đã chốt.

## Việc cần làm
Mỗi việc kèm người phụ trách và hạn, nếu biên bản có nói.

## Còn để ngỏ
Những gì chưa ngã ngũ.

"""

_FORMATS = {
    FEEDBACK: _FEEDBACK_FORMAT,
    SPEC: _SPEC_FORMAT,
    GENERAL: _GENERAL_FORMAT,
}


def summary_format(kind: str) -> str:
    """The layout instruction for a summary of this kind of meeting."""
    return _FORMATS.get(kind, _GENERAL_FORMAT)


# --- handing a meeting to a coding agent ------------------------------------

_HANDOFF_TASKS = {
    FEEDBACK: (
        "Đây là biên bản một cuộc họp phản hồi. Với mỗi vấn đề bên dưới: tìm "
        "trong mã nguồn chỗ gây ra nó, xác nhận bằng code chứ đừng đoán, rồi "
        "đề xuất cách sửa. Vấn đề nào biên bản không đủ thông tin thì nói rõ "
        "còn thiếu gì, đừng tự bịa ra."
    ),
    SPEC: (
        "Đây là biên bản một cuộc họp bàn yêu cầu. Đối chiếu với mã nguồn hiện "
        "tại: phần nào đã có, phần nào phải làm mới, phần nào mâu thuẫn với "
        "thiết kế đang chạy. Nêu rõ các điểm chưa chốt trước khi bắt tay làm."
    ),
    GENERAL: (
        "Đây là biên bản một cuộc họp. Đọc và trả lời câu hỏi của tôi về nó, "
        "chỉ dựa trên nội dung biên bản."
    ),
}


def handoff_task(kind: str) -> str:
    """The opening instruction for the text pasted into a coding agent."""
    return _HANDOFF_TASKS.get(kind, _HANDOFF_TASKS[GENERAL])
