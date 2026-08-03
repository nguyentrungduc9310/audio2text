from core import meeting_kind as kinds
from core.llm_provider import LLMResponse


class FakeProvider:
    def __init__(self, answer="general", raises=None):
        self.answer = answer
        self.raises = raises
        self.prompts = []

    def generate(self, prompt, system_prompt="", model=None, temperature=0.3, on_token=None):
        self.prompts.append(prompt)
        if self.raises:
            raise RuntimeError(self.raises)
        return LLMResponse(text=self.answer, model="sonnet", provider="fake")


FEEDBACK_TALK = """
Màn hình nhập liệu bị lỗi, bấm lưu xong không thấy gì. Lỗi này báo mấy lần rồi.
Còn bug ở chỗ biểu đồ nữa, không chạy khi chọn 3 tháng. Cần sửa lỗi sớm.
"""

SPEC_TALK = """
Yêu cầu mới cho màn hình báo cáo: phạm vi gồm lọc theo tuần và tháng.
Thiết kế màn hình sẽ có hai tab. Đây là spec cho tính năng mới, yêu cầu chốt
trước thứ sáu. Phạm vi không bao gồm xuất Excel.
"""


class TestSampling:
    """Classification reads a slice, not the whole meeting — paying for a two
    hour transcript twice buys nothing the opening minutes do not already say."""

    def test_a_short_transcript_is_passed_whole(self):
        assert kinds.sample("ngắn") == "ngắn"

    def test_a_long_transcript_keeps_both_ends(self):
        text = "A" * 9000 + "ZZZ" + "B" * 9000

        result = kinds.sample(text)

        assert result.startswith("A")
        assert result.endswith("B")
        assert len(result) < len(text)

    def test_the_end_is_kept_because_that_is_where_conclusions_land(self):
        text = "x" * 8000 + "KẾT LUẬN CUỐI"

        assert "KẾT LUẬN CUỐI" in kinds.sample(text)


class TestParsingTheAnswer:

    def test_a_bare_word_is_read(self):
        assert kinds.parse_kind("feedback") == kinds.FEEDBACK

    def test_capitals_and_punctuation_are_tolerated(self):
        assert kinds.parse_kind("  Spec.  ") == kinds.SPEC

    def test_a_word_inside_a_sentence_is_found(self):
        assert kinds.parse_kind("This looks like feedback to me") == kinds.FEEDBACK

    def test_an_unrecognisable_answer_is_rejected(self):
        assert kinds.parse_kind("bug report") is None
        assert kinds.parse_kind("") is None
        assert kinds.parse_kind(None) is None


class TestKeywordFallback:
    """Only used when the model cannot answer, and biased towards general: a
    wrong feedback template invents structure nobody discussed."""

    def test_repeated_bug_talk_reads_as_feedback(self):
        assert kinds.guess_kind(FEEDBACK_TALK) == kinds.FEEDBACK

    def test_repeated_requirement_talk_reads_as_spec(self):
        assert kinds.guess_kind(SPEC_TALK) == kinds.SPEC

    def test_one_passing_mention_is_not_enough(self):
        assert kinds.guess_kind("Hôm nay có một lỗi nhỏ, còn lại ổn cả.") == kinds.GENERAL

    def test_nothing_recognisable_is_general(self):
        assert kinds.guess_kind("Chúng ta điểm qua tiến độ tuần này.") == kinds.GENERAL

    def test_empty_input_does_not_crash(self):
        assert kinds.guess_kind("") == kinds.GENERAL
        assert kinds.guess_kind(None) == kinds.GENERAL


class TestClassify:

    def test_the_model_decides(self):
        assert kinds.classify(FakeProvider("feedback"), "bất kỳ") == kinds.FEEDBACK

    def test_the_transcript_reaches_the_model(self):
        provider = FakeProvider()

        kinds.classify(provider, "nội dung cuộc họp")

        assert "nội dung cuộc họp" in provider.prompts[0]

    def test_a_broken_model_falls_back_to_keywords(self):
        provider = FakeProvider(raises="rate limit")

        assert kinds.classify(provider, FEEDBACK_TALK) == kinds.FEEDBACK

    def test_an_unexpected_answer_falls_back_to_keywords(self):
        provider = FakeProvider("I'd say this is a bug triage session")

        assert kinds.classify(provider, FEEDBACK_TALK) == kinds.FEEDBACK

    def test_no_provider_still_yields_a_kind(self):
        assert kinds.classify(None, SPEC_TALK) == kinds.SPEC

    def test_an_empty_transcript_is_general(self):
        assert kinds.classify(FakeProvider("feedback"), "") == kinds.GENERAL

    def test_the_result_is_always_one_of_the_known_kinds(self):
        for answer in ("feedback", "spec", "general", "nonsense", ""):
            assert kinds.classify(FakeProvider(answer), FEEDBACK_TALK) in kinds.KINDS


class TestFormats:

    def test_feedback_asks_for_what_a_fix_needs(self):
        text = kinds.summary_format(kinds.FEEDBACK)

        for required in ("Hiện trạng", "Mong muốn", "Cách tái hiện", "Màn hình"):
            assert required in text

    def test_feedback_forbids_inventing_repro_steps(self):
        # A made-up step sends the agent to the wrong file, which is worse than
        # admitting the meeting never said.
        text = kinds.summary_format(kinds.FEEDBACK)

        assert "không rõ" in text
        assert "suy đoán" in text

    def test_spec_separates_what_was_decided_from_what_was_not(self):
        text = kinds.summary_format(kinds.SPEC)

        assert "Quyết định đã chốt" in text
        assert "Chưa chốt" in text

    def test_general_keeps_the_familiar_shape(self):
        text = kinds.summary_format(kinds.GENERAL)

        assert "Quyết định" in text
        assert "Việc cần làm" in text

    def test_an_unknown_kind_does_not_crash(self):
        assert kinds.summary_format("nonsense") == kinds.summary_format(kinds.GENERAL)


class TestHandoff:

    def test_feedback_tells_the_agent_to_find_the_cause(self):
        text = kinds.handoff_task(kinds.FEEDBACK)

        assert "mã nguồn" in text
        assert "đoán" in text

    def test_every_kind_has_an_instruction(self):
        for kind in kinds.KINDS:
            assert kinds.handoff_task(kind).strip()

    def test_an_unknown_kind_falls_back(self):
        assert kinds.handoff_task("nonsense") == kinds.handoff_task(kinds.GENERAL)
