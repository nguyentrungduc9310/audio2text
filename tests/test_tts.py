from core import tts


class TestCleaning:

    def test_it_strips_heading_and_emphasis_markers(self):
        assert tts.clean_for_speech("## Nội dung chính") == "Nội dung chính."
        assert "**" not in tts.clean_for_speech("**【Báo cáo Sales】**")

    def test_a_heading_gains_a_full_stop_so_the_voice_pauses(self):
        assert tts.clean_for_speech("### Quyết định").endswith(".")

    def test_it_does_not_double_the_full_stop(self):
        assert tts.clean_for_speech("## Xong.") == "Xong."

    def test_bullets_lose_their_dash(self):
        assert tts.clean_for_speech("- Đại học Hakodate") == "Đại học Hakodate."

    def test_numbered_bullets_lose_their_number(self):
        assert tts.clean_for_speech("1. Chốt lịch") == "Chốt lịch."

    def test_every_line_ends_a_sentence_so_the_voice_pauses(self):
        # The chunker downstream packs short lines together with a space. A
        # bold pseudo-heading with no full stop is then read straight into the
        # bullet beneath it.
        assert tts.clean_for_speech("**【Báo cáo Sales】**") == "Báo cáo Sales."

    def test_arrows_become_words(self):
        spoken = tts.clean_for_speech("Volleyball ↔ Judo, giấy → app")
        assert "↔" not in spoken and "→" not in spoken

    def test_link_syntax_keeps_only_the_label(self):
        assert tts.clean_for_speech("[biên bản](http://x/y)") == "biên bản."

    def test_blank_lines_do_not_become_empty_sentences(self):
        assert tts.clean_for_speech("A\n\n\nB") == "A.\nB."

    def test_horizontal_rules_are_dropped(self):
        assert tts.clean_for_speech("A\n---\nB") == "A.\nB."

    def test_a_real_summary_line_survives_intact(self):
        # The shape every meeting summary actually uses.
        raw = "**【Báo cáo Sales】**\n- Đại học Hakodate: đang tiến hành."
        assert tts.clean_for_speech(raw) == (
            "Báo cáo Sales.\nĐại học Hakodate: đang tiến hành."
        )


class TestGuard:

    def test_vietnamese_is_readable(self):
        assert tts.unreadable_reason("Cuộc họp hôm nay bàn về tiến độ dự án.") is None

    def test_japanese_is_refused(self):
        reason = tts.unreadable_reason("おはようございます。神田さん戻ってくるんで始めましょう。")
        assert reason and "tiếng Việt" in reason

    def test_a_few_japanese_names_inside_vietnamese_are_fine(self):
        text = "Trường THPT 目黒 được cấp ngân sách lớn từ dự án của Tokyo trong năm nay."
        assert tts.unreadable_reason(text) is None

    def test_empty_text_is_refused(self):
        assert tts.unreadable_reason("   ") is not None

    def test_punctuation_only_is_refused(self):
        assert tts.unreadable_reason("--- ... ###") is not None


class TestVoices:

    def test_the_default_is_one_of_the_presets(self):
        assert tts.DEFAULT_VOICE in tts.VOICES

    def test_all_ten_presets_are_listed(self):
        assert len(tts.VOICES) == 10
