from core.glossary_repair import repair_segments, repair_terms


class TestJapaneseRepair:

    def test_katakana_near_miss_snaps_to_the_glossary_spelling(self):
        # Exactly the failure seen on a 13-minute recording: the prompt fixed the
        # first occurrence, Whisper mis-heard every later one.
        text = "新製品のキャンポーンについて報告をお願いします。"

        fixed, repairs = repair_terms(text, ["キャンペーン"])

        assert fixed == "新製品のキャンペーンについて報告をお願いします。"
        assert repairs == 1

    def test_every_occurrence_is_repaired(self):
        text = "キャンポーンとキャンポーンとキャンペーン"

        fixed, repairs = repair_terms(text, ["キャンペーン"])

        assert fixed.count("キャンペーン") == 3
        assert repairs == 2

    def test_already_correct_text_is_untouched(self):
        text = "キャンペーンの議事録"

        fixed, repairs = repair_terms(text, ["キャンペーン", "議事録"])

        assert fixed == text
        assert repairs == 0

    def test_unrelated_words_survive(self):
        text = "キャベツを買いました"

        fixed, repairs = repair_terms(text, ["キャンペーン"])

        assert fixed == text
        assert repairs == 0

    def test_short_terms_are_never_fuzzy_matched(self):
        # At three characters an edit is a different word, not a mis-hearing.
        text = "経理部と経営部"

        fixed, repairs = repair_terms(text, ["経理部"])

        assert fixed == text
        assert repairs == 0

    def test_longer_terms_tolerate_two_edits(self):
        text = "データのエクスポト機能"

        fixed, _ = repair_terms(text, ["エクスポート"])

        assert "エクスポート" in fixed

    def test_a_wrong_first_character_is_left_alone(self):
        # Anchoring on the first character is what keeps this conservative.
        text = "ギャンペーン"

        fixed, repairs = repair_terms(text, ["キャンペーン"])

        assert fixed == text
        assert repairs == 0


class TestLatinRepair:

    def test_token_near_miss_is_corrected(self):
        text = "we shipped the deploymnt yesterday"

        fixed, repairs = repair_terms(text, ["deployment"])

        assert fixed == "we shipped the deployment yesterday"
        assert repairs == 1

    def test_substrings_of_other_words_are_not_touched(self):
        text = "redeployments are fine"

        fixed, repairs = repair_terms(text, ["deployment"])

        assert fixed == text
        assert repairs == 0

    def test_distinct_short_words_are_not_merged(self):
        text = "the cat sat"

        fixed, repairs = repair_terms(text, ["car"])

        assert fixed == text
        assert repairs == 0


class TestInputHandling:

    def test_no_terms_is_a_no_op(self):
        assert repair_terms("anything", []) == ("anything", 0)
        assert repair_terms("anything", None) == ("anything", 0)

    def test_empty_text_is_a_no_op(self):
        assert repair_terms("", ["キャンペーン"]) == ("", 0)

    def test_blank_terms_are_ignored(self):
        assert repair_terms("キャンポーン", ["   ", ""]) == ("キャンポーン", 0)

    def test_segments_are_repaired_in_place(self):
        segments = [
            {"start": 0.0, "end": 1.0, "text": "キャンポーンの件"},
            {"start": 1.0, "end": 2.0, "text": "問題ありません"},
        ]

        repairs = repair_segments(segments, ["キャンペーン"])

        assert repairs == 1
        assert segments[0]["text"] == "キャンペーンの件"
        assert segments[1]["text"] == "問題ありません"
