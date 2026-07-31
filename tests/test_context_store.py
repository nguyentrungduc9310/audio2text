import pytest

from core import context_store


@pytest.fixture(autouse=True)
def store_in_tmp(tmp_path, monkeypatch):
    monkeypatch.setenv("A2T_CONTEXT_PATH", str(tmp_path / "context.md"))


CONTEXT = """Công ty ClimbFactory, sản phẩm chính là ứng dụng theo dõi thể trạng.
Dự án Condition Graph: biểu đồ thể trạng theo tuần, tháng, quý.
Thành viên: ゲイム (Nghiêm), ドゥック (Đức), 山崎, 高橋."""


class TestPersistence:

    def test_what_is_saved_can_be_loaded(self):
        context_store.save(CONTEXT)

        assert context_store.load() == CONTEXT

    def test_an_absent_file_loads_as_empty(self):
        assert context_store.load() == ""

    def test_saving_creates_the_directory(self, tmp_path, monkeypatch):
        monkeypatch.setenv("A2T_CONTEXT_PATH", str(tmp_path / "deep" / "context.md"))

        assert context_store.save("x") is True
        assert context_store.load() == "x"

    def test_an_unwritable_location_is_reported_not_raised(self, tmp_path, monkeypatch):
        blocker = tmp_path / "afile"
        blocker.write_text("x", encoding="utf-8")
        monkeypatch.setenv("A2T_CONTEXT_PATH", str(blocker / "context.md"))

        assert context_store.save("y") is False

    def test_surrounding_whitespace_is_dropped(self):
        context_store.save("\n\n  nội dung  \n\n")

        assert context_store.load() == "nội dung"


class TestAsrHint:
    """Whisper conditions on roughly the last 224 tokens of its prompt, and the
    glossary needs room there too, so only the opening of the context goes in."""

    def test_a_short_context_is_passed_whole(self):
        assert context_store.asr_hint("Dự án Condition Graph") == "Dự án Condition Graph"

    def test_a_long_context_is_trimmed(self):
        assert len(context_store.asr_hint("x" * 5000)) <= 400

    def test_trimming_stops_at_a_line_break(self):
        # A name cut in half would teach the recogniser the wrong spelling,
        # which is the opposite of the point.
        text = ("a" * 380) + "\n" + ("ゲイム" * 100)

        assert context_store.asr_hint(text) == "a" * 380

    def test_an_empty_context_yields_nothing(self):
        assert context_store.asr_hint("") is None
        assert context_store.asr_hint(None) is None
        assert context_store.asr_hint("   ") is None

    def test_the_limit_is_adjustable(self):
        assert len(context_store.asr_hint("y" * 500, limit=50)) <= 50


class TestSummaryHint:

    def test_the_context_is_labelled_for_the_model(self):
        hint = context_store.summary_hint(CONTEXT)

        assert "Bối cảnh" in hint
        assert "Condition Graph" in hint

    def test_it_ends_with_a_gap_before_the_transcript(self):
        assert context_store.summary_hint("x").endswith("\n\n")

    def test_no_context_adds_nothing_at_all(self):
        assert context_store.summary_hint("") == ""
        assert context_store.summary_hint(None) == ""
