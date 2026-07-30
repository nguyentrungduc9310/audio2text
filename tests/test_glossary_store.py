import json

import pytest

from core import glossary_store


@pytest.fixture(autouse=True)
def store_in_tmp(tmp_path, monkeypatch):
    monkeypatch.setenv("A2T_GLOSSARY_PATH", str(tmp_path / "glossary.json"))


class TestParsing:

    def test_a_mapping_is_read(self):
        assert glossary_store.parse_glossary("田中さん=Tanaka-san") == {"田中さん": "Tanaka-san"}

    def test_a_bare_term_maps_to_itself(self):
        # Still worth keeping: source terms reach Whisper as hotwords even when
        # nothing is being renamed.
        assert glossary_store.parse_glossary("ClimbFactory") == {"ClimbFactory": "ClimbFactory"}

    def test_blank_lines_and_comments_are_skipped(self):
        text = "# tên riêng\n\n田中さん=Tanaka-san\n\n"

        assert glossary_store.parse_glossary(text) == {"田中さん": "Tanaka-san"}

    def test_whitespace_around_the_separator_is_trimmed(self):
        assert glossary_store.parse_glossary("  a  =  b  ") == {"a": "b"}

    def test_an_empty_target_falls_back_to_the_source(self):
        assert glossary_store.parse_glossary("sprint=") == {"sprint": "sprint"}

    def test_a_line_with_no_source_is_dropped(self):
        assert glossary_store.parse_glossary("=orphan") == {}

    def test_a_value_containing_an_equals_sign_survives(self):
        assert glossary_store.parse_glossary("formula=a=b") == {"formula": "a=b"}

    def test_empty_input_yields_nothing(self):
        assert glossary_store.parse_glossary("") == {}
        assert glossary_store.parse_glossary(None) == {}


class TestFormatting:

    def test_a_round_trip_preserves_the_terms(self):
        terms = {"田中さん": "Tanaka-san", "sprint": "sprint"}

        assert glossary_store.parse_glossary(glossary_store.format_glossary(terms)) == terms

    def test_an_empty_glossary_formats_to_an_empty_string(self):
        assert glossary_store.format_glossary({}) == ""
        assert glossary_store.format_glossary(None) == ""


class TestPersistence:

    def test_what_is_saved_can_be_loaded(self):
        glossary_store.save({"田中さん": "Tanaka-san"})

        assert glossary_store.load() == {"田中さん": "Tanaka-san"}

    def test_japanese_is_stored_readably_not_escaped(self, tmp_path):
        # The file is meant to be editable by hand.
        glossary_store.save({"田中さん": "Tanaka-san"})

        assert "田中さん" in open(glossary_store.glossary_path(), encoding="utf-8").read()

    def test_an_absent_file_loads_as_empty(self):
        assert glossary_store.load() == {}

    def test_a_corrupt_file_loads_as_empty_rather_than_raising(self):
        # A half-written file must not stop every meeting from being recorded.
        path = glossary_store.glossary_path()
        with open(path, "w", encoding="utf-8") as handle:
            handle.write("{not json")

        assert glossary_store.load() == {}

    def test_a_json_array_is_rejected(self):
        with open(glossary_store.glossary_path(), "w", encoding="utf-8") as handle:
            json.dump(["a", "b"], handle)

        assert glossary_store.load() == {}

    def test_saving_creates_the_directory(self, tmp_path, monkeypatch):
        monkeypatch.setenv("A2T_GLOSSARY_PATH", str(tmp_path / "deep" / "nested" / "g.json"))

        assert glossary_store.save({"a": "b"}) is True
        assert glossary_store.load() == {"a": "b"}

    def test_an_unwritable_location_is_reported_not_raised(self, monkeypatch, tmp_path):
        blocker = tmp_path / "afile"
        blocker.write_text("x", encoding="utf-8")
        monkeypatch.setenv("A2T_GLOSSARY_PATH", str(blocker / "glossary.json"))

        assert glossary_store.save({"a": "b"}) is False

    def test_the_path_can_be_overridden(self, tmp_path, monkeypatch):
        monkeypatch.setenv("A2T_GLOSSARY_PATH", str(tmp_path / "custom.json"))

        assert glossary_store.glossary_path() == str(tmp_path / "custom.json")
