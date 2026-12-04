import pytest

from app.services.documents.formats import get_file_format


def test_get_file_format_valid() -> None:
    assert get_file_format("file.pdf") == "pdf"
    assert get_file_format("file.docx") == "docx"
    assert get_file_format("file.md") == "markdown"
    assert get_file_format("file.html") == "html"
    assert get_file_format("file.json") == "json"


def test_get_file_format_json_case_insensitive() -> None:
    assert get_file_format("legacy_assistant.JSON") == "json"


def test_get_file_format_invalid() -> None:
    with pytest.raises(ValueError):
        get_file_format("file.unknown")
