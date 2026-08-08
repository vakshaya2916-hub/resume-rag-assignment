from __future__ import annotations

from pathlib import Path

from fs_tools import list_files, read_file, search_in_file, write_file


def test_write_read_and_search_txt(tmp_path: Path) -> None:
    path = tmp_path / "nested" / "resume.txt"
    written = write_file(str(path), "Jane Doe\nSKILLS\nPython and SQL\n")
    assert written["success"] is True

    loaded = read_file(str(path))
    assert loaded["success"] is True
    assert "Python" in loaded["content"]
    assert loaded["metadata"]["word_count"] >= 5

    matches = search_in_file(str(path), "python")
    assert matches["success"] is True
    assert matches["match_count"] == 1


def test_list_files_filters_extensions(tmp_path: Path) -> None:
    (tmp_path / "a.txt").write_text("a", encoding="utf-8")
    (tmp_path / "b.pdf").write_bytes(b"not parsed")
    rows = list_files(str(tmp_path), ".txt")
    assert [row["name"] for row in rows] == ["a.txt"]
