"""Tests for laptop file search, directory listing, reading, and creation."""

from pathlib import Path

from sirva.tools import files


def test_list_search_read_and_create_files(tmp_path: Path):
    docs = tmp_path / "Assignments"
    docs.mkdir()
    essay = docs / "history_essay.txt"
    essay.write_text("The Industrial Revolution began in Britain.", encoding="utf-8")

    # Ignored directory should be skipped
    ignored = docs / "node_modules"
    ignored.mkdir()
    (ignored / "history_ignore.txt").write_text("skip me", encoding="utf-8")

    listing = files.list_directory(str(docs))
    assert listing["ok"] is True
    names = [e["name"] for e in listing["entries"]]
    assert "history_essay.txt" in names

    found = files.search_files(query="history", root_path=str(tmp_path))
    assert found["ok"] is True
    assert found["count"] == 1
    assert found["results"][0]["name"] == "history_essay.txt"

    read_res = files.read_file(str(essay))
    assert read_res["ok"] is True
    assert "Industrial Revolution" in read_res["content"]

    # Binary guard
    binary = docs / "data.bin"
    binary.write_bytes(b"\x00\x01\x02binary")
    bin_res = files.read_file(str(binary))
    assert bin_res["ok"] is False

    # Create file + overwrite protection
    out_file = docs / "todo.md"
    c1 = files.create_text_file(str(out_file), "- Study math\n")
    assert c1["ok"] is True
    c2 = files.create_text_file(str(out_file), "- Replaced\n", overwrite=False)
    assert c2["ok"] is False
    c3 = files.create_text_file(str(out_file), "- Replaced\n", overwrite=True)
    assert c3["ok"] is True
    assert out_file.read_text(encoding="utf-8") == "- Replaced\n"
