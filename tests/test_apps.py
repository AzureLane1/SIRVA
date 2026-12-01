"""Tests for Windows app resolution, Start Menu indexing, and fuzzy matching."""

from pathlib import Path

from tuffy.tools.apps import index_start_menu_apps, resolve_app_match


def test_resolve_known_windows_apps():
    match = resolve_app_match("ppt", start_menu_index={})
    assert match is not None
    assert match[0] == "Microsoft PowerPoint"
    assert match[1] == "powerpnt"

    match_settings = resolve_app_match("settings", start_menu_index={})
    assert match_settings is not None
    assert match_settings[2] == "uri"


def test_index_and_fuzzy_match_start_menu_shortcuts(tmp_path: Path):
    programs = tmp_path / "Programs"
    sub = programs / "Design"
    sub.mkdir(parents=True)
    (sub / "Adobe Photoshop 2025.lnk").write_text("", encoding="utf-8")
    (sub / "Uninstall Photoshop.lnk").write_text("", encoding="utf-8")

    idx = index_start_menu_apps(extra_dirs=[programs])
    assert "adobe photoshop 2025" in idx
    assert "uninstall photoshop" not in idx

    # Substring match
    found = resolve_app_match("photoshop", start_menu_index=idx)
    assert found is not None
    assert found[0] == "Adobe Photoshop 2025"
    assert found[2] == "shortcut"

    # Fuzzy match for typo
    fuzzy = resolve_app_match("powerpint", start_menu_index=idx)
    assert fuzzy is not None
    assert fuzzy[0] == "Microsoft PowerPoint"
