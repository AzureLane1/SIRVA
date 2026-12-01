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
    fuzzy = resolve_app_match("powerpint", start_menu_index=idx, start_apps_index={})
    assert fuzzy is not None
    assert fuzzy[0] == "Microsoft PowerPoint"


def test_resolve_uwp_and_store_start_apps():
    fake_uwp = {
        "capcut": ("CapCut", "ByteDance.CapCut_1234!App"),
        "microsoft whiteboard": ("Microsoft Whiteboard", "Microsoft.Whiteboard_8wekyb3d8bbwe!App"),
    }
    m1 = resolve_app_match("capcut", start_menu_index={}, start_apps_index=fake_uwp)
    assert m1 is not None
    assert m1[0] == "CapCut"
    assert m1[2] == "uwp"
    assert m1[1].startswith("shell:AppsFolder\\")

    m2 = resolve_app_match("whiteboard", start_menu_index={}, start_apps_index=fake_uwp)
    assert m2 is not None
    assert m2[0] == "Microsoft Whiteboard"
    assert m2[2] == "uwp"

