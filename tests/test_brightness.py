"""Tests for screen brightness parsing and tool behavior."""

import pytest

from tuffy.tools import brightness


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (60, 60),
        ("60%", 60),
        ("25", 25),
        ("from 25% to 60%", 60),
        ("25% to 60%", 60),
        ("high", 90),
        ("max", 100),
        ("low", 25),
        ("dim", 15),
        ("medium", 55),
        (150, 100),
        (-10, 0),
    ],
)
def test_parse_brightness_level(raw, expected):
    assert brightness.parse_brightness_level(raw) == expected


def test_parse_brightness_invalid():
    with pytest.raises(ValueError):
        brightness.parse_brightness_level("purple banana")


def test_set_and_adjust_brightness_with_mocked_sbc(monkeypatch):
    state = {"level": 25}

    class FakeSBC:
        @staticmethod
        def get_brightness():
            return [state["level"]]

        @staticmethod
        def set_brightness(val):
            state["level"] = val

    monkeypatch.setattr(brightness, "sbc", FakeSBC)

    res1 = brightness.set_brightness("from 25% to 60%")
    assert res1["ok"] is True
    assert res1["brightness"] == 60
    assert state["level"] == 60
    assert res1["badge"] == "Brightness → 60%"

    res2 = brightness.adjust_brightness(20)
    assert res2["ok"] is True
    assert res2["brightness"] == 80
    assert state["level"] == 80
