"""Tests for wake-word detection, Siri-like personality, and screen-vision intent detection."""

from tuffy.personality import Personality, WakePhraseDetector, should_attach_screen


def test_wake_word_exact_and_prefixed():
    det = WakePhraseDetector("tuffy")

    m1 = det.match("Tuffy")
    assert m1.triggered is True
    assert m1.trailing_command == ""

    m2 = det.match("Hey Tuffy!")
    assert m2.triggered is True
    assert m2.trailing_command == ""

    m3 = det.match("Hey Tuffy, set brightness to 60 percent")
    assert m3.triggered is True
    assert m3.trailing_command == "set brightness to 60 percent"


def test_wake_word_phonetic_aliases():
    det = WakePhraseDetector("tuffy")
    for heard in ("taffy", "toffee open spotify", "ok tuffi check my screen"):
        m = det.match(heard)
        assert m.triggered is True, f"Expected '{heard}' to trigger Tuffy"


def test_wake_word_ignores_unrelated_speech():
    det = WakePhraseDetector("tuffy")
    assert det.match("hello world").triggered is False
    assert det.match("what is the weather today").triggered is False
    assert det.match("").triggered is False


def test_personality_never_repeats_back_to_back():
    p = Personality(["Yes, what can I do for you today?", "Uh huh?", "Yes?"])
    prev = p.pick_wake_response()
    for _ in range(25):
        curr = p.pick_wake_response()
        assert curr != prev
        prev = curr


def test_should_attach_screen_for_assignments_and_ppt():
    assert should_attach_screen("Is this correct?") is True
    assert should_attach_screen("Can you check my assignment on this tab?") is True
    assert should_attach_screen("How is this design?") is True
    assert should_attach_screen("Review my PowerPoint slide layout") is True
    assert should_attach_screen("What's on my screen right now?") is True

    # Non-visual commands should not force a screenshot
    assert should_attach_screen("Set brightness to 60%") is False
    assert should_attach_screen("Open Spotify") is False
    assert should_attach_screen("Place a sticky note for tomorrow") is False
