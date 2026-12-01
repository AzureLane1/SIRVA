"""Tests for persistent floating desktop sticky notes store."""

from pathlib import Path

from tuffy.tools.sticky_notes_store import StickyNoteStore


def test_sticky_notes_crud_persistence_and_events(tmp_path: Path):
    storage = tmp_path / "sticky_notes.json"
    events: list[tuple[str, str]] = []

    store = StickyNoteStore(storage_path=storage)
    store.subscribe(lambda ev, note: events.append((ev, note.id)))

    note = store.create(
        title="To-Do for Tomorrow",
        content="- [ ] Finish Physics Lab\n- [ ] Practice PPT slides",
        due_label="Tomorrow",
        color="mint",
    )
    assert note.title == "To-Do for Tomorrow"
    assert note.color == "mint"
    assert events[-1] == ("created", note.id)

    # Append extra task
    updated = store.append_content("Tomorrow", "- [ ] Buy notebook")
    assert updated is not None
    assert "Buy notebook" in updated.content
    assert events[-1] == ("updated", note.id)

    # Reload from disk to verify persistence across restarts
    reloaded = StickyNoteStore(storage_path=storage)
    assert len(reloaded.list_notes()) == 1
    found = reloaded.find_by_title_or_id("tomorrow")
    assert found is not None
    assert "Finish Physics Lab" in found.content
    assert "Buy notebook" in found.content

    # Delete
    removed = store.delete(note.id)
    assert removed is not None
    assert len(store.list_notes()) == 0
    assert events[-1] == ("deleted", note.id)
