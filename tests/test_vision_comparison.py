from __future__ import annotations

from typing import Any

from app.vision.comparison import compare_visual_snapshots
from app.vision.presentation import present_screen_comparison


def element(
    label: str | None,
    *,
    element_type: str | None = "button",
    x: float = 0.1,
    y: float = 0.1,
    width: float = 0.2,
    height: float = 0.1,
) -> dict[str, Any]:
    return {
        "label": label,
        "element_type": element_type,
        "bounding_box": {"x": x, "y": y, "width": width, "height": height},
        "confidence": 0.9,
    }


def text(
    content: str,
    *,
    order: int = 1,
    x: float = 0.1,
    y: float = 0.5,
    width: float = 0.3,
) -> dict[str, Any]:
    return {
        "text": content,
        "reading_order": order,
        "bounding_box": {"x": x, "y": y, "width": width, "height": 0.1},
        "confidence": 0.9,
        "classification": "paragraph",
    }


def snapshot(
    *,
    elements: list[dict[str, Any]] | None = None,
    text_blocks: list[dict[str, Any]] | None = None,
    width: int = 1280,
    height: int = 720,
    operation_id: str = "task-1",
) -> dict[str, Any]:
    return {
        "operation_id": operation_id,
        "visual_elements": elements or [],
        "text_blocks": text_blocks or [],
        "image_dimensions": {"width": width, "height": height},
    }


def test_comparison_detects_new_removed_and_moved_visual_elements() -> None:
    previous = snapshot(
        elements=[
            element("Save"),
            element("Cancel", x=0.7),
        ]
    )
    current = snapshot(
        elements=[
            element("Save", x=0.5),
            element("Help", x=0.1, y=0.8),
        ],
        operation_id="task-2",
    )

    changes = compare_visual_snapshots(previous, current)

    assert [item["label"] for item in changes["visual_added"]] == ["Help"]
    assert [item["label"] for item in changes["visual_removed"]] == ["Cancel"]
    assert len(changes["visual_moved"]) == 1
    assert changes["visual_moved"][0]["before"] == "Save"
    assert changes["current_operation_id"] == "task-2"


def test_element_label_change_is_reported_for_a_strong_spatial_match() -> None:
    changes = compare_visual_snapshots(
        snapshot(elements=[element("Save")]),
        snapshot(elements=[element("Submit")]),
    )

    assert changes["visual_changed"] == [{"before": "Save", "after": "Submit"}]
    assert changes["visual_added"] == []
    assert changes["visual_removed"] == []


def test_comparison_detects_added_removed_and_changed_text() -> None:
    previous = snapshot(
        text_blocks=[
            text("Loading", order=1),
            text("Access Denied", order=2, x=0.6),
        ]
    )
    current = snapshot(
        text_blocks=[
            text("Ready", order=1),
            text("New message", order=2, x=0.85, width=0.15),
        ]
    )

    changes = compare_visual_snapshots(previous, current)

    assert [item["text"] for item in changes["text_added"]] == ["New message"]
    assert [item["text"] for item in changes["text_removed"]] == ["Access Denied"]
    assert changes["text_changed"] == [
        {
            "before": "Loading",
            "after": "Ready",
            "before_box": text("Loading")["bounding_box"],
            "after_box": text("Ready")["bounding_box"],
        }
    ]


def test_identical_snapshots_and_different_dimensions_use_normalized_positions() -> None:
    previous = snapshot(
        elements=[element("Save")],
        text_blocks=[text("Welcome")],
        width=1280,
        height=720,
    )
    current = snapshot(
        elements=[element("Save")],
        text_blocks=[text("Welcome")],
        width=1920,
        height=1080,
    )

    changes = compare_visual_snapshots(previous, current)

    assert changes["visual_added"] == []
    assert changes["visual_removed"] == []
    assert changes["visual_moved"] == []
    assert changes["text_added"] == []
    assert changes["text_removed"] == []
    assert changes["text_changed"] == []
    assert changes["dimensions_changed"] is True
    assert "normalized positions" in changes["comparison_basis"].lower()


def test_comparison_remains_compatible_with_region_enriched_snapshots() -> None:
    previous = snapshot(elements=[element("Save")])
    current = snapshot(elements=[element("Save")])
    previous["visual_regions"] = [
        {
            "identifier": "toolbar",
            "region_type": "toolbar",
            "label": "Main toolbar",
            "bounding_box": {
                "x": 0.0,
                "y": 0.0,
                "width": 0.2,
                "height": 0.1,
            },
            "element_ids": ["save"],
            "text_block_ids": [],
        }
    ]
    current["visual_regions"] = previous["visual_regions"]

    changes = compare_visual_snapshots(previous, current)

    assert changes["visual_added"] == []
    assert changes["visual_removed"] == []
    assert changes["visual_changed"] == []


def test_duplicate_signatures_produce_uncertain_matches_not_disappearance() -> None:
    previous = snapshot(
        elements=[element("Save", x=0.1), element("Save", x=0.7)]
    )
    current = snapshot(elements=[element("Save", x=0.4)])

    changes = compare_visual_snapshots(previous, current)

    assert changes["visual_removed"] == []
    assert changes["visual_added"] == []
    assert changes["visual_uncertain"]


def test_position_based_ambiguous_match_is_not_claimed_as_added_or_removed() -> None:
    previous = snapshot(
        elements=[
            element(None, x=0.1, element_type="button"),
            element(None, x=0.12, element_type="button"),
        ]
    )
    current = snapshot(
        elements=[element(None, x=0.11, element_type="button")]
    )

    changes = compare_visual_snapshots(previous, current)

    assert changes["visual_uncertain"]
    assert changes["visual_removed"] == []
    assert changes["visual_added"] == []


def test_nonreciprocal_spatial_match_is_not_called_disappeared() -> None:
    changes = compare_visual_snapshots(
        snapshot(
            elements=[
                element("Old A", x=0.1),
                element("Old B", x=0.12),
                element("Old C", x=0.14),
            ]
        ),
        snapshot(elements=[element("New A", x=0.12), element("New B", x=0.14)]),
    )

    assert changes["visual_uncertain"]
    assert changes["visual_removed"] == []
    assert changes["visual_added"] == []


def test_terminal_and_voice_present_comparison_with_uncertainty() -> None:
    comparison = compare_visual_snapshots(
        snapshot(elements=[element("Save")], text_blocks=[text("Loading")]),
        snapshot(
            elements=[element("Save", x=0.5), element("Help", y=0.8)],
            text_blocks=[text("Ready")],
        ),
    )

    terminal = present_screen_comparison(comparison)
    voice = present_screen_comparison(comparison, voice=True)

    assert "Visual elements added" in terminal
    assert "Visual elements with changed approximate positions" in terminal
    assert "Text content changed" in terminal
    assert "approximate visual detections" in terminal.lower()
    assert "detectable change" in voice
    assert len(voice) < len(terminal)


def test_no_detectable_changes_does_not_claim_entire_screens_are_identical() -> None:
    changes = compare_visual_snapshots(snapshot(), snapshot(width=1920, height=1080))
    output = present_screen_comparison(changes)

    assert "No changes were detected" in output
    assert "does not establish that the entire screen is identical" in output
