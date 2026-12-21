from __future__ import annotations

import pytest

from app.vision import NormalizedBoundingBox, normalized_box_to_pixels


def test_normalized_box_conversion_preserves_origin_and_orientation() -> None:
    box = NormalizedBoundingBox(x=0.25, y=0.5, width=0.25, height=0.25)

    pixels = normalized_box_to_pixels(box, image_width=800, image_height=400)

    assert pixels.to_dict() == {"x": 200, "y": 200, "width": 200, "height": 100}


def test_pixel_conversion_scales_against_each_original_image_size() -> None:
    box = NormalizedBoundingBox(x=0.1, y=0.2, width=0.3, height=0.4)

    first = normalized_box_to_pixels(box, image_width=100, image_height=50)
    second = normalized_box_to_pixels(box, image_width=1000, image_height=500)

    assert first.to_dict() == {"x": 10, "y": 10, "width": 30, "height": 20}
    assert second.to_dict() == {"x": 100, "y": 100, "width": 300, "height": 200}


def test_pixel_conversion_uses_outward_rounding_and_clamps_to_image_edges() -> None:
    box = NormalizedBoundingBox(x=0.99, y=0.99, width=0.01, height=0.01)

    pixels = normalized_box_to_pixels(box, image_width=101, image_height=99)

    assert pixels.to_dict() == {"x": 99, "y": 98, "width": 2, "height": 1}
    assert pixels.x + pixels.width <= 101
    assert pixels.y + pixels.height <= 99


@pytest.mark.parametrize(
    ("width", "height"),
    [(0, 100), (100, 0), (-1, 100), (100, -1), (True, 100), (100, 1.5)],
)
def test_pixel_conversion_rejects_invalid_image_dimensions(
    width: int,
    height: int,
) -> None:
    with pytest.raises(ValueError, match="positive integers"):
        normalized_box_to_pixels(
            NormalizedBoundingBox(x=0.1, y=0.1, width=0.2, height=0.2),
            image_width=width,
            image_height=height,
        )


@pytest.mark.parametrize(
    ("x", "y", "width", "height"),
    [
        (-0.1, 0.1, 0.2, 0.2),
        (0.1, 1.1, 0.2, 0.2),
        (0.8, 0.1, 0.3, 0.2),
        (0.1, 0.1, 0, 0.2),
        (0.1, 0.1, 0.2, float("inf")),
    ],
)
def test_normalized_box_rejects_invalid_coordinates(
    x: float,
    y: float,
    width: float,
    height: float,
) -> None:
    with pytest.raises(ValueError):
        NormalizedBoundingBox(x=x, y=y, width=width, height=height)


def test_pixel_conversion_rejects_untyped_box() -> None:
    with pytest.raises(TypeError, match="normalized bounding box"):
        normalized_box_to_pixels(
            {"x": 0.1, "y": 0.1, "width": 0.2, "height": 0.2},  # type: ignore[arg-type]
            100,
            100,
        )
