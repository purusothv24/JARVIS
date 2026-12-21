from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR

from .models import NormalizedBoundingBox


@dataclass(frozen=True, slots=True)
class PixelBoundingBox:
    x: int
    y: int
    width: int
    height: int

    def to_dict(self) -> dict[str, int]:
        return {
            "x": self.x,
            "y": self.y,
            "width": self.width,
            "height": self.height,
        }


def normalized_box_to_pixels(
    bounding_box: NormalizedBoundingBox,
    image_width: int,
    image_height: int,
) -> PixelBoundingBox:
    if not isinstance(bounding_box, NormalizedBoundingBox):
        raise TypeError("A normalized bounding box is required.")
    if (
        isinstance(image_width, bool)
        or not isinstance(image_width, int)
        or image_width <= 0
        or isinstance(image_height, bool)
        or not isinstance(image_height, int)
        or image_height <= 0
    ):
        raise ValueError("Image dimensions must be positive integers.")

    left = int(
        (Decimal(str(bounding_box.x)) * image_width).to_integral_value(
            rounding=ROUND_FLOOR
        )
    )
    top = int(
        (Decimal(str(bounding_box.y)) * image_height).to_integral_value(
            rounding=ROUND_FLOOR
        )
    )
    right = int(
        (
            (Decimal(str(bounding_box.x)) + Decimal(str(bounding_box.width)))
            * image_width
        ).to_integral_value(rounding=ROUND_CEILING)
    )
    bottom = int(
        (
            (Decimal(str(bounding_box.y)) + Decimal(str(bounding_box.height)))
            * image_height
        ).to_integral_value(rounding=ROUND_CEILING)
    )
    left = min(max(left, 0), image_width)
    top = min(max(top, 0), image_height)
    right = min(max(right, left + 1), image_width)
    bottom = min(max(bottom, top + 1), image_height)
    return PixelBoundingBox(
        x=left,
        y=top,
        width=right - left,
        height=bottom - top,
    )
