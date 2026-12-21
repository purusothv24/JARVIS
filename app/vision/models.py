from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Dict, List, Optional


MAX_VISUAL_ELEMENTS = 50
MAX_TEXT_BLOCKS = 100
MAX_VISUAL_REGIONS = 30
MAX_UI_STATES_PER_ELEMENT = 7
MAX_UI_STATE_EVIDENCE_LENGTH = 300
MAX_DETECTED_TEXT_LENGTH = 2000
MAX_VISUAL_REGION_LABEL_LENGTH = 300
TEXT_BLOCK_CLASSIFICATIONS = frozenset(
    {"heading", "paragraph", "button_label", "field_label", "unknown"}
)
VISUAL_REGION_TYPES = frozenset(
    {
        "dialog",
        "form",
        "toolbar",
        "panel",
        "menu",
        "table",
        "navigation_area",
        "unknown",
    }
)
VISUAL_ELEMENT_TYPES = frozenset(
    {
        "button",
        "text_field",
        "icon",
        "menu",
        "image",
        "text",
        "link",
        "checkbox",
        "radio_button",
        "tab",
    }
)
UI_STATE_VALUES = {
    "enabled": frozenset({"enabled", "disabled", "unknown", "indeterminate"}),
    "selected": frozenset({"selected", "unselected", "unknown", "indeterminate"}),
    "checked": frozenset({"checked", "unchecked", "unknown", "indeterminate"}),
    "focused": frozenset(
        {"focused", "not_visibly_focused", "unknown", "indeterminate"}
    ),
    "expanded": frozenset({"expanded", "collapsed", "unknown", "indeterminate"}),
    "loading": frozenset(
        {"loading", "not_visibly_loading", "unknown", "indeterminate"}
    ),
    "validation_error": frozenset(
        {
            "validation_error",
            "no_visible_validation_error",
            "unknown",
            "indeterminate",
        }
    ),
}


@dataclass(slots=True)
class VisionError:
    code: str
    message: str

    def to_dict(self) -> Dict[str, str]:
        return {"code": self.code, "message": self.message}


@dataclass(slots=True)
class ImageAnalysisRequest:
    image_data: bytes = field(repr=False)
    mime_type: str
    instruction: str
    context: Optional[Dict[str, Any]] = None
    include_visual_elements: bool = False
    include_text_blocks: bool = False
    include_visual_regions: bool = False
    include_ui_states: bool = False


@dataclass(frozen=True, slots=True)
class NormalizedBoundingBox:
    x: float
    y: float
    width: float
    height: float

    def __post_init__(self) -> None:
        values = (self.x, self.y, self.width, self.height)
        if any(
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            for value in values
        ):
            raise ValueError("Bounding-box coordinates must be finite numbers.")
        if (
            self.x < 0
            or self.y < 0
            or self.width <= 0
            or self.height <= 0
            or self.x + self.width > 1
            or self.y + self.height > 1
        ):
            raise ValueError("Bounding box must be positive and within normalized image bounds.")

    def to_dict(self) -> Dict[str, float]:
        return {
            "x": float(self.x),
            "y": float(self.y),
            "width": float(self.width),
            "height": float(self.height),
        }


@dataclass(frozen=True, slots=True)
class VisualElementState:
    category: str
    value: str
    confidence: Optional[float] = None
    evidence: Optional[str] = None

    def __post_init__(self) -> None:
        if not isinstance(self.category, str):
            raise ValueError("UI state category is not recognized.")
        allowed_values = UI_STATE_VALUES.get(self.category)
        if allowed_values is None:
            raise ValueError("UI state category is not recognized.")
        if not isinstance(self.value, str) or self.value not in allowed_values:
            raise ValueError("UI state value is not valid for its category.")
        if self.confidence is not None and (
            isinstance(self.confidence, bool)
            or not isinstance(self.confidence, (int, float))
            or not math.isfinite(self.confidence)
            or not 0 <= self.confidence <= 1
        ):
            raise ValueError("UI state confidence must be between zero and one.")
        if self.evidence is not None and (
            not isinstance(self.evidence, str)
            or len(self.evidence) > MAX_UI_STATE_EVIDENCE_LENGTH
        ):
            raise ValueError("UI state evidence is invalid or too long.")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "category": self.category,
            "value": self.value,
            "confidence": (
                float(self.confidence) if self.confidence is not None else None
            ),
            "evidence": self.evidence,
        }


@dataclass(frozen=True, slots=True)
class VisualElement:
    identifier: str
    element_type: Optional[str]
    label: Optional[str]
    bounding_box: NormalizedBoundingBox
    confidence: Optional[float] = None
    interactive: Optional[bool] = None
    states: tuple[VisualElementState, ...] = ()

    def __post_init__(self) -> None:
        if (
            not isinstance(self.identifier, str)
            or not self.identifier.strip()
            or len(self.identifier) > 100
        ):
            raise ValueError("Visual-element identifier must be non-empty and bounded.")
        if self.element_type is not None and (
            not isinstance(self.element_type, str)
            or self.element_type not in VISUAL_ELEMENT_TYPES
        ):
            raise ValueError("Visual-element type is not recognized.")
        if self.label is not None and (
            not isinstance(self.label, str) or len(self.label) > 500
        ):
            raise ValueError("Visual-element label is invalid or too long.")
        if not isinstance(self.bounding_box, NormalizedBoundingBox):
            raise ValueError("Visual elements require a normalized bounding box.")
        if self.confidence is not None and (
            isinstance(self.confidence, bool)
            or not isinstance(self.confidence, (int, float))
            or not math.isfinite(self.confidence)
            or not 0 <= self.confidence <= 1
        ):
            raise ValueError("Visual-element confidence must be between zero and one.")
        if self.interactive is not None and not isinstance(self.interactive, bool):
            raise ValueError("Visual-element interactivity must be a boolean or unknown.")
        if (
            not isinstance(self.states, tuple)
            or len(self.states) > MAX_UI_STATES_PER_ELEMENT
            or any(not isinstance(state, VisualElementState) for state in self.states)
            or len({state.category for state in self.states}) != len(self.states)
        ):
            raise ValueError("Visual-element states must have unique bounded categories.")

    def to_dict(self) -> Dict[str, Any]:
        result: Dict[str, Any] = {
            "identifier": self.identifier,
            "element_type": self.element_type,
            "label": self.label,
            "bounding_box": self.bounding_box.to_dict(),
            "confidence": self.confidence,
            "interactive": self.interactive,
        }
        if self.states:
            result["states"] = [state.to_dict() for state in self.states]
        return result


@dataclass(frozen=True, slots=True)
class DetectedTextBlock:
    text: str
    bounding_box: NormalizedBoundingBox
    reading_order: int
    confidence: Optional[float] = None
    classification: Optional[str] = None
    identifier: Optional[str] = None

    def __post_init__(self) -> None:
        if (
            not isinstance(self.text, str)
            or not self.text.strip()
            or len(self.text) > MAX_DETECTED_TEXT_LENGTH
        ):
            raise ValueError("Detected text must be non-empty and bounded.")
        if not isinstance(self.bounding_box, NormalizedBoundingBox):
            raise ValueError("Detected text requires a normalized bounding box.")
        if (
            isinstance(self.reading_order, bool)
            or not isinstance(self.reading_order, int)
            or not 1 <= self.reading_order <= MAX_TEXT_BLOCKS
        ):
            raise ValueError("Text reading order must be a bounded 1-based position.")
        if self.confidence is not None and (
            isinstance(self.confidence, bool)
            or not isinstance(self.confidence, (int, float))
            or not math.isfinite(self.confidence)
            or not 0 <= self.confidence <= 1
        ):
            raise ValueError("Text confidence must be between zero and one.")
        if self.classification is not None and (
            not isinstance(self.classification, str)
            or self.classification not in TEXT_BLOCK_CLASSIFICATIONS
        ):
            raise ValueError("Text classification is not recognized.")
        if self.identifier is not None and (
            not isinstance(self.identifier, str)
            or not self.identifier.strip()
            or len(self.identifier) > 100
        ):
            raise ValueError("Text-block identifier must be non-empty and bounded.")

    def to_dict(self) -> Dict[str, Any]:
        result = {
            "text": self.text.strip(),
            "bounding_box": self.bounding_box.to_dict(),
            "reading_order": self.reading_order,
            "confidence": (
                float(self.confidence) if self.confidence is not None else None
            ),
            "classification": self.classification,
        }
        if self.identifier is not None:
            result["identifier"] = self.identifier
        return result


@dataclass(frozen=True, slots=True)
class VisualRegion:
    identifier: str
    region_type: str
    label: Optional[str]
    bounding_box: NormalizedBoundingBox
    confidence: Optional[float] = None
    element_ids: tuple[str, ...] = ()
    text_block_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if (
            not isinstance(self.identifier, str)
            or not self.identifier.strip()
            or len(self.identifier) > 100
        ):
            raise ValueError("Visual-region identifier must be non-empty and bounded.")
        if (
            not isinstance(self.region_type, str)
            or self.region_type not in VISUAL_REGION_TYPES
        ):
            raise ValueError("Visual-region type is not recognized.")
        if self.label is not None and (
            not isinstance(self.label, str)
            or len(self.label) > MAX_VISUAL_REGION_LABEL_LENGTH
        ):
            raise ValueError("Visual-region label is invalid or too long.")
        if not isinstance(self.bounding_box, NormalizedBoundingBox):
            raise ValueError("Visual regions require a normalized bounding box.")
        if self.confidence is not None and (
            isinstance(self.confidence, bool)
            or not isinstance(self.confidence, (int, float))
            or not math.isfinite(self.confidence)
            or not 0 <= self.confidence <= 1
        ):
            raise ValueError("Visual-region confidence must be between zero and one.")
        for identifiers, maximum in (
            (self.element_ids, MAX_VISUAL_ELEMENTS),
            (self.text_block_ids, MAX_TEXT_BLOCKS),
        ):
            if (
                not isinstance(identifiers, tuple)
                or len(identifiers) > maximum
                or any(
                    not isinstance(identifier, str)
                    or not identifier.strip()
                    or len(identifier) > 100
                    for identifier in identifiers
                )
                or len(set(identifiers)) != len(identifiers)
            ):
                raise ValueError("Visual-region references must be unique identifiers.")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "identifier": self.identifier,
            "region_type": self.region_type,
            "label": self.label,
            "bounding_box": self.bounding_box.to_dict(),
            "confidence": (
                float(self.confidence) if self.confidence is not None else None
            ),
            "element_ids": list(self.element_ids),
            "text_block_ids": list(self.text_block_ids),
        }


@dataclass(slots=True)
class ImageAnalysisResponse:
    provider: str
    success: bool
    available: bool
    status: str
    model: Optional[str] = None
    description: Optional[str] = None
    objects: List[str] = field(default_factory=list)
    visible_text: Optional[List[str]] = None
    observations: List[str] = field(default_factory=list)
    error: Optional[VisionError] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    visual_elements: List[VisualElement] = field(default_factory=list)
    localization_accuracy: Optional[str] = None
    coordinate_space: Optional[str] = None
    text_blocks: List[DetectedTextBlock] = field(default_factory=list)
    visual_regions: List[VisualRegion] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "provider": self.provider,
            "success": self.success,
            "available": self.available,
            "status": self.status,
            "model": self.model,
            "description": self.description,
            "objects": list(self.objects),
            "visible_text": (
                list(self.visible_text) if self.visible_text is not None else None
            ),
            "observations": list(self.observations),
            "error": self.error.to_dict() if self.error else None,
            "metadata": dict(self.metadata),
            "visual_elements": [element.to_dict() for element in self.visual_elements],
            "text_blocks": [block.to_dict() for block in self.text_blocks],
            "visual_regions": [region.to_dict() for region in self.visual_regions],
            "localization_accuracy": self.localization_accuracy,
            "coordinate_space": self.coordinate_space,
        }
