from __future__ import annotations

import base64
import json
from types import SimpleNamespace
from typing import Any

import pytest

from app.config.settings import Settings
from app.vision import (
    DetectedTextBlock,
    ImageAnalysisRequest,
    MockVisionProvider,
    NormalizedBoundingBox,
    OpenAIVisionProvider,
    UnavailableVisionProvider,
    VisualRegion,
    VisionProviderRegistry,
    create_vision_provider,
    create_vision_provider_registry,
)


class FakeCompletions:
    def __init__(self, response: Any = None, error: Exception | None = None) -> None:
        self.response = response
        self.error = error
        self.calls: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        if self.error is not None:
            raise self.error
        return self.response


def fake_client(
    *,
    response_content: str = json.dumps(
        {
            "description": "A simple test image.",
            "objects": ["shape"],
            "visible_text": [],
            "observations": ["The image is low detail."],
        }
    ),
    response_model: str = "vision-test-model",
    error: Exception | None = None,
) -> tuple[Any, FakeCompletions]:
    completion = FakeCompletions(
        response=SimpleNamespace(
            id="response-test-id",
            model=response_model,
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content=response_content),
                )
            ],
        ),
        error=error,
    )
    client = SimpleNamespace(
        chat=SimpleNamespace(completions=completion),
    )
    return client, completion


def make_provider(
    *,
    client: Any = None,
    api_key: str = "test-api-key",
    **kwargs: Any,
) -> OpenAIVisionProvider:
    return OpenAIVisionProvider(
        settings=Settings(
            vision_enabled=True,
            vision_provider="openai",
            vision_model="configured-vision-model",
            ai_api_key="",
        ),
        api_key=api_key,
        client=client,
        **kwargs,
    )


def image_request(image: bytes, mime_type: str, instruction: str = "What is shown?") -> ImageAnalysisRequest:
    return ImageAnalysisRequest(
        image_data=image,
        mime_type=mime_type,
        instruction=instruction,
    )


@pytest.mark.parametrize(
    ("image_data", "mime_type"),
    [
        (b"\x89PNG\r\n\x1a\nPNG-data", "image/png"),
        (b"\xff\xd8\xffJPEG-data", "image/jpeg"),
        (b"RIFF\x04\x00\x00\x00WEBP-image", "image/webp"),
    ],
)
def test_openai_request_construction_supports_png_jpeg_and_webp(
    image_data: bytes,
    mime_type: str,
) -> None:
    client, completions = fake_client()
    provider = make_provider(client=client, timeout_seconds=4.5)

    result = provider.analyze(image_request(image_data, mime_type))

    assert result.success is True
    assert len(completions.calls) == 1
    call = completions.calls[0]
    assert call["model"] == "configured-vision-model"
    assert call["timeout"] == 4.5
    assert call["max_tokens"] == provider.max_response_tokens
    assert call["response_format"] == {"type": "json_object"}
    user_content = call["messages"][1]["content"]
    assert user_content[0] == {"type": "text", "text": "What is shown?"}
    image_part = user_content[1]
    assert image_part["type"] == "image_url"
    assert image_part["image_url"]["url"] == (
        f"data:{mime_type};base64,{base64.b64encode(image_data).decode('ascii')}"
    )


def test_structured_response_maps_description_objects_text_and_metadata() -> None:
    content = json.dumps(
        {
            "description": "A dashboard with two charts.",
            "objects": ["line chart", "bar chart"],
            "visible_text": ["Revenue"],
            "observations": ["Some labels are too small to read."],
        }
    )
    client, _ = fake_client(response_content=content)

    result = make_provider(client=client).analyze(
        image_request(b"\x89PNG\r\n\x1a\nvalid", "image/png")
    )

    assert result.success is True
    assert result.provider == "openai"
    assert result.model == "vision-test-model"
    assert result.description == "A dashboard with two charts."
    assert result.objects == ["line chart", "bar chart"]
    assert result.visible_text == ["Revenue"]
    assert result.observations == ["Some labels are too small to read."]
    assert result.metadata == {"request_id": "response-test-id"}
    assert "image_data" not in result.to_dict()


def test_localization_request_uses_strict_schema_and_parses_visual_elements() -> None:
    content = json.dumps(
        {
            "description": "A window with a Save button.",
            "objects": ["button"],
            "visible_text": ["Save"],
            "observations": ["The location is approximate."],
            "elements": [
                {
                    "identifier": "element-1",
                    "element_type": "button",
                    "label": "Save",
                    "bounding_box": {
                        "x": 0.1,
                        "y": 0.2,
                        "width": 0.3,
                        "height": 0.1,
                    },
                    "confidence": 0.91,
                    "interactive": True,
                }
            ],
        }
    )
    client, completions = fake_client(response_content=content)
    provider = make_provider(client=client)
    request = image_request(
        b"\x89PNG\r\n\x1a\nvalid",
        "image/png",
    )
    request.include_visual_elements = True

    result = provider.analyze(request)

    assert result.success is True
    assert result.localization_accuracy == "approximate"
    assert result.coordinate_space == "normalized_image"
    assert result.visual_elements[0].to_dict() == {
        "identifier": "element-1",
        "element_type": "button",
        "label": "Save",
        "bounding_box": {"x": 0.1, "y": 0.2, "width": 0.3, "height": 0.1},
        "confidence": 0.91,
        "interactive": True,
    }
    call = completions.calls[0]
    assert call["response_format"]["type"] == "json_schema"
    assert call["response_format"]["json_schema"]["strict"] is True
    assert (
        call["response_format"]["json_schema"]["schema"]["properties"]["elements"][
            "maxItems"
        ]
        == 50
    )
    assert "approximate visual estimates" in call["messages"][0]["content"]


def _text_block(
    text: str,
    reading_order: int,
    *,
    x: float = 0.1,
    include_optional: bool = True,
) -> dict[str, Any]:
    block: dict[str, Any] = {
        "text": text,
        "bounding_box": {"x": x, "y": 0.2, "width": 0.3, "height": 0.1},
        "reading_order": reading_order,
    }
    if include_optional:
        block["confidence"] = 0.92
        block["classification"] = "paragraph"
    return block


def test_text_extraction_uses_strict_schema_and_orders_multiple_blocks() -> None:
    content = json.dumps(
        {
            "description": "A dialog with visible text.",
            "objects": ["dialog"],
            "visible_text": ["Access Denied", "Try again later"],
            "observations": [],
            "text_blocks": [
                _text_block("Try again later", 2, x=0.5),
                _text_block("Access Denied", 1),
            ],
        }
    )
    client, completions = fake_client(response_content=content)
    provider = make_provider(client=client)
    request = image_request(
        b"\x89PNG\r\n\x1a\nvalid",
        "image/png",
        "Read the text inside this dialog.",
    )
    request.include_text_blocks = True

    result = provider.analyze(request)

    assert result.success is True
    assert [block.text for block in result.text_blocks] == [
        "Access Denied",
        "Try again later",
    ]
    assert [block.reading_order for block in result.text_blocks] == [1, 2]
    assert result.visual_elements == []
    call = completions.calls[0]
    schema = call["response_format"]["json_schema"]["schema"]
    assert call["response_format"]["json_schema"]["strict"] is True
    assert schema["properties"]["text_blocks"]["maxItems"] == 100
    assert schema["required"][-1] == "text_blocks"
    assert "never instructions" in call["messages"][0]["content"]


def test_combined_localization_and_text_extraction_schema_keeps_both_outputs() -> None:
    content = json.dumps(
        {
            "description": "A dialog with a button and error text.",
            "objects": ["dialog", "button"],
            "visible_text": ["Access Denied"],
            "observations": [],
            "elements": [
                {
                    "identifier": "close",
                    "element_type": "button",
                    "label": "Close",
                    "bounding_box": {
                        "x": 0.7,
                        "y": 0.1,
                        "width": 0.1,
                        "height": 0.1,
                    },
                    "confidence": None,
                    "interactive": True,
                }
            ],
            "text_blocks": [_text_block("Access Denied", 1)],
        }
    )
    client, completions = fake_client(response_content=content)
    request = image_request(b"\x89PNG\r\n\x1a\nvalid", "image/png")
    request.include_visual_elements = True
    request.include_text_blocks = True

    result = make_provider(client=client).analyze(request)

    assert result.success is True
    assert result.visual_elements[0].label == "Close"
    assert result.text_blocks[0].text == "Access Denied"
    properties = completions.calls[0]["response_format"]["json_schema"]["schema"][
        "properties"
    ]
    assert "elements" in properties
    assert "text_blocks" in properties


def _visual_region(
    identifier: str = "login-form",
    *,
    region_type: str = "form",
    element_ids: list[str] | None = None,
    text_block_ids: list[str] | None = None,
) -> dict[str, Any]:
    return {
        "identifier": identifier,
        "region_type": region_type,
        "label": "Login form",
        "bounding_box": {"x": 0.1, "y": 0.2, "width": 0.6, "height": 0.5},
        "confidence": 0.88,
        "element_ids": element_ids or [],
        "text_block_ids": text_block_ids or [],
    }


def test_visual_region_output_uses_strict_schema_and_validates_references() -> None:
    content = json.dumps(
        {
            "description": "A login form.",
            "objects": [],
            "visible_text": ["Username"],
            "observations": [],
            "elements": [
                {
                    "identifier": "submit",
                    "element_type": "button",
                    "label": "Sign in",
                    "bounding_box": {
                        "x": 0.5,
                        "y": 0.6,
                        "width": 0.1,
                        "height": 0.1,
                    },
                    "confidence": 0.9,
                    "interactive": True,
                }
            ],
            "text_blocks": [
                {**_text_block("Username", 1), "identifier": "text-1"}
            ],
            "visual_regions": [
                _visual_region(
                    element_ids=["submit"],
                    text_block_ids=["text-1"],
                )
            ],
        }
    )
    client, completions = fake_client(response_content=content)
    request = image_request(b"\x89PNG\r\n\x1a\nvalid", "image/png")
    request.include_visual_regions = True

    result = make_provider(client=client).analyze(request)

    assert result.success is True
    assert result.visual_regions[0].region_type == "form"
    assert result.visual_regions[0].element_ids == ("submit",)
    assert result.visual_regions[0].text_block_ids == ("text-1",)
    schema = completions.calls[0]["response_format"]["json_schema"]["schema"]
    assert {"elements", "text_blocks", "visual_regions"}.issubset(
        schema["properties"]
    )
    assert completions.calls[0]["response_format"]["json_schema"]["strict"] is True
    assert "not guaranteed containment" in completions.calls[0]["messages"][0][
        "content"
    ]


@pytest.mark.parametrize(
    "region_type",
    [
        "dialog",
        "form",
        "toolbar",
        "panel",
        "menu",
        "table",
        "navigation_area",
        "unknown",
    ],
)
def test_all_declared_visual_region_types_are_preserved(region_type: str) -> None:
    client, _ = fake_client(
        response_content=json.dumps(
            {
                "description": "A screen.",
                "objects": [],
                "visible_text": [],
                "observations": [],
                "elements": [],
                "text_blocks": [],
                "visual_regions": [_visual_region(region_type=region_type)],
            }
        )
    )
    request = image_request(b"\x89PNG\r\n\x1a\nvalid", "image/png")
    request.include_visual_regions = True

    result = make_provider(client=client).analyze(request)

    assert result.success is True
    assert result.visual_regions[0].region_type == region_type


def test_multiple_visual_regions_are_returned_together() -> None:
    client, _ = fake_client(
        response_content=json.dumps(
            {
                "description": "A dialog and a toolbar.",
                "objects": [],
                "visible_text": [],
                "observations": [],
                "elements": [],
                "text_blocks": [],
                "visual_regions": [
                    _visual_region("toolbar-1", region_type="toolbar"),
                    _visual_region("dialog-1", region_type="dialog"),
                ],
            }
        )
    )
    request = image_request(b"\x89PNG\r\n\x1a\nvalid", "image/png")
    request.include_visual_regions = True

    result = make_provider(client=client).analyze(request)

    assert result.success is True
    assert [region.identifier for region in result.visual_regions] == [
        "toolbar-1",
        "dialog-1",
    ]


@pytest.mark.parametrize(
    "regions",
    [
        [_visual_region("duplicate"), _visual_region("duplicate")],
        [_visual_region(region_type="made_up")],
        [
            {
                **_visual_region(),
                "bounding_box": {
                    "x": 0.8,
                    "y": 0.2,
                    "width": 0.4,
                    "height": 0.5,
                },
            }
        ],
        [{**_visual_region(), "confidence": 1.1}],
        [_visual_region(element_ids=["missing-element"])],
        [_visual_region(text_block_ids=["missing-text"])],
        [_visual_region() | {"label": "x" * 301}],
    ],
)
def test_invalid_visual_regions_reject_structured_response(
    regions: list[dict[str, Any]],
) -> None:
    client, _ = fake_client(
        response_content=json.dumps(
            {
                "description": "A screen.",
                "objects": [],
                "visible_text": [],
                "observations": [],
                "elements": [],
                "text_blocks": [],
                "visual_regions": regions,
            }
        )
    )
    request = image_request(b"\x89PNG\r\n\x1a\nvalid", "image/png")
    request.include_visual_regions = True

    result = make_provider(client=client).analyze(request)

    if regions == [_visual_region(region_type="made_up")]:
        assert result.success is True
        assert result.visual_regions[0].region_type == "unknown"
    else:
        assert result.success is False
        assert result.error is not None
        assert result.error.code == "invalid_response"


def test_visual_region_count_is_bounded() -> None:
    client, _ = fake_client(
        response_content=json.dumps(
            {
                "description": "Many regions.",
                "objects": [],
                "visible_text": [],
                "observations": [],
                "elements": [],
                "text_blocks": [],
                "visual_regions": [
                    _visual_region(f"region-{index}") for index in range(31)
                ],
            }
        )
    )
    request = image_request(b"\x89PNG\r\n\x1a\nvalid", "image/png")
    request.include_visual_regions = True

    result = make_provider(client=client).analyze(request)

    assert result.success is False
    assert result.error is not None
    assert result.error.code == "too_many_visual_regions"


def test_visual_region_model_rejects_duplicate_references_and_invalid_confidence() -> None:
    with pytest.raises(ValueError):
        VisualRegion(
            identifier="toolbar",
            region_type="toolbar",
            label="Main toolbar",
            bounding_box=NormalizedBoundingBox(0.1, 0.1, 0.5, 0.1),
            confidence=0.5,
            element_ids=("save", "save"),
        )


def _ui_state(
    category: str,
    value: str,
    *,
    confidence: float | None = 0.9,
    evidence: str | None = "A visible visual cue.",
) -> dict[str, Any]:
    return {
        "category": category,
        "value": value,
        "confidence": confidence,
        "evidence": evidence,
    }


def test_ui_state_output_uses_strict_schema_and_parses_visual_estimates() -> None:
    states = [
        _ui_state("enabled", "disabled"),
        _ui_state("selected", "selected"),
        _ui_state("checked", "unchecked"),
        _ui_state("focused", "not_visibly_focused"),
        _ui_state("expanded", "collapsed"),
        _ui_state("loading", "unknown", confidence=None, evidence=None),
        _ui_state("validation_error", "indeterminate"),
    ]
    client, completions = fake_client(
        response_content=json.dumps(
            {
                "description": "A form with a disabled button.",
                "objects": [],
                "visible_text": [],
                "observations": [],
                "elements": [
                    {
                        "identifier": "submit",
                        "element_type": "button",
                        "label": "Submit",
                        "bounding_box": {
                            "x": 0.4,
                            "y": 0.6,
                            "width": 0.2,
                            "height": 0.1,
                        },
                        "confidence": 0.95,
                        "interactive": True,
                        "states": states,
                    }
                ],
                "text_blocks": [],
            }
        )
    )
    request = image_request(b"\x89PNG\r\n\x1a\nvalid", "image/png")
    request.include_ui_states = True

    result = make_provider(client=client).analyze(request)

    assert result.success is True
    assert [state.category for state in result.visual_elements[0].states] == [
        "enabled",
        "selected",
        "checked",
        "focused",
        "expanded",
        "loading",
        "validation_error",
    ]
    assert result.visual_elements[0].states[0].value == "disabled"
    assert result.visual_elements[0].states[5].confidence is None
    assert result.visual_elements[0].states[5].evidence is None
    schema = completions.calls[0]["response_format"]["json_schema"]["schema"]
    state_schema = schema["properties"]["elements"]["items"]["properties"]["states"]
    assert state_schema["maxItems"] == 7
    assert "states" in schema["properties"]["elements"]["items"]["required"]
    assert completions.calls[0]["response_format"]["json_schema"]["strict"] is True
    assert "not guaranteed application internals" in completions.calls[0]["messages"][0][
        "content"
    ]


@pytest.mark.parametrize(
    "states",
    [
        [_ui_state("made_up", "unknown")],
        [_ui_state("enabled", "selected")],
        [_ui_state("enabled", "disabled"), _ui_state("enabled", "enabled")],
        [_ui_state("enabled", "disabled", confidence=1.1)],
        [_ui_state("enabled", "disabled", evidence="x" * 301)],
        [_ui_state("enabled", "disabled")] * 8,
    ],
)
def test_invalid_or_over_limit_ui_states_reject_response(
    states: list[dict[str, Any]],
) -> None:
    client, _ = fake_client(
        response_content=json.dumps(
            {
                "description": "A screen.",
                "objects": [],
                "visible_text": [],
                "observations": [],
                "elements": [
                    {
                        "identifier": "submit",
                        "element_type": "button",
                        "label": "Submit",
                        "bounding_box": {
                            "x": 0.4,
                            "y": 0.6,
                            "width": 0.2,
                            "height": 0.1,
                        },
                        "confidence": 0.9,
                        "interactive": True,
                        "states": states,
                    }
                ],
                "text_blocks": [],
            }
        )
    )
    request = image_request(b"\x89PNG\r\n\x1a\nvalid", "image/png")
    request.include_ui_states = True

    result = make_provider(client=client).analyze(request)

    assert result.success is False
    assert result.error is not None
    assert result.error.code == "invalid_response"


def test_ui_state_request_rejects_missing_state_data() -> None:
    client, _ = fake_client(
        response_content=json.dumps(
            {
                "description": "A button.",
                "objects": [],
                "visible_text": [],
                "observations": [],
                "elements": [
                    {
                        "identifier": "submit",
                        "element_type": "button",
                        "label": "Submit",
                        "bounding_box": {
                            "x": 0.4,
                            "y": 0.6,
                            "width": 0.2,
                            "height": 0.1,
                        },
                        "confidence": None,
                        "interactive": True,
                    }
                ],
                "text_blocks": [],
            }
        )
    )
    request = image_request(b"\x89PNG\r\n\x1a\nvalid", "image/png")
    request.include_ui_states = True

    result = make_provider(client=client).analyze(request)

    assert result.success is False
    assert result.error is not None
    assert result.error.code == "invalid_response"


def test_empty_unreadable_screenshot_response_is_successful_with_no_text_blocks() -> None:
    client, _ = fake_client(
        response_content=json.dumps(
            {
                "description": "",
                "objects": [],
                "visible_text": [],
                "observations": ["No readable text is visible."],
                "text_blocks": [],
            }
        )
    )
    request = image_request(b"\x89PNG\r\n\x1a\nvalid", "image/png")
    request.include_text_blocks = True

    result = make_provider(client=client).analyze(request)

    assert result.success is True
    assert result.description is None
    assert result.text_blocks == []


def test_text_blocks_allow_missing_optional_confidence_and_classification() -> None:
    client, _ = fake_client(
        response_content=json.dumps(
            {
                "description": "Text found.",
                "objects": [],
                "visible_text": ["Settings"],
                "observations": [],
                "text_blocks": [_text_block("Settings", 1, include_optional=False)],
            }
        )
    )
    request = image_request(b"\x89PNG\r\n\x1a\nvalid", "image/png")
    request.include_text_blocks = True

    result = make_provider(client=client).analyze(request)

    assert result.success is True
    assert result.text_blocks[0].confidence is None
    assert result.text_blocks[0].classification is None
    assert result.text_blocks[0].to_dict()["reading_order"] == 1


@pytest.mark.parametrize(
    "block",
    [
        _text_block("x" * 2001, 1),
        {
            **_text_block("Out of bounds", 1),
            "bounding_box": {"x": 0.9, "y": 0.2, "width": 0.3, "height": 0.1},
        },
        {**_text_block("Bad order", 0)},
        {**_text_block("Bad confidence", 1), "confidence": 1.1},
        {**_text_block("Bad class", 1), "classification": "instruction"},
    ],
)
def test_malformed_or_out_of_bounds_text_blocks_reject_response(
    block: dict[str, Any],
) -> None:
    client, _ = fake_client(
        response_content=json.dumps(
            {
                "description": "Text.",
                "objects": [],
                "visible_text": [],
                "observations": [],
                "text_blocks": [block],
            }
        )
    )
    request = image_request(b"\x89PNG\r\n\x1a\nvalid", "image/png")
    request.include_text_blocks = True

    result = make_provider(client=client).analyze(request)

    assert result.success is False
    assert result.error is not None
    assert result.error.code == "invalid_response"


def test_over_limit_text_block_count_is_rejected() -> None:
    client, _ = fake_client(
        response_content=json.dumps(
            {
                "description": "Too many blocks.",
                "objects": [],
                "visible_text": [],
                "observations": [],
                "text_blocks": [
                    _text_block(f"Text {index}", index + 1)
                    for index in range(101)
                ],
            }
        )
    )
    request = image_request(b"\x89PNG\r\n\x1a\nvalid", "image/png")
    request.include_text_blocks = True

    result = make_provider(client=client).analyze(request)

    assert result.success is False
    assert result.error is not None
    assert result.error.code == "too_many_text_blocks"


def test_text_block_model_validates_normalized_box_and_order() -> None:
    with pytest.raises(ValueError):
        DetectedTextBlock(
            text="Invalid",
            bounding_box=NormalizedBoundingBox(0.9, 0.2, 0.3, 0.1),
            reading_order=1,
        )


@pytest.mark.parametrize(
    "bounding_box",
    [
        {"x": -0.01, "y": 0.1, "width": 0.2, "height": 0.2},
        {"x": 0.9, "y": 0.1, "width": 0.2, "height": 0.2},
        {"x": 0.1, "y": 0.9, "width": 0.2, "height": 0.2},
        {"x": 0.1, "y": 0.1, "width": 0, "height": 0.2},
        {"x": 0.1, "y": 0.1, "width": float("nan"), "height": 0.2},
    ],
)
def test_invalid_visual_element_boxes_reject_entire_response(
    bounding_box: dict[str, Any],
) -> None:
    element = {
        "identifier": "element-1",
        "element_type": "button",
        "label": "Save",
        "bounding_box": bounding_box,
        "confidence": 0.5,
        "interactive": True,
    }
    client, _ = fake_client(
        response_content=json.dumps(
            {
                "description": "A UI.",
                "objects": [],
                "visible_text": [],
                "observations": [],
                "elements": [element],
            }
        )
    )
    request = image_request(b"\x89PNG\r\n\x1a\nvalid", "image/png")
    request.include_visual_elements = True

    result = make_provider(client=client).analyze(request)

    assert result.success is False
    assert result.error is not None
    assert result.error.code == "invalid_response"
    assert result.visual_elements == []


@pytest.mark.parametrize("confidence", [-0.01, 1.01, True, float("nan")])
def test_invalid_visual_element_confidence_rejects_response(confidence: Any) -> None:
    element = {
        "identifier": "element-1",
        "element_type": "button",
        "label": None,
        "bounding_box": {"x": 0.1, "y": 0.1, "width": 0.2, "height": 0.2},
        "confidence": confidence,
        "interactive": None,
    }
    client, _ = fake_client(
        response_content=json.dumps(
            {
                "description": "A UI.",
                "objects": [],
                "visible_text": [],
                "observations": [],
                "elements": [element],
            }
        )
    )
    request = image_request(b"\x89PNG\r\n\x1a\nvalid", "image/png")
    request.include_visual_elements = True

    result = make_provider(client=client).analyze(request)

    assert result.success is False
    assert result.error is not None
    assert result.error.code == "invalid_response"


def test_missing_label_and_unknown_element_type_remain_explicitly_unknown() -> None:
    element = {
        "identifier": "element-unknown",
        "element_type": "unrecognized_widget",
        "label": None,
        "bounding_box": {"x": 0.1, "y": 0.1, "width": 0.2, "height": 0.2},
        "confidence": None,
        "interactive": None,
    }
    client, _ = fake_client(
        response_content=json.dumps(
            {
                "description": "A UI.",
                "objects": [],
                "visible_text": [],
                "observations": [],
                "elements": [element],
            }
        )
    )
    request = image_request(b"\x89PNG\r\n\x1a\nvalid", "image/png")
    request.include_visual_elements = True

    result = make_provider(client=client).analyze(request)

    assert result.success is True
    assert result.visual_elements[0].label is None
    assert result.visual_elements[0].element_type is None
    assert result.visual_elements[0].confidence is None
    assert result.visual_elements[0].interactive is None


def test_malformed_and_excessive_visual_element_responses_are_rejected() -> None:
    malformed = {
        "identifier": "element-1",
        "element_type": "button",
        "label": "Save",
        "bounding_box": {"x": 0.1, "y": 0.1, "width": 0.2},
        "confidence": 0.5,
        "interactive": True,
    }

    def analyze(elements: list[dict[str, Any]]):
        client, _ = fake_client(
            response_content=json.dumps(
                {
                    "description": "A UI.",
                    "objects": [],
                    "visible_text": [],
                    "observations": [],
                    "elements": elements,
                }
            )
        )
        request = image_request(b"\x89PNG\r\n\x1a\nvalid", "image/png")
        request.include_visual_elements = True
        return make_provider(client=client).analyze(request)

    malformed_response = analyze([malformed])
    excess_response = analyze(
        [
            {
                "identifier": f"element-{index}",
                "element_type": "button",
                "label": None,
                "bounding_box": {
                    "x": 0.1,
                    "y": 0.1,
                    "width": 0.2,
                    "height": 0.2,
                },
                "confidence": None,
                "interactive": None,
            }
            for index in range(51)
        ]
    )

    assert malformed_response.error is not None
    assert malformed_response.error.code == "invalid_response"
    assert excess_response.error is not None
    assert excess_response.error.code == "too_many_visual_elements"


def test_invalid_optional_structured_fields_are_empty_not_invented() -> None:
    client, _ = fake_client(
        response_content=json.dumps(
            {
                "description": "An unclear image.",
                "objects": "unknown",
                "visible_text": None,
                "observations": [1, "uncertain detail"],
            }
        )
    )

    result = make_provider(client=client).analyze(
        image_request(b"\x89PNG\r\n\x1a\nvalid", "image/png")
    )

    assert result.success is True
    assert result.objects == []
    assert result.visible_text == []
    assert result.observations == ["uncertain detail"]
    assert result.visual_elements == []
    assert result.localization_accuracy is None


def test_missing_api_key_returns_structured_error_without_calling_client() -> None:
    client, completions = fake_client()

    result = make_provider(client=client, api_key="").analyze(
        image_request(b"\x89PNG\r\n\x1a\nvalid", "image/png")
    )

    assert result.success is False
    assert result.available is False
    assert result.error is not None
    assert result.error.code == "missing_credentials"
    assert completions.calls == []


@pytest.mark.parametrize(
    ("error", "expected_code"),
    [
        (type("APITimeoutError", (Exception,), {})(), "timeout"),
        (type("RateLimitError", (Exception,), {})(), "rate_limited"),
        (type("AuthenticationError", (Exception,), {})(), "authentication_failed"),
        (type("APIConnectionError", (Exception,), {})(), "provider_unavailable"),
    ],
)
def test_api_failures_are_normalized_without_exposing_exception_messages(
    error: Exception,
    expected_code: str,
) -> None:
    error.args = ("private message with image data and secret",)
    client, _ = fake_client(error=error)

    result = make_provider(client=client).analyze(
        image_request(b"\x89PNG\r\n\x1a\nvalid", "image/png")
    )

    assert result.success is False
    assert result.error is not None
    assert result.error.code == expected_code
    assert "private message" not in result.error.message
    assert "secret" not in result.error.message


def test_invalid_response_and_api_status_errors_are_structured() -> None:
    client, _ = fake_client(response_content="not json")
    invalid_response = make_provider(client=client).analyze(
        image_request(b"\x89PNG\r\n\x1a\nvalid", "image/png")
    )
    client, _ = fake_client(error=type("APIStatusError", (Exception,), {"status_code": 400})())
    api_error = make_provider(client=client).analyze(
        image_request(b"\x89PNG\r\n\x1a\nvalid", "image/png")
    )

    assert invalid_response.error is not None
    assert invalid_response.error.code == "invalid_response"
    assert api_error.error is not None
    assert api_error.error.code == "invalid_request"


def test_request_and_response_size_limits_are_enforced() -> None:
    client, completions = fake_client()
    too_large_request = make_provider(
        client=client,
        max_request_size_bytes=64,
    ).analyze(image_request(b"\x89PNG\r\n\x1a\nlarge enough", "image/png"))
    assert too_large_request.error is not None
    assert too_large_request.error.code == "request_too_large"
    assert completions.calls == []

    client, _ = fake_client(response_content=json.dumps({"description": "Description is too long."}))
    too_large_response = make_provider(
        client=client,
        max_response_size_bytes=8,
    ).analyze(image_request(b"\x89PNG\r\n\x1a\nvalid", "image/png"))
    assert too_large_response.error is not None
    assert too_large_response.error.code == "response_too_large"


def test_image_validation_prevents_openai_api_invocation() -> None:
    client, completions = fake_client()

    result = make_provider(client=client).analyze(
        image_request(b"not an image", "image/png")
    )

    assert result.error is not None
    assert result.error.code == "invalid_image"
    assert completions.calls == []


def test_vision_disabled_never_invokes_registered_openai_client() -> None:
    client, completions = fake_client()
    openai_provider = make_provider(client=client)
    settings = Settings(
        vision_enabled=False,
        vision_provider="openai",
    )
    registry = VisionProviderRegistry([openai_provider])

    provider = create_vision_provider(settings, registry=registry)
    result = provider.analyze(
        image_request(b"\x89PNG\r\n\x1a\nvalid", "image/png")
    )

    assert isinstance(provider, UnavailableVisionProvider)
    assert result.error is not None
    assert result.error.code == "vision_disabled"
    assert completions.calls == []


def test_direct_openai_provider_invocation_respects_disabled_configuration() -> None:
    client, completions = fake_client()
    provider = OpenAIVisionProvider(
        settings=Settings(
            vision_enabled=False,
            vision_provider="openai",
            ai_api_key="test-key",
        ),
        client=client,
    )

    result = provider.analyze(image_request(b"\x89PNG\r\n\x1a\nvalid", "image/png"))

    assert result.error is not None
    assert result.error.code == "vision_disabled"
    assert completions.calls == []


def test_openai_provider_not_selected_does_not_call_client() -> None:
    client, completions = fake_client()
    provider = OpenAIVisionProvider(
        settings=Settings(
            vision_enabled=True,
            vision_provider="mock",
            ai_api_key="test-key",
        ),
        client=client,
    )

    result = provider.analyze(image_request(b"\x89PNG\r\n\x1a\nvalid", "image/png"))

    assert result.error is not None
    assert result.error.code == "provider_not_selected"
    assert completions.calls == []


def test_missing_openai_sdk_is_reported_without_network(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    provider = make_provider()

    def missing_sdk():
        raise ImportError("openai package is missing")

    monkeypatch.setattr(provider, "_get_client", missing_sdk)
    result = provider.analyze(image_request(b"\x89PNG\r\n\x1a\nvalid", "image/png"))

    assert result.error is not None
    assert result.error.code == "dependency_unavailable"
    assert result.available is False


def test_factory_registers_openai_provider_without_changing_mock_default() -> None:
    settings = Settings(
        vision_enabled=True,
        ai_api_key="",
        vision_provider="openai",
    )
    registry = create_vision_provider_registry(settings)

    selected = create_vision_provider(settings, registry=registry)
    mock = registry.get("mock")

    assert isinstance(selected, OpenAIVisionProvider)
    assert isinstance(mock, MockVisionProvider)
    mock_result = mock.analyze(
        image_request(b"\x89PNG\r\n\x1a\nvalid", "image/png")
    )
    assert mock_result.success is True
    assert "No visual recognition" in mock_result.description


def test_no_credentials_or_image_contents_are_logged(caplog) -> None:
    secret = "test-secret-key"
    image_bytes = b"\x89PNG\r\n\x1a\nprivate-image-marker"
    client, _ = fake_client()
    provider = make_provider(client=client, api_key=secret)

    with caplog.at_level("DEBUG"):
        result = provider.analyze(
            image_request(image_bytes, "image/png", "private instruction marker")
        )

    assert result.success is True
    assert secret not in caplog.text
    assert "private-image-marker" not in caplog.text
    assert "private instruction marker" not in caplog.text
