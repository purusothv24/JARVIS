from __future__ import annotations

from typing import Any, Dict, Optional

from app.computer.models import ComputerControlResult, Screenshot
from app.computer.providers import ComputerControlProvider
from app.config.settings import Settings
from app.core.permissions import PermissionLevel
from app.core.tooling import BaseTool, ToolResult
from app.tool_execution_context import (
    is_task_executor_cancelled,
    is_task_executor_invocation,
)

from .models import (
    ImageAnalysisRequest,
    ImageAnalysisResponse,
    MAX_TEXT_BLOCKS,
    MAX_VISUAL_ELEMENTS,
    MAX_VISUAL_REGIONS,
    DetectedTextBlock,
    NormalizedBoundingBox,
    VisualElement,
    VisualElementState,
    VisualRegion,
    VISUAL_REGION_TYPES,
    VisionError,
)
from .providers import VisionProvider


class ScreenshotVisionAnalysisTool(BaseTool):
    permission_level = PermissionLevel.HIGH_RISK
    parameters = {
        "instruction": "string",
        "include_visual_elements": "boolean",
        "include_text_blocks": "boolean",
        "include_visual_regions": "boolean",
        "include_ui_states": "boolean",
        "compare_previous": "boolean",
    }
    surface_task_result_message = True
    surface_task_result_data = True

    def __init__(
        self,
        computer_provider: ComputerControlProvider,
        vision_provider: VisionProvider,
        settings: Settings,
    ) -> None:
        super().__init__(
            "computer_screen_analysis",
            "Capture and analyze the desktop after explicit confirmation.",
        )
        self.computer_provider = computer_provider
        self.vision_provider = vision_provider
        self.settings = settings

    def bind_confirmation_arguments(self, arguments: Dict[str, Any]) -> Dict[str, Any]:
        allowed_arguments = {
            "instruction",
            "include_visual_elements",
            "include_text_blocks",
            "include_visual_regions",
            "include_ui_states",
            "compare_previous",
        }
        if (
            "instruction" not in arguments
            or not set(arguments).issubset(allowed_arguments)
        ):
            raise ValueError("Screen analysis arguments are invalid.")
        instruction = arguments.get("instruction")
        if not isinstance(instruction, str) or not instruction.strip():
            raise ValueError("A screen-analysis instruction is required.")
        if len(instruction) > self.vision_provider.max_instruction_length:
            raise ValueError("The screen-analysis instruction exceeds the configured limit.")
        include_visual_elements = arguments.get("include_visual_elements", False)
        if not isinstance(include_visual_elements, bool):
            raise ValueError("Visual-element localization must be a boolean.")
        include_text_blocks = arguments.get("include_text_blocks", False)
        if not isinstance(include_text_blocks, bool):
            raise ValueError("Text-extraction option must be a boolean.")
        include_visual_regions = arguments.get("include_visual_regions", False)
        if not isinstance(include_visual_regions, bool):
            raise ValueError("Visual-region detection option must be a boolean.")
        if include_visual_regions:
            include_visual_elements = True
            include_text_blocks = True
        include_ui_states = arguments.get("include_ui_states", False)
        if not isinstance(include_ui_states, bool):
            raise ValueError("UI-state recognition option must be a boolean.")
        if include_ui_states:
            include_visual_elements = True
        compare_previous = arguments.get("compare_previous", False)
        if not isinstance(compare_previous, bool):
            raise ValueError("Snapshot-comparison option must be a boolean.")
        return {
            "instruction": instruction,
            "include_visual_elements": include_visual_elements,
            "include_text_blocks": include_text_blocks,
            "include_visual_regions": include_visual_regions,
            "include_ui_states": include_ui_states,
            "compare_previous": compare_previous,
            "_authorization_snapshot": self._authorization_snapshot(),
        }

    def _authorization_snapshot(self) -> Dict[str, Any]:
        status = self.vision_provider.get_status()
        return {
            "computer_provider": self.computer_provider.name,
            "computer_provider_instance": id(self.computer_provider),
            "computer_control_enabled": self.settings.computer_control_enabled is True,
            "computer_provider_enabled": (
                getattr(self.computer_provider, "enabled", False) is True
            ),
            "computer_provider_selected": (
                self.settings.computer_control_provider.strip().lower() == "windows"
            ),
            "windows_inspection_enabled": (
                self.settings.computer_windows_inspection_enabled is True
            ),
            "screenshot_enabled": (
                self.settings.computer_control_screenshot_enabled is True
                and getattr(self.computer_provider, "screenshot_enabled", False) is True
            ),
            "vision_provider": self.vision_provider.name,
            "vision_provider_instance": id(self.vision_provider),
            "vision_model": getattr(self.vision_provider, "model", None),
            "configured_vision_model": self.settings.vision_model,
            "vision_enabled": self.settings.vision_enabled is True,
            "vision_provider_selected": (
                self.settings.vision_provider.strip().lower()
                == self.vision_provider.name
            ),
            "vision_provider_available": status.get("available") is True,
        }

    def validate(self, arguments: Dict[str, Any]) -> bool:
        if set(arguments) != {
            "instruction",
            "include_visual_elements",
            "include_text_blocks",
            "include_visual_regions",
            "include_ui_states",
            "compare_previous",
            "_authorization_snapshot",
        }:
            return False
        instruction = arguments.get("instruction")
        if (
            not isinstance(instruction, str)
            or not instruction.strip()
            or len(instruction) > self.vision_provider.max_instruction_length
            or not isinstance(arguments.get("include_visual_elements"), bool)
            or not isinstance(arguments.get("include_text_blocks"), bool)
            or not isinstance(arguments.get("include_visual_regions"), bool)
            or not isinstance(arguments.get("include_ui_states"), bool)
            or not isinstance(arguments.get("compare_previous"), bool)
        ):
            return False
        return arguments.get("_authorization_snapshot") == self._authorization_snapshot()

    def _configuration_error(self) -> Optional[tuple[str, str]]:
        if self.settings.computer_control_enabled is not True:
            return "computer_control_disabled", "Computer control is disabled by configuration."
        if self.settings.computer_control_provider.strip().lower() != "windows":
            return "windows_provider_not_selected", "Windows screenshot capture is not selected."
        if self.computer_provider.name != "windows":
            return "windows_provider_unavailable", "The configured Windows screenshot provider is unavailable."
        if self.settings.computer_windows_inspection_enabled is not True:
            return "windows_inspection_disabled", "Windows desktop inspection is disabled by configuration."
        if (
            self.settings.computer_control_screenshot_enabled is not True
            or getattr(self.computer_provider, "screenshot_enabled", False) is not True
        ):
            return "screenshot_disabled", "Screenshot capture is disabled by configuration."
        if self.settings.vision_enabled is not True:
            return "vision_disabled", "Vision analysis is disabled by configuration."
        if (
            self.settings.vision_provider.strip().lower()
            != self.vision_provider.name
        ):
            return "provider_not_selected", "The configured vision provider is not selected."

        status = self.vision_provider.get_status()
        if status.get("available") is not True:
            reason = status.get("reason")
            code = reason if isinstance(reason, str) and reason else "provider_unavailable"
            messages = {
                "missing_credentials": "Vision provider credentials are not configured.",
                "dependency_unavailable": "The configured vision provider dependency is unavailable.",
                "unsupported_provider": "The configured vision provider is unsupported.",
                "invalid_model": "A valid vision model is not configured.",
            }
            return code, messages.get(code, "The configured vision provider is unavailable.")
        return None

    def _capture_preflight(self) -> Optional[tuple[str, str]]:
        configuration_error = self._configuration_error()
        if configuration_error is not None:
            return configuration_error
        validation = self.computer_provider.validate_screenshot_capture()
        if not isinstance(validation, ComputerControlResult):
            return "invalid_capture_provider", "The screenshot provider returned an invalid validation result."
        if not validation.success:
            error = validation.error
            return (
                error.code if error is not None else "capture_unavailable",
                error.message if error is not None else "Screenshot capture is unavailable.",
            )
        return None

    def confirmation_preview(self, arguments: Dict[str, Any]) -> str:
        if not self.validate(arguments):
            raise ValueError("Cannot confirm a changed or invalid screen-analysis operation.")
        preflight_error = self._capture_preflight()
        if preflight_error is not None:
            raise ValueError(preflight_error[1])

        provider_name = self.vision_provider.name
        model = getattr(self.vision_provider, "model", None)
        model_label = model if isinstance(model, str) and model else "not specified"
        if provider_name == "mock":
            transmission = (
                f"The image will be supplied to the local mock vision provider "
                f"'{provider_name}' (model: {model_label}); it will not be sent externally."
            )
        else:
            transmission = (
                f"The image will be sent to the configured external vision provider "
                f"'{provider_name}' (model: {model_label})."
            )
        retention_note = (
            "JARVIS itself will not intentionally persist the image."
            if provider_name == "mock"
            else (
                "JARVIS itself will not intentionally persist the image; the external "
                "provider's retention is subject to its own policy."
            )
        )
        return (
            "JARVIS will capture the current desktop. "
            f"{transmission} "
            f"Purpose: {' '.join(arguments['instruction'].split())} "
            f"{retention_note} "
            "Do you approve this capture and analysis?"
        )

    def execute(self, **kwargs: Any) -> ToolResult:
        if not is_task_executor_invocation():
            return ToolResult(
                success=False,
                message="Screen analysis must run through TaskExecutor.",
                error="TASK_EXECUTOR_REQUIRED",
            )
        if not self.validate(kwargs):
            return ToolResult(
                success=False,
                message="Screen-analysis authorization is invalid or has changed.",
                error="CONFIRMATION_OPERATION_CHANGED",
            )
        if is_task_executor_cancelled():
            return self._failure("CANCELLED", "Screen analysis was cancelled before capture.")
        preflight_error = self._capture_preflight()
        if preflight_error is not None:
            return self._failure(*preflight_error)

        try:
            capture_result = self.computer_provider.capture_screenshot()
        except (ImportError, OSError, AttributeError, RuntimeError, TypeError, ValueError):
            return self._failure(
                "screenshot_capture_failed",
                "The Windows provider failed to capture the desktop.",
            )
        screenshot = getattr(capture_result, "data", None)
        image_request: Optional[ImageAnalysisRequest] = None
        image_data: Optional[bytes] = None
        try:
            if (
                not isinstance(capture_result, ComputerControlResult)
                or not capture_result.success
            ):
                error = getattr(capture_result, "error", None)
                return self._failure(
                    getattr(error, "code", None) or "screenshot_capture_failed",
                    getattr(error, "message", None) or "Screenshot capture failed.",
                )
            if (
                not isinstance(screenshot, Screenshot)
                or screenshot.is_mock
                or not isinstance(screenshot.image_data, bytes)
                or not screenshot.image_data
            ):
                return self._failure(
                    "invalid_screenshot",
                    "The Windows provider did not return a valid in-memory screenshot.",
                )
            image_data = screenshot.image_data
            image_request = ImageAnalysisRequest(
                image_data=image_data,
                mime_type="image/png",
                instruction=kwargs["instruction"],
                include_visual_elements=kwargs["include_visual_elements"],
                include_text_blocks=kwargs["include_text_blocks"],
                include_visual_regions=kwargs["include_visual_regions"],
                include_ui_states=kwargs["include_ui_states"],
            )
            validation_error = self.vision_provider.validate_request(image_request)
            if validation_error is not None:
                return self._failure(validation_error.code, validation_error.message)

            if is_task_executor_cancelled():
                return self._failure(
                    "TIMEOUT",
                    "Screen analysis timed out before image transmission.",
                )
            if kwargs.get("_authorization_snapshot") != self._authorization_snapshot():
                return self._failure(
                    "CONFIRMATION_OPERATION_CHANGED",
                    "The provider or capture configuration changed after approval.",
                )
            preflight_error = self._capture_preflight()
            if preflight_error is not None:
                return self._failure(*preflight_error)

            response = self.vision_provider.analyze(image_request)
            return self._response_result(
                response,
                localization_requested=kwargs["include_visual_elements"],
                text_extraction_requested=kwargs["include_text_blocks"],
                region_detection_requested=kwargs["include_visual_regions"],
                ui_state_requested=kwargs["include_ui_states"],
                comparison_requested=kwargs["compare_previous"],
                image_width=screenshot.width,
                image_height=screenshot.height,
            )
        except (TimeoutError, OSError, RuntimeError, TypeError, ValueError):
            return self._failure(
                "vision_analysis_failed",
                "The configured vision provider failed to analyze the screenshot.",
            )
        finally:
            if image_request is not None:
                image_request.image_data = b""
            if isinstance(screenshot, Screenshot):
                object.__setattr__(screenshot, "image_data", None)
            if isinstance(capture_result, ComputerControlResult):
                capture_result.data = None
            image_data = b""

    def _failure(self, code: str, message: str) -> ToolResult:
        status = (
            "unavailable"
            if code in {
                "vision_disabled",
                "provider_not_selected",
                "missing_credentials",
                "dependency_unavailable",
                "provider_unavailable",
                "screenshot_disabled",
                "computer_control_disabled",
            }
            else "failed"
        )
        return ToolResult(
            success=False,
            message=message,
            data={
                "vision_response": ImageAnalysisResponse(
                    provider=self.vision_provider.name,
                    success=False,
                    available=status != "unavailable",
                    status=status,
                    model=getattr(self.vision_provider, "model", None),
                    error=VisionError(code=code, message=message),
                ).to_dict()
            },
            error=code,
        )

    def _response_result(
        self,
        response: ImageAnalysisResponse,
        *,
        localization_requested: bool = False,
        text_extraction_requested: bool = False,
        region_detection_requested: bool = False,
        ui_state_requested: bool = False,
        comparison_requested: bool = False,
        image_width: Optional[int] = None,
        image_height: Optional[int] = None,
    ) -> ToolResult:
        if not isinstance(response, ImageAnalysisResponse):
            return self._failure(
                "invalid_response",
                "The configured vision provider returned an invalid response.",
            )
        if (
            not isinstance(response.visual_elements, list)
            or len(response.visual_elements) > MAX_VISUAL_ELEMENTS
        ):
            return self._failure(
                "invalid_response",
                "The vision provider returned an invalid visual-element collection.",
            )
        if (
            not isinstance(response.text_blocks, list)
            or len(response.text_blocks) > MAX_TEXT_BLOCKS
        ):
            return self._failure(
                "invalid_response",
                "The vision provider returned an invalid text-block collection.",
            )
        if (
            not isinstance(response.visual_regions, list)
            or len(response.visual_regions) > MAX_VISUAL_REGIONS
        ):
            return self._failure(
                "invalid_response",
                "The vision provider returned an invalid visual-region collection.",
            )
        try:
            validated_elements = [
                self._validate_visual_element(element)
                for element in response.visual_elements
            ]
            if len({element.identifier for element in validated_elements}) != len(
                validated_elements
            ):
                raise ValueError("Visual-element identifiers must be unique.")
        except (TypeError, ValueError, AttributeError):
            return self._failure(
                "invalid_response",
                "The vision provider returned invalid visual-element data.",
            )
        try:
            validated_text_blocks = [
                self._validate_text_block(block) for block in response.text_blocks
            ]
            if len({block.reading_order for block in validated_text_blocks}) != len(
                validated_text_blocks
            ):
                raise ValueError("Reading-order positions must be unique.")
            if region_detection_requested and len(
                {block.identifier for block in validated_text_blocks}
            ) != len(validated_text_blocks):
                raise ValueError("Text-block identifiers must be unique.")
            if region_detection_requested and any(
                block.identifier is None for block in validated_text_blocks
            ):
                raise ValueError("Visual regions require identified text blocks.")
            validated_text_blocks.sort(key=lambda block: block.reading_order)
        except (TypeError, ValueError, AttributeError):
            return self._failure(
                "invalid_response",
                "The vision provider returned invalid text-block data.",
            )
        try:
            validated_regions = (
                [
                    self._validate_visual_region(region)
                    for region in response.visual_regions
                ]
                if region_detection_requested
                else []
            )
            if len({region.identifier for region in validated_regions}) != len(
                validated_regions
            ):
                raise ValueError("Visual-region identifiers must be unique.")
            element_ids = {element.identifier for element in validated_elements}
            text_ids = {block.identifier for block in validated_text_blocks}
            if any(
                not set(region.element_ids).issubset(element_ids)
                or not set(region.text_block_ids).issubset(text_ids)
                for region in validated_regions
            ):
                raise ValueError("Visual-region references must resolve.")
        except (TypeError, ValueError, AttributeError):
            return self._failure(
                "invalid_response",
                "The vision provider returned invalid visual-region data.",
            )

        if response.success:
            details = [response.description or "Image analysis completed."]
            if response.objects:
                details.append("Identified elements: " + ", ".join(response.objects) + ".")
            if response.visible_text:
                details.append("Visible text: " + " | ".join(response.visible_text) + ".")
            if response.observations:
                details.append("Observations: " + " ".join(response.observations))
            if validated_elements:
                details.append(
                    "Approximate visual locations relative to the original image "
                    "(not precise desktop coordinates): "
                    + "; ".join(
                        (
                            f"{element.label or element.element_type or 'Unknown element'} "
                            f"[{element.identifier}] at "
                            f"x={element.bounding_box.x:.3f}, "
                            f"y={element.bounding_box.y:.3f}, "
                            f"width={element.bounding_box.width:.3f}, "
                            f"height={element.bounding_box.height:.3f}"
                        )
                        for element in validated_elements
                    )
                    + "."
                )
            message = " ".join(details)
        else:
            message = (
                response.error.message
                if response.error is not None
                else "The vision provider could not analyze the screenshot."
            )
        structured_response = response.to_dict()
        structured_response["visual_elements"] = [
            element.to_dict() for element in validated_elements
        ]
        structured_response["text_blocks"] = [
            block.to_dict() for block in validated_text_blocks
        ]
        structured_response["visual_regions"] = [
            region.to_dict() for region in validated_regions
        ]
        structured_response["localization_requested"] = localization_requested
        structured_response["text_extraction_requested"] = text_extraction_requested
        structured_response["region_detection_requested"] = (
            region_detection_requested
        )
        structured_response["ui_state_requested"] = ui_state_requested
        structured_response["comparison_requested"] = comparison_requested
        if (
            (
                localization_requested
                or text_extraction_requested
                or ui_state_requested
            )
            and isinstance(image_width, int)
            and not isinstance(image_width, bool)
            and image_width > 0
            and isinstance(image_height, int)
            and not isinstance(image_height, bool)
            and image_height > 0
        ):
            structured_response["image_dimensions"] = {
                "width": image_width,
                "height": image_height,
            }
        request_id = response.metadata.get("request_id")
        structured_response["metadata"] = (
            {"request_id": request_id[:200]}
            if isinstance(request_id, str)
            else {}
        )
        return ToolResult(
            success=response.success,
            message=message,
            data={"vision_response": structured_response},
            error=response.error.code if response.error is not None else None,
        )

    @staticmethod
    def _validate_text_block(block: DetectedTextBlock) -> DetectedTextBlock:
        if not isinstance(block, DetectedTextBlock):
            raise TypeError("Detected text block has an invalid type.")
        box = block.bounding_box
        return DetectedTextBlock(
            text=block.text,
            bounding_box=NormalizedBoundingBox(
                x=box.x,
                y=box.y,
                width=box.width,
                height=box.height,
            ),
            reading_order=block.reading_order,
            confidence=block.confidence,
            classification=block.classification,
            identifier=block.identifier,
        )

    @staticmethod
    def _validate_visual_element(element: VisualElement) -> VisualElement:
        if not isinstance(element, VisualElement):
            raise TypeError("Visual element has an invalid type.")
        box = element.bounding_box
        if not isinstance(box, NormalizedBoundingBox):
            raise TypeError("Bounding box has an invalid type.")
        return VisualElement(
            identifier=element.identifier,
            element_type=element.element_type,
            label=element.label,
            bounding_box=NormalizedBoundingBox(
                x=box.x,
                y=box.y,
                width=box.width,
                height=box.height,
            ),
            confidence=element.confidence,
            interactive=element.interactive,
            states=tuple(
                VisualElementState(
                    category=state.category,
                    value=state.value,
                    confidence=state.confidence,
                    evidence=state.evidence,
                )
                for state in element.states
            ),
        )

    @staticmethod
    def _validate_visual_region(region: VisualRegion) -> VisualRegion:
        if not isinstance(region, VisualRegion):
            raise TypeError("Visual region has an invalid type.")
        box = region.bounding_box
        if not isinstance(box, NormalizedBoundingBox):
            raise TypeError("Bounding box has an invalid type.")
        region_type = (
            region.region_type
            if isinstance(region.region_type, str)
            and region.region_type in VISUAL_REGION_TYPES
            else "unknown"
        )
        return VisualRegion(
            identifier=region.identifier,
            region_type=region_type,
            label=region.label,
            bounding_box=NormalizedBoundingBox(
                x=box.x,
                y=box.y,
                width=box.width,
                height=box.height,
            ),
            confidence=region.confidence,
            element_ids=tuple(region.element_ids),
            text_block_ids=tuple(region.text_block_ids),
        )
