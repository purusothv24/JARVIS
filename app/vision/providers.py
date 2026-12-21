from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, Optional

from .models import ImageAnalysisRequest, ImageAnalysisResponse, VisionError


_SUPPORTED_IMAGE_SIGNATURES = {
    "image/png": lambda data: data.startswith(b"\x89PNG\r\n\x1a\n"),
    "image/jpeg": lambda data: data.startswith(b"\xff\xd8\xff"),
    "image/webp": lambda data: (
        len(data) >= 12 and data.startswith(b"RIFF") and data[8:12] == b"WEBP"
    ),
}


class VisionProvider(ABC):
    """Validated, in-memory image analysis provider contract."""

    name = "vision_provider"

    def __init__(
        self,
        name: Optional[str] = None,
        *,
        max_image_size_bytes: int = 10 * 1024 * 1024,
        max_instruction_length: int = 2000,
    ) -> None:
        if name:
            self.name = name
        if (
            isinstance(max_image_size_bytes, bool)
            or not isinstance(max_image_size_bytes, int)
            or max_image_size_bytes < 1
        ):
            raise ValueError("Maximum image size must be a positive integer.")
        if (
            isinstance(max_instruction_length, bool)
            or not isinstance(max_instruction_length, int)
            or max_instruction_length < 1
        ):
            raise ValueError("Maximum instruction length must be a positive integer.")
        self.max_image_size_bytes = max_image_size_bytes
        self.max_instruction_length = max_instruction_length

    def analyze(self, request: ImageAnalysisRequest) -> ImageAnalysisResponse:
        validation_error = self.validate_request(request)
        if validation_error is not None:
            return self._error_response(
                validation_error.code,
                validation_error.message,
                available=True,
                status="invalid_request",
            )
        return self._analyze(request)

    def validate_request(self, request: ImageAnalysisRequest) -> Optional[VisionError]:
        validation_error = self._validate_request(request)
        if validation_error is None:
            return None
        return VisionError(code=validation_error[0], message=validation_error[1])

    @abstractmethod
    def _analyze(self, _request: ImageAnalysisRequest) -> ImageAnalysisResponse:
        raise NotImplementedError

    def _validate_request(
        self,
        request: ImageAnalysisRequest,
    ) -> Optional[tuple[str, str]]:
        if not isinstance(request, ImageAnalysisRequest):
            return "invalid_request", "An image-analysis request is required."
        image_data = request.image_data
        if not isinstance(image_data, bytes) or not image_data:
            return "invalid_image", "Image data must be non-empty bytes."
        if len(image_data) > self.max_image_size_bytes:
            return "image_too_large", "Image data exceeds the configured size limit."
        if not isinstance(request.mime_type, str):
            return "unsupported_mime_type", "Image MIME type must be a supported string."
        mime_type = request.mime_type.strip().lower()
        signature_check = _SUPPORTED_IMAGE_SIGNATURES.get(mime_type)
        if signature_check is None:
            return (
                "unsupported_mime_type",
                "Supported image types are PNG, JPEG, and WebP.",
            )
        if not signature_check(image_data):
            return "invalid_image", "Image bytes do not match the declared MIME type."
        if not isinstance(request.instruction, str) or not request.instruction.strip():
            return "invalid_instruction", "An analysis instruction is required."
        if len(request.instruction) > self.max_instruction_length:
            return (
                "instruction_too_long",
                "Analysis instruction exceeds the configured length limit.",
            )
        if request.context is not None and not isinstance(request.context, dict):
            return "invalid_context", "Request context must be a mapping when provided."
        if not isinstance(request.include_visual_elements, bool):
            return "invalid_request", "Visual-element localization flag must be a boolean."
        if not isinstance(request.include_text_blocks, bool):
            return "invalid_request", "Text-extraction flag must be a boolean."
        if not isinstance(request.include_visual_regions, bool):
            return "invalid_request", "Visual-region detection flag must be a boolean."
        if not isinstance(request.include_ui_states, bool):
            return "invalid_request", "UI-state recognition flag must be a boolean."
        return None

    def _error_response(
        self,
        code: str,
        message: str,
        *,
        available: bool,
        status: str,
    ) -> ImageAnalysisResponse:
        return ImageAnalysisResponse(
            provider=self.name,
            success=False,
            available=available,
            status=status,
            error=VisionError(code=code, message=message),
        )

    def get_status(self) -> Dict[str, Any]:
        return {
            "provider": self.name,
            "available": True,
            "enabled": True,
            "max_image_size_bytes": self.max_image_size_bytes,
            "max_instruction_length": self.max_instruction_length,
        }


class MockVisionProvider(VisionProvider):
    """Deterministic offline provider; it deliberately performs no visual recognition."""

    name = "mock"

    def __init__(
        self,
        name: Optional[str] = None,
        *,
        max_image_size_bytes: int = 10 * 1024 * 1024,
        max_instruction_length: int = 2000,
        simulate_unavailable: bool = False,
        simulate_invalid_image: bool = False,
    ) -> None:
        super().__init__(
            name,
            max_image_size_bytes=max_image_size_bytes,
            max_instruction_length=max_instruction_length,
        )
        self.simulate_unavailable = simulate_unavailable
        self.simulate_invalid_image = simulate_invalid_image

    def _analyze(self, _request: ImageAnalysisRequest) -> ImageAnalysisResponse:
        if self.simulate_unavailable:
            return self._error_response(
                "provider_unavailable",
                "Mock vision provider is configured to simulate unavailability.",
                available=False,
                status="unavailable",
            )
        if self.simulate_invalid_image:
            return self._error_response(
                "invalid_image",
                "Mock vision provider is configured to simulate an invalid image.",
                available=True,
                status="invalid_image",
            )
        return ImageAnalysisResponse(
            provider=self.name,
            success=True,
            available=True,
            status="completed",
            description=(
                "Mock vision provider accepted the image request. "
                "No visual recognition or image analysis was performed."
            ),
            objects=[],
            visible_text=None,
            observations=[
                "This deterministic mock response does not describe image contents."
            ],
        )


class UnavailableVisionProvider(VisionProvider):
    def __init__(
        self,
        name: str,
        reason: str,
        *,
        max_image_size_bytes: int = 10 * 1024 * 1024,
        max_instruction_length: int = 2000,
    ) -> None:
        super().__init__(
            name or "unavailable",
            max_image_size_bytes=max_image_size_bytes,
            max_instruction_length=max_instruction_length,
        )
        self.reason = reason

    def _analyze(self, request: ImageAnalysisRequest) -> ImageAnalysisResponse:
        return self._error_response(
            self.reason,
            f"Vision provider {self.name!r} is unavailable: {self.reason}.",
            available=False,
            status="unavailable",
        )

    def get_status(self) -> Dict[str, Any]:
        status = super().get_status()
        status.update({"available": False, "enabled": False, "reason": self.reason})
        return status


class VisionProviderRegistry:
    def __init__(self, providers: Optional[list[VisionProvider]] = None) -> None:
        self._providers: Dict[str, VisionProvider] = {}
        for provider in providers or []:
            self.register(provider)

    def register(self, provider: VisionProvider) -> VisionProvider:
        existing = self._providers.get(provider.name)
        if existing is not None and existing is not provider:
            raise ValueError(f"Vision provider {provider.name!r} is already registered.")
        self._providers[provider.name] = provider
        return provider

    def get(self, name: str) -> VisionProvider:
        provider = self._providers.get(name)
        if provider is not None:
            return provider
        return UnavailableVisionProvider(
            name or "unknown",
            "unsupported_provider",
        )

    def list_providers(self) -> list[str]:
        return sorted(self._providers)

    def get_status(self) -> Dict[str, Dict[str, Any]]:
        return {name: provider.get_status() for name, provider in self._providers.items()}
