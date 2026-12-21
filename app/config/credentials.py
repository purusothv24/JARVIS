from __future__ import annotations

import ctypes
import os
from ctypes import wintypes


class CredentialStoreError(RuntimeError):
    """Raised when the operating-system credential store is unavailable."""


class WindowsCredentialStore:
    """Stores a single JARVIS Gemini key in the current Windows user vault."""

    TARGET_NAME = "JARVIS/GEMINI_API_KEY"
    CRED_TYPE_GENERIC = 1
    CRED_PERSIST_LOCAL_MACHINE = 2
    ERROR_NOT_FOUND = 1168

    def __init__(self) -> None:
        if os.name != "nt":
            raise CredentialStoreError(
                "Secure Gemini credential storage is supported on Windows only."
            )
        try:
            self._advapi32 = ctypes.WinDLL("Advapi32.dll", use_last_error=True)
            self._configure_functions()
        except (AttributeError, OSError):
            raise CredentialStoreError(
                "Windows Credential Manager is unavailable."
            ) from None

    def _configure_functions(self) -> None:
        self._advapi32.CredWriteW.argtypes = [
            ctypes.POINTER(_Credential),
            wintypes.DWORD,
        ]
        self._advapi32.CredWriteW.restype = wintypes.BOOL
        self._advapi32.CredReadW.argtypes = [
            wintypes.LPCWSTR,
            wintypes.DWORD,
            wintypes.DWORD,
            ctypes.POINTER(ctypes.POINTER(_Credential)),
        ]
        self._advapi32.CredReadW.restype = wintypes.BOOL
        self._advapi32.CredDeleteW.argtypes = [
            wintypes.LPCWSTR,
            wintypes.DWORD,
            wintypes.DWORD,
        ]
        self._advapi32.CredDeleteW.restype = wintypes.BOOL
        self._advapi32.CredFree.argtypes = [ctypes.c_void_p]
        self._advapi32.CredFree.restype = None

    def get(self) -> str | None:
        credential_pointer = ctypes.POINTER(_Credential)()
        result = self._advapi32.CredReadW(
            self.TARGET_NAME,
            self.CRED_TYPE_GENERIC,
            0,
            ctypes.byref(credential_pointer),
        )
        if not result:
            error = ctypes.get_last_error()
            if error == self.ERROR_NOT_FOUND:
                return None
            raise CredentialStoreError(
                "Windows Credential Manager could not read the Gemini credential."
            )
        try:
            credential = credential_pointer.contents
            if (
                credential.CredentialBlobSize > 2_560
                or (
                    credential.CredentialBlobSize
                    and not credential.CredentialBlob
                )
            ):
                raise CredentialStoreError(
                    "The stored Gemini credential has an invalid format."
                )
            if credential.CredentialBlobSize == 0:
                return None
            blob = ctypes.string_at(
                credential.CredentialBlob,
                credential.CredentialBlobSize,
            )
            try:
                value = blob.decode("utf-16-le")
            except UnicodeDecodeError:
                raise CredentialStoreError(
                    "The stored Gemini credential has an invalid format."
                ) from None
            return value or None
        finally:
            self._advapi32.CredFree(credential_pointer)

    def set(self, value: str) -> None:
        if not isinstance(value, str) or not value.strip():
            raise CredentialStoreError("A non-empty Gemini API key is required.")
        encoded = value.encode("utf-16-le")
        if len(encoded) > 2_560:
            raise CredentialStoreError("The Gemini credential exceeds the storage limit.")
        buffer = ctypes.create_string_buffer(encoded)
        credential = _Credential(
            Flags=0,
            Type=self.CRED_TYPE_GENERIC,
            TargetName=self.TARGET_NAME,
            Comment="JARVIS Gemini API credential",
            LastWritten=wintypes.FILETIME(),
            CredentialBlobSize=len(encoded),
            CredentialBlob=ctypes.cast(buffer, ctypes.c_void_p),
            Persist=self.CRED_PERSIST_LOCAL_MACHINE,
            AttributeCount=0,
            Attributes=None,
            TargetAlias=None,
            UserName="JARVIS",
        )
        if not self._advapi32.CredWriteW(ctypes.byref(credential), 0):
            raise CredentialStoreError(
                "Windows Credential Manager could not save the Gemini credential."
            )

    def delete(self) -> bool:
        if self._advapi32.CredDeleteW(
            self.TARGET_NAME,
            self.CRED_TYPE_GENERIC,
            0,
        ):
            return True
        error = ctypes.get_last_error()
        if error == self.ERROR_NOT_FOUND:
            return False
        raise CredentialStoreError(
            "Windows Credential Manager could not remove the Gemini credential."
        )


class _Credential(ctypes.Structure):
    _fields_ = [
        ("Flags", wintypes.DWORD),
        ("Type", wintypes.DWORD),
        ("TargetName", wintypes.LPWSTR),
        ("Comment", wintypes.LPWSTR),
        ("LastWritten", wintypes.FILETIME),
        ("CredentialBlobSize", wintypes.DWORD),
        ("CredentialBlob", ctypes.c_void_p),
        ("Persist", wintypes.DWORD),
        ("AttributeCount", wintypes.DWORD),
        ("Attributes", ctypes.c_void_p),
        ("TargetAlias", wintypes.LPWSTR),
        ("UserName", wintypes.LPWSTR),
    ]
