from __future__ import annotations

import ipaddress
import socket


_original_getaddrinfo = socket.getaddrinfo
_original_connect = socket.socket.connect
_original_connect_ex = socket.socket.connect_ex


def _local_only_getaddrinfo(host, *args, **kwargs):
    if host is None or str(host).casefold() == "localhost":
        return _original_getaddrinfo(host, *args, **kwargs)
    try:
        address = ipaddress.ip_address(str(host))
    except ValueError:
        raise OSError("External network access is disabled during tests.") from None
    if not address.is_loopback:
        raise OSError("External network access is disabled during tests.")
    return _original_getaddrinfo(host, *args, **kwargs)


def _require_loopback(address) -> None:
    if not isinstance(address, tuple) or not address:
        return
    host = str(address[0])
    if host.casefold() == "localhost":
        return
    try:
        resolved = ipaddress.ip_address(host)
    except ValueError:
        raise OSError("External network access is disabled during tests.") from None
    if not resolved.is_loopback:
        raise OSError("External network access is disabled during tests.")


def _local_only_connect(connection, address):
    _require_loopback(address)
    return _original_connect(connection, address)


def _local_only_connect_ex(connection, address):
    _require_loopback(address)
    return _original_connect_ex(connection, address)


socket.getaddrinfo = _local_only_getaddrinfo
socket.socket.connect = _local_only_connect
socket.socket.connect_ex = _local_only_connect_ex
