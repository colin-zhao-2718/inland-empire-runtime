"""Retention policy for adapter-provided source and situation metadata."""

from __future__ import annotations

from collections.abc import Mapping
from ipaddress import ip_address
from typing import Any


class SourceContextPolicy:
    """Remove precise network/location identifiers before durable storage."""

    _SENSITIVE_KEYS = {
        "ip",
        "ip_address",
        "client_ip",
        "remote_addr",
        "remote_ip",
        "latitude",
        "longitude",
        "lat",
        "lon",
        "lng",
        "coordinates",
        "gps",
    }

    def sanitize(self, source: Mapping[str, Any] | None) -> dict[str, Any]:
        return self._sanitize_mapping(source or {})

    def _sanitize_mapping(self, value: Mapping[str, Any]) -> dict[str, Any]:
        clean: dict[str, Any] = {}
        for key, item in value.items():
            normalized = str(key).lower().replace("-", "_")
            if normalized in self._SENSITIVE_KEYS:
                continue
            if isinstance(item, str) and self._is_exact_ip(item):
                continue
            if isinstance(item, Mapping):
                clean[str(key)] = self._sanitize_mapping(item)
            elif isinstance(item, list):
                clean[str(key)] = [
                    self._sanitize_mapping(part)
                    if isinstance(part, Mapping)
                    else part
                    for part in item
                    if not isinstance(part, str) or not self._is_exact_ip(part)
                ]
            else:
                clean[str(key)] = item
        return clean

    @staticmethod
    def _is_exact_ip(value: str) -> bool:
        try:
            ip_address(value.strip())
        except ValueError:
            return False
        return True
