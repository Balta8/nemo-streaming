"""Which providers this server offers.

Configuration, first match wins:
  1. STT_PROVIDERS_FILE   a JSON file (see config/providers.example.json)
  2. otherwise            one Nemotron provider: STT_MODEL (URI), STT_MODEL_TITLE

JSON shape:
  {"default": "arabic", "preload": ["arabic"], "hide_internals": true,
   "providers": [{"id": "arabic", "type": "nemotron", "title": "Arabic", "description": "...",
                  "model": "hf://org/repo", "options": {"att_context": "56,3", "lang": "auto"}}]}
"""

import json
import logging
import re
import threading
from typing import Dict, List, Optional

from speech_service.config import settings
from speech_service.stt.base import STTProvider
from speech_service.stt.providers import PROVIDER_TYPES

logger = logging.getLogger(__name__)
ID_RE = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")


class ProviderNotFound(KeyError):
    pass


class ConfigError(ValueError):
    pass


def _validate(spec: dict) -> dict:
    if not isinstance(spec, dict) or not isinstance(spec.get("providers"), list) or not spec["providers"]:
        raise ConfigError("provider config needs a non-empty 'providers' list")
    seen = set()
    for p in spec["providers"]:
        for k in ("id", "type", "model"):
            if not isinstance(p.get(k), str) or not p[k]:
                raise ConfigError(f"provider {p!r}: '{k}' is required")
        if not ID_RE.match(p["id"]):
            raise ConfigError(f"provider id {p['id']!r}: use letters, digits, '_', '-', '.' (max 64)")
        if p["id"] in seen:
            raise ConfigError(f"provider id {p['id']!r} is listed twice")
        seen.add(p["id"])
        if p["type"] not in PROVIDER_TYPES:
            raise ConfigError(f"provider {p['id']}: unknown type {p['type']!r} (have {sorted(PROVIDER_TYPES)})")
        if not isinstance(p.get("options", {}), dict):
            raise ConfigError(f"provider {p['id']}: 'options' must be an object")
    default = spec.get("default") or spec["providers"][0]["id"]
    if default not in seen:
        raise ConfigError(f"default provider {default!r} is not configured")
    for pid in spec.get("preload", [default]):
        if pid not in seen:
            raise ConfigError(f"preload provider {pid!r} is not configured")
    return spec


class ProviderRegistry:
    def __init__(self):
        self._providers: Dict[str, STTProvider] = {}
        self._locks: Dict[str, threading.Lock] = {}
        self._default: Optional[str] = None
        self._preload: List[str] = []
        self._configured = False

    def configure(self, spec: Optional[dict] = None) -> None:
        spec = _validate(spec or self._read_spec())
        self._providers.clear()
        for p in spec["providers"]:
            prov = PROVIDER_TYPES[p["type"]](p["id"], p["model"], p.get("title", ""), p.get("description", ""),
                                             p.get("options"))
            prov.hide_internals = bool(spec.get("hide_internals", settings.hide_internals))
            self._providers[prov.id] = prov
            self._locks[prov.id] = threading.Lock()
        self._default = spec.get("default") or spec["providers"][0]["id"]
        self._preload = spec.get("preload", [self._default])
        self._configured = True
        logger.info(f"providers: {list(self._providers)} (default {self._default})")

    @staticmethod
    def _read_spec() -> dict:
        if settings.providers_file:
            with open(settings.providers_file, encoding="utf-8") as f:
                return json.load(f)
        return {"default": "default", "providers": [
            {"id": "default", "type": "nemotron", "title": settings.model_title, "model": settings.model_uri}]}

    def preload(self) -> None:
        for pid in self._preload:
            self.get(pid)

    def _ensure(self):
        if not self._configured:
            self.configure()

    def get(self, provider_id: Optional[str] = None) -> STTProvider:
        """The provider, loaded (first use loads it; concurrent callers wait)."""
        self._ensure()
        pid = provider_id or self._default
        if pid not in self._providers:
            raise ProviderNotFound(pid)
        p = self._providers[pid]
        if not p.loaded:
            with self._locks[pid]:
                if not p.loaded:
                    p.load()
        return p

    def all(self) -> List[STTProvider]:
        self._ensure()
        return list(self._providers.values())

    def loaded_ids(self) -> List[str]:
        return [p.id for p in self._providers.values() if p.loaded]

    @property
    def default_id(self) -> str:
        self._ensure()
        return self._default


registry = ProviderRegistry()
