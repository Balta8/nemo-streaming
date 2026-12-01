"""Which TTS models this server offers (TTS_PROVIDERS_FILE). No file = TTS is switched off.

JSON shape (see config/tts.example.json):
  {"default": "sada-1127", "preload": ["sada-1127"], "hide_internals": true,
   "providers": [{"id": "sada-1127", "type": "supertonic", "title": "Sada · 27 Nov", "model": "modal://...",
                  "options": {"root": "/tts", "ttl": "...", "vocoder": "...",
                              "voices": [{"id": "bot", "title": "Bot", "style": "...json", "default": true}]}}]}
"""

import json
import logging
import threading
from typing import Dict, List, Optional

from speech_service.config import settings
from speech_service.stt.registry import ID_RE, ConfigError, ProviderNotFound
from speech_service.tts.base import TTSProvider
from speech_service.tts.providers import PROVIDER_TYPES

logger = logging.getLogger(__name__)


def _validate(spec: dict) -> dict:
    if not isinstance(spec, dict) or not isinstance(spec.get("providers"), list) or not spec["providers"]:
        raise ConfigError("TTS config needs a non-empty 'providers' list")
    seen = set()
    for p in spec["providers"]:
        for k in ("id", "type", "model"):
            if not isinstance(p.get(k), str) or not p[k]:
                raise ConfigError(f"TTS provider {p!r}: '{k}' is required")
        if not ID_RE.match(p["id"]):
            raise ConfigError(f"TTS provider id {p['id']!r}: use letters, digits, '_', '-', '.' (max 64)")
        if p["id"] in seen:
            raise ConfigError(f"TTS provider id {p['id']!r} is listed twice")
        seen.add(p["id"])
        if p["type"] not in PROVIDER_TYPES:
            raise ConfigError(f"TTS provider {p['id']}: unknown type {p['type']!r} (have {sorted(PROVIDER_TYPES)})")
        opts = p.get("options", {})
        if not isinstance(opts, dict):
            raise ConfigError(f"TTS provider {p['id']}: 'options' must be an object")
        vids = set()
        for v in opts.get("voices", []):
            if not isinstance(v, dict) or not isinstance(v.get("id"), str) or not ID_RE.match(v["id"]):
                raise ConfigError(f"TTS provider {p['id']}: every voice needs a valid 'id'")
            if v["id"] in vids:
                raise ConfigError(f"TTS provider {p['id']}: voice {v['id']!r} is listed twice")
            vids.add(v["id"])
            if p["type"] == "supertonic" and not (v.get("style") or v.get("preset")):
                raise ConfigError(f"TTS provider {p['id']}: voice {v['id']!r} needs 'style' or 'preset'")
            if p["type"] == "habibi" and not (v.get("ref_audio") and v.get("ref_text")):
                raise ConfigError(f"TTS provider {p['id']}: voice {v['id']!r} needs 'ref_audio' and 'ref_text'")
        if p["type"] in ("supertonic", "habibi") and not vids:
            raise ConfigError(f"TTS provider {p['id']}: list at least one voice")
    default = spec.get("default") or spec["providers"][0]["id"]
    if default not in seen:
        raise ConfigError(f"default TTS provider {default!r} is not configured")
    for pid in spec.get("preload", [default]):
        if pid not in seen:
            raise ConfigError(f"preload TTS provider {pid!r} is not configured")
    return spec


class TTSRegistry:
    def __init__(self):
        self._providers: Dict[str, TTSProvider] = {}
        self._locks: Dict[str, threading.Lock] = {}
        self._default: Optional[str] = None
        self._preload: List[str] = []
        self.enabled = False

    def configure(self, spec: Optional[dict] = None) -> None:
        if spec is None:
            if not settings.tts_providers_file:
                self.enabled = False
                logger.info("TTS is off (no TTS_PROVIDERS_FILE)")
                return
            with open(settings.tts_providers_file, encoding="utf-8") as f:
                spec = json.load(f)
        spec = _validate(spec)
        self._providers.clear()
        for p in spec["providers"]:
            prov = PROVIDER_TYPES[p["type"]](p["id"], p["model"], p.get("title", ""), p.get("description", ""),
                                             p.get("options"))
            prov.hide_internals = bool(spec.get("hide_internals", settings.hide_internals))
            self._providers[prov.id] = prov
            self._locks[prov.id] = threading.Lock()
        self._default = spec.get("default") or spec["providers"][0]["id"]
        self._preload = spec.get("preload", [self._default])
        self.enabled = True
        logger.info(f"tts providers: {list(self._providers)} (default {self._default})")

    def preload(self) -> None:
        for pid in self._preload if self.enabled else []:
            self.get(pid)

    def get(self, provider_id: Optional[str] = None) -> TTSProvider:
        pid = provider_id or self._default
        if not self.enabled or pid not in self._providers:
            raise ProviderNotFound(pid)
        p = self._providers[pid]
        if not p.loaded:
            with self._locks[pid]:
                if not p.loaded:
                    p.load()
        return p

    def all(self) -> List[TTSProvider]:
        return list(self._providers.values()) if self.enabled else []

    def loaded_ids(self) -> List[str]:
        return [p.id for p in self.all() if p.loaded]

    @property
    def default_id(self) -> Optional[str]:
        return self._default if self.enabled else None


tts_registry = TTSRegistry()
