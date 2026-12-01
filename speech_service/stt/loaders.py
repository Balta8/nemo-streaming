"""Model loaders: turn a model URI into something a provider can load.

A provider never knows where its weights come from. It asks
`resolve_model(uri)` and gets back either a local path or a model id.

Supported URIs:
    hf://org/repo                     whole Hugging Face repo, downloaded to the HF cache
    hf://org/repo@revision            a branch, tag or commit
    hf://org/repo/path/model.nemo     one file inside the repo
    modal://volume-name/path/to/file  a file or folder on a Modal volume
    file:///abs/path  or  ./path      a local file or folder
    org/name                          (no scheme) passed through as an id; the engine
                                      loads it itself, e.g. NeMo's from_pretrained

New sources (S3, GCS, an internal registry ...) are one class with a `scheme`
and a `resolve()`, registered with `register_loader()`.
"""

import logging
import os
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Dict

logger = logging.getLogger(__name__)

CACHE_DIR = Path(os.getenv("STT_MODEL_CACHE", Path.home() / ".cache" / "stt-models"))


@dataclass(frozen=True)
class ResolvedModel:
    uri: str            # what the config said
    ref: str            # local path, or an id when is_path is False
    is_path: bool

    @property
    def path(self) -> Path:
        if not self.is_path:
            raise ValueError(f"{self.uri} is a model id, not a local path")
        return Path(self.ref)

    def find(self, suffix: str) -> Path:
        """The model file with this suffix: the path itself, or the single match inside a folder."""
        p = self.path
        if p.is_file():
            return p
        hits = sorted(p.rglob(f"*{suffix}"))
        if len(hits) != 1:
            raise FileNotFoundError(f"expected one *{suffix} in {p}, found {[h.name for h in hits]}")
        return hits[0]


class ModelLoader(ABC):
    scheme: str

    @abstractmethod
    def resolve(self, location: str) -> ResolvedModel:
        """`location` is the URI without `scheme://`."""


class LocalLoader(ModelLoader):
    scheme = "file"

    def resolve(self, location: str) -> ResolvedModel:
        p = Path(location).expanduser().resolve()
        if not p.exists():
            raise FileNotFoundError(f"model path not found: {p}")
        return ResolvedModel(f"file://{location}", str(p), True)


class HuggingFaceLoader(ModelLoader):
    """Private repos need HF_TOKEN in the environment."""
    scheme = "hf"

    def resolve(self, location: str) -> ResolvedModel:
        from huggingface_hub import hf_hub_download, snapshot_download

        parts = location.strip("/").split("/")
        if len(parts) < 2:
            raise ValueError(f"hf:// needs org/repo, got {location!r}")
        repo, filename = "/".join(parts[:2]), "/".join(parts[2:])
        revision = None
        if "@" in repo:
            repo, revision = repo.split("@", 1)
        token = os.getenv("HF_TOKEN") or None
        if filename:
            path = hf_hub_download(repo, filename, revision=revision, token=token)
        else:
            path = snapshot_download(repo, revision=revision, token=token)
        logger.info(f"hf://{location} -> {path}")
        return ResolvedModel(f"hf://{location}", path, True)


class ModalVolumeLoader(ModelLoader):
    """
    Inside a Modal container the volume is mounted: STT_MODAL_MOUNTS maps volume names to
    mount points ("asr-data-v1=/data,other=/mnt/x") and the file is read in place.
    Anywhere else (a laptop, another cloud) the file is downloaded once into the cache;
    that needs the `modal` package and a Modal token.
    """
    scheme = "modal"

    @staticmethod
    def _mounts() -> Dict[str, str]:
        out = {}
        for item in os.getenv("STT_MODAL_MOUNTS", "").split(","):
            if "=" in item:
                name, mount = item.split("=", 1)
                out[name.strip()] = mount.strip()
        return out

    def resolve(self, location: str) -> ResolvedModel:
        volume, _, inner = location.strip("/").partition("/")
        if not volume or not inner:
            raise ValueError(f"modal:// needs volume/path, got {location!r}")
        uri = f"modal://{location}"

        mount = self._mounts().get(volume)
        if mount:
            p = Path(mount) / inner
            if not p.exists():
                raise FileNotFoundError(f"{uri}: {p} not found on the mounted volume")
            return ResolvedModel(uri, str(p), True)

        dst = CACHE_DIR / "modal" / volume / inner
        if not dst.exists():
            self._download(volume, inner, dst)
        return ResolvedModel(uri, str(dst), True)

    @staticmethod
    def _download(volume: str, inner: str, dst: Path) -> None:
        import modal
        vol = modal.Volume.from_name(volume)
        entries = [e for e in vol.listdir(inner, recursive=True)
                   if e.type == modal.volume.FileEntryType.FILE]
        if not entries:
            raise FileNotFoundError(f"modal://{volume}/{inner} is empty or missing")
        single = len(entries) == 1 and entries[0].path.rstrip("/") == inner.rstrip("/")
        logger.info(f"Downloading modal://{volume}/{inner} ({len(entries)} files) -> {dst}")
        for e in entries:
            target = dst if single else dst / os.path.relpath(e.path, inner)
            target.parent.mkdir(parents=True, exist_ok=True)
            tmp = target.with_name(target.name + ".part")
            with open(tmp, "wb") as f:
                for chunk in vol.read_file(e.path):
                    f.write(chunk)
            tmp.replace(target)


_LOADERS: Dict[str, ModelLoader] = {}


def register_loader(loader: ModelLoader) -> None:
    _LOADERS[loader.scheme] = loader


for _l in (LocalLoader(), HuggingFaceLoader(), ModalVolumeLoader()):
    register_loader(_l)


def resolve_model(uri: str) -> ResolvedModel:
    if "://" in uri:
        scheme, location = uri.split("://", 1)
        if scheme not in _LOADERS:
            raise ValueError(f"no loader for {scheme}:// (have: {sorted(_LOADERS)})")
        return _LOADERS[scheme].resolve(location)
    if uri.startswith((".", "/", "~")) or (len(uri) > 1 and uri[1] == ":") or Path(uri).exists():
        return _LOADERS["file"].resolve(uri)
    return ResolvedModel(uri, uri, False)      # a plain id: the engine fetches it itself
