"""Route an `audit` target (local path or URL) to the right connector."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit

from datagate.core.errors import UnsupportedSource
from datagate.core.scrub import scrub_url

PROVIDERS = ("local", "huggingface", "kaggle", "gdrive", "http", "cloud")


@dataclass(frozen=True)
class SourceSpec:
    provider: str
    original: str
    url: str | None = None
    path: str | None = None
    repo: str | None = None  # hf: org/name; kaggle: owner/slug or competition name
    revision: str | None = None
    subpath: str | None = None
    kind: str | None = None  # kaggle: dataset|competition; gdrive: file|folder|sheet
    file_id: str | None = None
    extra: dict[str, str] = field(default_factory=dict)

    @property
    def display(self) -> str:
        return scrub_url(self.url) if self.url else (self.path or self.original)


_HF_HOSTS = {"huggingface.co", "www.huggingface.co", "hf.co"}
_KAGGLE_HOSTS = {"kaggle.com", "www.kaggle.com"}
_GDRIVE_HOSTS = {"drive.google.com", "docs.google.com", "drive.usercontent.google.com"}
_GDRIVE_ID = re.compile(r"^[A-Za-z0-9_-]{10,}$")


def resolve(target: str) -> SourceSpec:
    target = target.strip()
    if not target:
        raise UnsupportedSource("empty dataset target")
    lowered = target.lower()

    if lowered.startswith("hf://"):
        return _hf_from_parts(target, target[5:].split("/"))
    if lowered.startswith(("s3://", "gs://", "gcs://", "az://", "abfs://", "abfss://")):
        return SourceSpec("cloud", target, url=target)
    if lowered.startswith("kaggle://"):
        return _kaggle_from_parts(target, target[9:].strip("/").split("/"))

    if "://" not in target:
        bare = lowered.split("/", 1)[0]
        if bare in _HF_HOSTS | _KAGGLE_HOSTS | _GDRIVE_HOSTS and not Path(target).exists():
            return resolve("https://" + target)
        return SourceSpec("local", target, path=target)

    try:
        parts = urlsplit(target)
    except ValueError as exc:
        raise UnsupportedSource(f"cannot parse URL {scrub_url(target)}") from exc
    scheme = parts.scheme.lower()
    if scheme == "file":
        return SourceSpec("local", target, path=unquote(parts.path))
    if scheme not in ("http", "https"):
        raise UnsupportedSource(f"unsupported URL scheme '{scheme}://'",
                                hint="supported: local paths, http(s)://, hf://, Kaggle and Google Drive links")
    host = (parts.hostname or "").lower()
    segs = [unquote(s) for s in parts.path.split("/") if s]

    if host in _HF_HOSTS:
        if segs[:1] == ["datasets"] and len(segs) >= 3:
            return _hf_from_parts(target, ["datasets", *segs[1:]])
        raise UnsupportedSource(f"Hugging Face URL is not a dataset link: {scrub_url(target)}",
                                hint="expected https://huggingface.co/datasets/<org>/<name>")
    if host in _KAGGLE_HOSTS:
        return _kaggle_from_parts(target, segs)
    if host in _GDRIVE_HOSTS:
        return _gdrive(target, host, segs, parse_qs(parts.query))
    return SourceSpec("http", target, url=target)


def _hf_from_parts(original: str, segs: list[str]) -> SourceSpec:
    segs = [s for s in segs if s]
    if segs[:1] == ["datasets"]:
        segs = segs[1:]
    if len(segs) < 2:
        raise UnsupportedSource(f"cannot parse Hugging Face dataset id from {scrub_url(original)}",
                                hint="use hf://datasets/<org>/<name> or https://huggingface.co/datasets/<org>/<name>")
    org, name = segs[0], segs[1]
    revision = None
    if "@" in name:
        name, revision = name.split("@", 1)
    rest = segs[2:]
    if rest[:1] and rest[0] in ("tree", "blob", "resolve") and len(rest) >= 2:
        revision = unquote(rest[1])
        rest = rest[2:]
    subpath = "/".join(rest) or None
    return SourceSpec("huggingface", original, url=original, repo=f"{org}/{name}",
                      revision=revision or "main", subpath=subpath)


def _kaggle_from_parts(original: str, segs: list[str]) -> SourceSpec:
    if len(segs) >= 3 and segs[0] == "datasets":
        extra = {}
        if len(segs) >= 5 and segs[3] == "versions":
            extra["version"] = segs[4]
        return SourceSpec("kaggle", original, url=original, repo=f"{segs[1]}/{segs[2]}", kind="dataset",
                          extra=extra)
    if len(segs) >= 2 and segs[0] in ("competitions", "c"):
        return SourceSpec("kaggle", original, url=original, repo=segs[1], kind="competition")
    if len(segs) == 2 and original.lower().startswith("kaggle://") and all(segs):
        return SourceSpec("kaggle", original, url=original, repo=f"{segs[0]}/{segs[1]}", kind="dataset")
    raise UnsupportedSource(f"unrecognized Kaggle link {scrub_url(original)}",
                            hint="expected kaggle.com/datasets/<owner>/<slug> or kaggle.com/competitions/<name>")


def _gdrive(original: str, host: str, segs: list[str], query: dict[str, list[str]]) -> SourceSpec:
    if host == "docs.google.com" and len(segs) >= 3 and segs[0] == "spreadsheets" and segs[1] == "d":
        return SourceSpec("gdrive", original, url=original, kind="sheet", file_id=segs[2],
                          extra={"gid": query.get("gid", ["0"])[0]})
    if len(segs) >= 3 and segs[0] == "file" and segs[1] == "d":
        return SourceSpec("gdrive", original, url=original, kind="file", file_id=segs[2])
    if "folders" in segs:
        idx = segs.index("folders")
        if idx + 1 < len(segs):
            return SourceSpec("gdrive", original, url=original, kind="folder", file_id=segs[idx + 1])
    ids = query.get("id")
    if ids and _GDRIVE_ID.match(ids[0]):
        return SourceSpec("gdrive", original, url=original, kind="file", file_id=ids[0])
    raise UnsupportedSource(f"unrecognized Google Drive link {scrub_url(original)}",
                            hint="share a file (…/file/d/<id>/view) or folder (…/drive/folders/<id>) link")
